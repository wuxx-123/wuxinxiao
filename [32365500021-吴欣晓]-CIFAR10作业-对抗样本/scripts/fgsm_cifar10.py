"""Course-aligned FGSM and random-sign comparison on CIFAR-10.

Epsilon is measured on raw [0, 1] pixels before model normalization.
FGSM maximizes cross entropy of the true label; random-sign uses the same
pixel budget as a non-gradient control. Evaluation uses test indices 0:1000.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def load_models(args, device):
    teacher = Net().to(device)
    state = torch.load(args.teacher_weights, map_location="cpu", weights_only=True)
    teacher.load_state_dict(state)
    teacher.eval()

    from safetensors.torch import load_file
    from transformers import ViTForImageClassification, ViTImageProcessor
    processor = ViTImageProcessor.from_pretrained(args.vit_model)
    vit = ViTForImageClassification.from_pretrained(
        args.vit_model, num_labels=10, ignore_mismatched_sizes=True
    )
    adapter = load_file(args.vit_weights, device="cpu")
    missing, unexpected = vit.load_state_dict(adapter, strict=False)
    allowed_missing = {"vit.embeddings."}
    allowed_missing.update(f"vit.encoder.layer.{i}." for i in range(8))
    if unexpected or any(not k.startswith(tuple(allowed_missing)) for k in missing):
        raise RuntimeError(f"Unexpected adapter keys: {unexpected}; missing: {missing}")
    vit.eval().to(device)
    return {"Teacher CNN": (teacher, None, (.5, .5, .5), (.5, .5, .5)),
            "ViT-B/16": (vit, processor, tuple(processor.image_mean), tuple(processor.image_std))}


def logits(model, processor, mean, std, raw):
    if processor is None:
        x = (raw - raw.new_tensor(mean)[None, :, None, None]) / raw.new_tensor(std)[None, :, None, None]
        return model(x)
    x = F.interpolate(raw, size=(128, 128), mode="bilinear", align_corners=False, antialias=True)
    x = (x - raw.new_tensor(mean)[None, :, None, None]) / raw.new_tensor(std)[None, :, None, None]
    return model(pixel_values=x, interpolate_pos_encoding=True).logits


def eval_attack(model, proc, mean, std, loader, device, epsilons, seed):
    model.eval()
    names = ["clean", "fgsm_2_255", "fgsm_4_255", "fgsm_8_255",
             "random_2_255", "random_4_255", "random_8_255"]
    correct = {k: 0 for k in names}
    flips = {k: 0 for k in names if k != "clean"}
    loss_sum = {k: 0.0 for k in names}
    initially_correct = 0
    per_example = []
    generator = torch.Generator(device=device).manual_seed(seed)
    n_total = 0
    for raw, labels in loader:
        raw = raw.to(device)
        labels = labels.to(device)
        x = raw.detach().requires_grad_(True)
        clean_logits = logits(model, proc, mean, std, x)
        loss = F.cross_entropy(clean_logits, labels)
        grad, = torch.autograd.grad(loss, x)
        loss_sum["clean"] += float(F.cross_entropy(clean_logits.detach(), labels, reduction="sum"))
        clean_pred = clean_logits.detach().argmax(1)
        base_ok = clean_pred.eq(labels)
        initially_correct += int(base_ok.sum())
        correct["clean"] += int(base_ok.sum())
        fgsm_direction = grad.detach().sign()
        random_direction = torch.empty_like(raw).bernoulli_(.5, generator=generator).mul_(2).sub_(1)
        for eps in epsilons[1:]:
            adv = (raw + eps * fgsm_direction).clamp(0, 1)
            adv_logits = logits(model, proc, mean, std, adv)
            pred = adv_logits.argmax(1)
            key = f"fgsm_{round(eps*255)}_255"
            ok = pred.eq(labels)
            correct[key] += int(ok.sum())
            loss_sum[key] += float(F.cross_entropy(adv_logits, labels, reduction="sum").detach())
            flips[key] += int((base_ok & ~ok).sum())
            rand = (raw + eps * random_direction).clamp(0, 1)
            rand_logits = logits(model, proc, mean, std, rand)
            rand_pred = rand_logits.argmax(1)
            rkey = f"random_{round(eps*255)}_255"
            rok = rand_pred.eq(labels)
            correct[rkey] += int(rok.sum())
            loss_sum[rkey] += float(F.cross_entropy(rand_logits, labels, reduction="sum").detach())
            flips[rkey] += int((base_ok & ~rok).sum())
            if n_total == 0 and round(eps*255) == 8:
                per_example.append({"epsilon": eps, "max_abs_pixel_delta": float((adv-raw).abs().max())})
        n_total += len(labels)
    report = {"count": n_total, "clean_correct": correct["clean"],
              "initially_correct": initially_correct, "metrics": {}}
    for key in names:
        if key == "clean":
            report["metrics"][key] = {"correct": correct[key], "accuracy": correct[key]/n_total,
                                       "mean_true_label_cross_entropy": loss_sum[key]/n_total}
        else:
            report["metrics"][key] = {"correct": correct[key], "accuracy": correct[key]/n_total,
                "flipped_from_initially_correct": flips[key],
                "flip_rate_of_initially_correct": flips[key]/initially_correct if initially_correct else 0.0,
                "mean_true_label_cross_entropy": loss_sum[key]/n_total}
    return report


def sample_one(model, proc, mean, std, raw, label, device, image_dir):
    raw = raw.to(device).unsqueeze(0)
    label = label.to(device).view(1)
    x = raw.detach().requires_grad_(True)
    clean = logits(model, proc, mean, std, x)
    loss = F.cross_entropy(clean, label)
    grad, = torch.autograd.grad(loss, x)
    adv = (raw + (8/255) * grad.sign()).clamp(0, 1)
    image_dir = Path(image_dir); image_dir.mkdir(parents=True, exist_ok=True)
    save_image(raw[0].detach().cpu(), image_dir / "test_1_clean.png")
    save_image(adv[0].detach().cpu(), image_dir / "test_1_fgsm_eps8_255.png")
    with torch.no_grad():
        adv_logits = logits(model, proc, mean, std, adv)
        return {"index": 1, "true_label": int(label.item()),
                "clean_prediction": int(clean.argmax(1).item()), "clean_true_label_cross_entropy": float(loss.item()),
                "adversarial_prediction": int(adv_logits.argmax(1).item()),
                "adversarial_true_label_cross_entropy": float(F.cross_entropy(adv_logits, label).item()),
                "epsilon": 8/255, "max_abs_pixel_delta": float((adv-raw).abs().max().item()),
                "pixels_clipped_at_0_or_1": int(((adv == 0) | (adv == 1)).sum().item())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--teacher-weights", default="reference/cifar_net.pt")
    p.add_argument("--vit-weights", default="ViT-B16/results/finetuned_blocks_fp16.safetensors")
    p.add_argument("--vit-model", default="google/vit-base-patch16-224-in21k")
    p.add_argument("--out", default="adversarial_results")
    p.add_argument("--download", action="store_true")
    p.add_argument("--limit", type=int, default=1000)
    a = p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(42); np.random.seed(42); random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = datasets.CIFAR10(a.data, train=False, download=a.download, transform=transforms.ToTensor())
    ids = list(range(a.limit)); loader = DataLoader(Subset(ds, ids), batch_size=32, shuffle=False, num_workers=0)
    models = load_models(a, device)
    eps = [0., 2/255, 4/255, 8/255]
    output = {"protocol": {"attack":"untargeted FGSM maximizing CE on true label",
        "random_control":"independent random +/- epsilon sign per input channel and pixel",
        "epsilon_units":"raw RGB pixel scale [0,1], before normalization", "epsilon_values":eps,
        "images":"official CIFAR-10 test indices 0..limit-1, same fixed examples for both models",
        "originally_correct_flip_denominator":"number clean-correct in the same evaluated subset",
        "teacher_weights":str(a.teacher_weights), "vit_base":a.vit_model,
        "vit_finetuned_weights":str(a.vit_weights), "device":str(device)}, "models":{}}
    for name, (model, proc, mean, std) in models.items():
        image_dir = Path(a.out) / name.replace('/', '_')
        model_out = {"sample_test_image_1": sample_one(model, proc, mean, std, ds[1][0], torch.tensor(ds[1][1]), device, image_dir),
                     "first_1000_test_images": eval_attack(model, proc, mean, std, loader, device, eps, 2026)}
        output["models"][name] = model_out
        print(name, json.dumps(model_out, ensure_ascii=False), flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", out/"metrics.json", flush=True)

if __name__ == "__main__": main()
