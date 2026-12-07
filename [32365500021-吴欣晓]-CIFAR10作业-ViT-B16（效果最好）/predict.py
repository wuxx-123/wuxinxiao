"""Evaluate the saved ViT-B/16 CIFAR-10 fine-tuned blocks on the test set."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import ViTForImageClassification, ViTImageProcessor

MODEL_ID = "google/vit-base-patch16-224-in21k"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--weights", default=str(Path(__file__).resolve().parent / "results" / "finetuned_blocks_fp16.safetensors"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = ViTImageProcessor.from_pretrained(MODEL_ID)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(tuple(processor.image_mean), tuple(processor.image_std)),
    ])
    test = datasets.CIFAR10(args.data, train=False, download=args.download, transform=transform)
    model = ViTForImageClassification.from_pretrained(
        MODEL_ID, num_labels=10, ignore_mismatched_sizes=True
    )
    state = load_file(args.weights, device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {"vit.embeddings."}
    allowed_missing.update(f"vit.encoder.layer.{i}." for i in range(8))
    if unexpected or any(not k.startswith(tuple(allowed_missing)) for k in missing):
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}; missing: {missing}")
    model.to(device).eval()

    correct = total = 0
    loader = DataLoader(test, batch_size=32, num_workers=0, pin_memory=device.type == "cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        for images, labels in loader:
            logits = model(pixel_values=images.to(device, non_blocking=True), interpolate_pos_encoding=True).logits
            correct += int((logits.argmax(1).cpu() == labels).sum())
            total += len(labels)
    print(f"Test accuracy: {correct}/{total} = {correct / total:.2%}")


if __name__ == "__main__":
    main()
