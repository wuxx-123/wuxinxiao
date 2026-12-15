"""AutoAttack plus（固定协议）评测：教师备用 CNN 在 CIFAR-10 前 1,000 张上的 100% 结果。

用法：
    python run_autoattack_plus_seed0.py --data data --ckpt teacher_checkpoint/cifar_net.pt
    python run_autoattack_plus_seed0.py --eps 8 16      # 也可只跑单档

输出：results/autoattack_plus_eps{8,16}_seed0/metrics.json
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from autoattack import AutoAttack


class Net(nn.Module):
    """课件教师备用浅层 CNN：2 个卷积层 + 3 个全连接层，62,006 个参数。"""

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


class Wrapped(nn.Module):
    """把归一化 (x-0.5)/0.5 包进模型，这样攻击直接作用在 [0,1] 原始像素上。"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m((x - 0.5) / 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="cifar-10-batches-py 所在目录")
    ap.add_argument("--ckpt", default="teacher_checkpoint/cifar_net.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=1000, help="取测试集前 n 张")
    ap.add_argument("--eps", type=int, nargs="+", default=[8, 16], help="以 1/255 为单位的预算")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.eval()

    ds = datasets.CIFAR10(args.data, train=False, download=False, transform=transforms.ToTensor())
    x = torch.stack([ds[i][0] for i in range(args.n)]).to(device)
    y = torch.tensor([ds[i][1] for i in range(args.n)], device=device)

    with torch.no_grad():
        clean_ok = Wrapped(model)(x).argmax(1).eq(y)
    x0, y0 = x[clean_ok], y[clean_ok]
    print(f"clean 判对 {len(y0)}/{args.n}，device={device}")

    for eps in args.eps:
        atk = AutoAttack(Wrapped(model), norm="Linf", eps=eps / 255,
                         version="plus", seed=args.seed, device=device, verbose=False)
        adv = atk.run_standard_evaluation(x0, y0, bs=32)
        with torch.no_grad():
            ok = Wrapped(model)(adv).argmax(1).eq(y0)
        success = ~ok
        result = {
            "protocol": {
                "suite": "AutoAttack plus",
                "attacks": atk.attacks_to_run,
                "epsilon": eps / 255,
                "norm": "Linf on raw RGB [0,1]",
                "subset": f"official CIFAR-10 test indices 0..{args.n - 1}, clean-correct subset only",
                "clean_correct_count": int(len(y0)),
                "device": str(device),
            },
            "attack_success_count": int(success.sum()),
            "remaining_correct": int(ok.sum()),
            "attack_success_rate": float(success.float().mean()),
            "max_linf": float((adv - x0).abs().max()),
        }
        out = Path(args.out) / f"autoattack_plus_eps{eps}_seed{args.seed}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"eps={eps}/255：成功 {result['attack_success_count']}/{len(y0)} "
              f"= {result['attack_success_rate'] * 100:.2f}% → {out}/metrics.json")


if __name__ == "__main__":
    main()