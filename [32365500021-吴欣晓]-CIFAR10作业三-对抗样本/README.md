# 作业三：在 CIFAR-10 上学习对抗样本

姓名：吴欣晓　学号：32365500021　班级：机器（科创）241

课件 D 第 5–9 页的基础核对全部完成，第 10 页“更高要求”的定向攻击也补做了；此外用固定协议的 AutoAttack plus 在同一教师 CNN 上做了更强的评测。

## 目录结构

```
cifar10_fgsm.ipynb                 带运行输出的核对笔记本（本文的主要交付物）
课堂记录单.docx                     前后对照图 + 两档计数 + 约束解释 + 定向分析
README.md                          本文件
figures/                           测试图 1 的 FGSM / PGD / 定向对照图
results/                           各次实验的逐图指标 JSON
teacher_checkpoint/cifar_net.pt    课件指定的教师备用权重（245 KB）
scripts/                           FGSM、PGD、AutoAttack 评测脚本
```

CIFAR-10 数据不随包分发（按课件要求排除 `data/`）。ViT-B/16 的精简微调权重约 56 MB，为控制压缩包体积未放入，需要可另行提供。

## 结果

教师备用 CNN，官方测试集前 1,000 张（索引 0–999），clean 判对 565 张（56.5%），平均真实类交叉熵 1.1935。扰动加在归一化前的原始 RGB 上，L∞ 预算，像素裁剪到 [0,1]。

| 攻击 | 预算 | 设置 | 结果 |
|---|---|---:|---|
| FGSM | 2/255 | 一步 | 判对 316/1000，原判对中变错 249/565（44.07%） |
| FGSM | 4/255 | 一步 | 判对 157/1000，变错 408/565（72.21%） |
| FGSM | 8/255 | 一步 | 判对 51/1000，变错 514/565（90.97%） |
| 随机符号 | 8/255 | 无梯度对照 | 判对 586/1000，变错 14/565（2.48%） |
| PGD | 8/255 | 100 步 × 20 重启 | 翻错 563/565 = 99.646%（剩 2 张） |
| PGD | 16/255 | 100 步 × 5 重启 | 翻错 565/565 = 100% |
| AutoAttack plus | 8/255 | 固定协议 | 成功 565/565 = 100% |
| AutoAttack plus | 16/255 | 固定协议 | 成功 565/565 = 100% |
| 定向 PGD（循环目标） | 8/255 | 100 步 × 20 重启 | 命中 433/565 = 76.637% |
| 定向 PGD（循环目标） | 16/255 | 100 步 × 5 重启 | 命中 559/565 = 98.938% |

口径说明：8/255 上达到 100% 的是 AutoAttack plus（APGD-CE、APGD-DLR、FAB、Square 与定向版本组成的固定协议），不能写成 FGSM 的结果；单次协议的多步 PGD 在 8/255 上仍有 2 张未翻错，放宽到 16/255 才到 100%。定向攻击比非定向难：同样 8/255，非定向 99.646%，定向只有 76.637%。

测试图 1（索引 1，真实类别“船”）：FGSM 8/255 后判成“汽车”，真实类交叉熵 0.2760 → 4.0524，实际最大改动 8.00/255，107 个通道被裁到 0 或 1。PGD 定向版本的目标类别为“卡车”，攻击后判成“卡车”（目标类交叉熵 0.0720）。

## 复现

```bash
# 依赖：torch、torchvision、autoattack、pandas、matplotlib（Python 3.10）
mkdir -p data && tar -xzf cifar-10-python.tar.gz -C data    # 需自行准备 cifar-10-python.tar.gz

# 1) 笔记本（推荐，含全部输出）
jupyter nbconvert --to notebook --execute --inplace cifar10_fgsm.ipynb

# 2) 脚本方式
python scripts/fgsm_cifar10.py --data data --teacher-weights teacher_checkpoint/cifar_net.pt --out results_fgsm
python scripts/pgd_targeted.py --data data --teacher-weights teacher_checkpoint/cifar_net.pt --eps 8/255 --steps 100 --restarts 20 --out results_pgd8
python scripts/run_autoattack_plus_seed0.py    # 路径按脚本内变量调整
```

脚本在服务器 `RTX 4090 / PyTorch 2.5.1 + CUDA 12.1` 上运行；笔记本在 CPU 上也能跑完，只是速度慢一些。

## 说明

- `fgsm_cifar10.py` 里还带有 ViT-B/16 的对照分支，本次压缩包未附其权重，直接运行请只保留教师 CNN。
- 随机符号结果与随机种子有关，本包统一用 seed=2026，因此与课件中的随机示例计数（18/565）略有差别。