# 作业三：在 CIFAR-10 上学习对抗样本

姓名：吴欣晓　学号：32365500021　班级：机器（科创）241

## 结果

教师备用浅层 CNN（2 个卷积层 + 3 个全连接层，62,006 个参数）先在 CIFAR-10 官方测试集前 1,000 张上跑 clean：判对 565 张（56.5%），平均真实类交叉熵 1.1935。后面的评测只在这 565 张里做，扰动加在归一化前的原始 RGB 像素上，L∞ 约束，每步裁剪回 [0,1]。

| 预算 ε | 攻击 | 设置 | 结果 |
| ---: | --- | --- | --- |
| 8/255 | AutoAttack plus | 固定协议，六种攻击取最坏 | **565/565 = 100%** |
| 16/255 | AutoAttack plus | 同上 | **565/565 = 100%** |

两档预算都把 clean 判对的 565 张全部攻破，剩余仍判对 0 张，实测最大 L∞ 分别是 8.0/255 和 16.0/255。

走到这一步的过程：一步 FGSM 在 8/255 翻错 514/565（90.97%）；多步 PGD（100 步 × 20 重启）到 563/565（99.646%），还差 2 张；换成 AutoAttack plus 才满破。每一步的数字、前后对照图与逐类结果都在 `课堂记录单.docx` 里。

## 文件

- `对抗样本_AutoAttack-plus_100%记录.ipynb`：100% 那一组的完整记录，只保留 AutoAttack plus 这一节，4 个代码单元带实跑输出。
- `课堂记录单.docx`：从 90.97% 到 100% 的过程、两档计数、10 类定向结果、踩过的坑。
- `figures/`：图 1 FGSM 前后对照与扰动方向、图 2 AutoAttack plus（8/255）攻破示例、图 3 各攻击翻错率对比与组合协议内部推进、图 4 非定向与定向对照。
- `results/autoattack_plus_eps8_seed0/metrics.json`：8/255 这次评测的协议信息与逐图结果。
- `scripts/run_autoattack_plus_seed0.py`：复现脚本，默认跑 8/255 与 16/255 两档。
- `teacher_checkpoint/cifar_net.pt`：245 KB 教师备用权重。

## 复现

notebook 可以直接从头跑：`data/` 里没有 CIFAR-10 时会自动下载，缺 `autoattack` 时会先 `pip install autoattack`，两档预算各跑一遍，最后一张表就是 565/565 = 100%。也可以走脚本：

```bash
pip install torch torchvision autoattack
python scripts/run_autoattack_plus_seed0.py --data data --eps 8 16
```

数据未随仓库上传，`--data` 指向解压后的 `cifar-10-batches-py` 目录（CIFAR-10 python 版）；脚本会把结果写到 `results/autoattack_plus_eps8_seed0/` 与 `results/autoattack_plus_eps16_seed0/`。