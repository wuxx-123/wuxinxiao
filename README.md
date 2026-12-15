# 作业二：CIFAR-10 图像分类实验：ResNet-18 与 ViT-B/16

- 班级：机器（科创）241
- 姓名：吴欣晓
- 学号：32365500021

仓库首页：https://github.com/wuxx-123/wuxinxiao

仓库按作业分目录存放，一次作业一个文件夹，各自的笔记本、权重、配图和记录单都放在自己的文件夹里：

```
[32365500021-吴欣晓]-CIFAR10作业-ResNet18/            作业二：ResNet-18
[32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/   作业二：ViT-B/16
[32365500021-吴欣晓]-CIFAR10作业三-对抗样本/            作业三：在 CIFAR-10 上学习对抗样本
```

后续作业四同样单独建“CIFAR10作业四-…”文件夹，不在仓库根目录堆放模型文件。

## 作业二：实测结果

在 PyTorch Tutorials 的 *Training a Classifier* 教学基线（2 层卷积、2 轮、54.73%）之上，补充了 ResNet-18 与 ViT-B/16 两组实验。下表为本项目代码的实际结果，教学模型与 CIFAR-ECNN 仅作对照。

| 模型                 | 训练设置                                     | 测试准确率      |
| ------------------ | ---------------------------------------- | ----------:|
| 原教学模型（对照）       | 2 轮，batch 4，SGD                          | 54.73%     |
| CIFAR-ECNN（对照）    | 8 轮，batch 32，AdamW                       | 80.10%     |
| CIFAR-10 ResNet-18 | 随机初始化，100 轮，batch 32，SGD                 | 93.95%     |
| ViT-B/16           | ImageNet-21k 预训练，12 轮微调，batch 8 × 梯度累积 4 | **96.50%** |

## 作业二：模型与文件

- `[32365500021-吴欣晓]-CIFAR10作业-ResNet18/`：ResNet-18 训练与独立测试脚本、配置、逐轮记录、划分、结果、权重、课堂记录单，以及结果核验笔记本 `[32365500021-吴欣晓]-CIFAR10作业-ResNet18-评测.ipynb`（**已保存执行输出**，加载同目录的 `config.json`、`history.json`、`test_result.json` 复现 93.95%）。随机初始化训练 100 轮（本机 RTX 3050 前 44 轮 + 服务器 RTX 4090 续训 56 轮），验证集选第 98 轮（94.72%），测试集 9,395/10,000，并附 `figures/` 实验图（训练曲线、混淆矩阵、预测示例）。
- `[32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/`：ImageNet-21k 预训练微调实验（输入 128×128、冻结前 8 个 encoder block、FP16、12 轮），含约 54 MiB 微调参数、独立评测脚本、逐轮记录、课堂记录单，以及结果核验笔记本 `[32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）-评测.ipynb`（**已保存执行输出**，复现 96.50%）。验证集选第 11 轮（97.06%），测试集 9,650/10,000，为三个补充模型中效果最好，并附 `figures/` 实验图（训练曲线、混淆矩阵、预测示例）。
- `[32365500021-吴欣晓]-CIFAR10作业.md`、`[32365500021-吴欣晓]-github作业.md`：作业二的提交说明（含仓库首页链接）。
- 教学基线（54.73%）与 CIFAR-ECNN（80.10%）仅在上表以文字作对照，其模型与原始结果文件不随本仓库提交。
- `requirements.txt`、`LICENSE`：依赖与原教程许可。

## 作业三：在 CIFAR-10 上学习对抗样本

教师备用浅层 CNN（两个卷积层加三个全连接层，62,006 个参数），官方测试集前 1,000 张、clean 判对 565 张（56.5%），平均真实类交叉熵 1.1935。扰动加在归一化前的原始 RGB 像素上，L∞ 预算，像素裁剪到 [0,1]。下面的成功率只在这 565 张原本判对的图上统计。

| 攻击 | 预算 | 设置 | 结果 |
| --- | ---: | --- | --- |
| AutoAttack plus | 8/255 | 固定协议（APGD-CE / APGD-DLR / FAB / Square + 定向版本） | **565/565 = 100%** |
| AutoAttack plus | 16/255 | 同一协议 | **565/565 = 100%** |

8/255 上达到 100% 的是 AutoAttack plus 这套固定组合，不是 FGSM，也不是单协议多步 PGD（后者在 8/255 还差 2 张）。走到这一步的过程：随机符号方向 8/255 只翻错 2.48%，FGSM 一步 8/255 到 90.97%，PGD 100 步 × 20 重启到 99.646%（剩 2 张），换成 AutoAttack plus 补上最后两张，8/255 与 16/255 都满破。

## 作业三：模型与文件

- `[32365500021-吴欣晓]-CIFAR10作业三-对抗样本/cifar10_fgsm.ipynb`：**已保存执行输出**的笔记本，只保留 AutoAttack plus 这一节——环境与依赖、教师 CNN 结构与权重加载、clean 基线 56.5%、8/255 与 16/255 两档攻击的逐图结果。
- 同目录 `课堂记录单.docx`（含从非 100% 到 100% 的过程）、`figures/test1_fgsm_eps8.png` 与 `figures/test1_pgd_targeted_compare.png`、`results/autoattack_plus_eps8_seed0/metrics.json`、`scripts/run_autoattack_plus_seed0.py`、`teacher_checkpoint/cifar_net.pt`（245 KB）。
- 其它预算与其它攻击的脚本、逐图 JSON 只在课程提交包里给老师，不放进仓库。

## 运行

安装 Python、PyTorch、torchvision、matplotlib、Jupyter（ViT 另需 `transformers`、`safetensors`；作业三另需 `autoattack`、`pandas`）。三个笔记本可直接打开查看已保存的执行输出；完整复测：

```bash
python [32365500021-吴欣晓]-CIFAR10作业-ResNet18/predict.py --data data
python [32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/predict.py --data data
jupyter nbconvert --to notebook --execute --inplace "[32365500021-吴欣晓]-CIFAR10作业三-对抗样本/对抗样本_AutoAttack-plus_100%记录.ipynb"
```

数据未随仓库上传，若本机尚无 CIFAR-10 可加 `--download`；ViT 的公开 ImageNet-21k 基础权重会自动下载。CIFAR-10 原始数据集不在提交包内。

源教程：https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html