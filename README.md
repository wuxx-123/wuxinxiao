# CIFAR-10 图像分类实验：ResNet-18 与 ViT-B/16

- 班级：机器（科创）241
- 姓名：吴欣晓
- 学号：32365500021

仓库首页：https://github.com/wuxx-123/wuxinxiao

在 PyTorch Tutorials 的 *Training a Classifier* 教学基线（2 层卷积、2 轮、54.73%）之上，补充了 ResNet-18 与 ViT-B/16 两组实验。下表为本项目代码的实际结果，教学模型与 CIFAR-ECNN 仅作对照。

## 实测结果

| 模型                 | 训练设置                                     | 测试准确率      |
| ------------------ | ---------------------------------------- | ----------:|
| 原教学模型（对照）       | 2 轮，batch 4，SGD                          | 54.73%     |
| CIFAR-ECNN（对照）    | 8 轮，batch 32，AdamW                       | 80.10%     |
| CIFAR-10 ResNet-18 | 随机初始化，100 轮，batch 32，SGD                 | 93.95%     |
| ViT-B/16           | ImageNet-21k 预训练，12 轮微调，batch 8 × 梯度累积 4 | **96.50%** |

## 模型与文件

- `[32365500021-吴欣晓]-CIFAR10作业-ResNet18-评测.ipynb`：ResNet-18 结果核验笔记本，**已保存执行输出**；加载本仓库 `config.json`、`history.json`、`test_result.json` 复现 93.95% 结果。
- `[32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）-评测.ipynb`：ViT-B/16 结果核验笔记本，**已保存执行输出**；复现 96.50% 结果。
- `resnet18_cifar10.pt`：ResNet-18 推理权重（根目录副本，与模型文件夹内同一文件）。
- `vit_b16_finetuned_fp16.safetensors`：ViT-B/16 FP16 微调参数（根目录副本，与 `results/` 内同一文件）。
- `[32365500021-吴欣晓]-CIFAR10作业-ResNet18/`：ResNet-18 训练与独立测试脚本、配置、逐轮记录、划分、结果、权重及课堂记录单。随机初始化训练 100 轮（本机 RTX 3050 前 44 轮 + 服务器 RTX 4090 续训 56 轮），验证集选第 98 轮（94.72%），测试集 9,395/10,000。
- `[32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/`：ImageNet-21k 预训练微调实验（输入 128×128、冻结前 8 个 encoder block、FP16、12 轮），含约 54 MiB 微调参数、独立评测脚本、逐轮记录及课堂记录单。验证集选第 11 轮（97.06%），测试集 9,650/10,000，为三个补充模型中效果最好。
- `[32365500021-吴欣晓]-github作业.md`、`[32365500021-吴欣晓]-CIFAR10作业.md`：两次作业的提交文件（含仓库首页链接）。
- 教学基线（54.73%）与 CIFAR-ECNN（80.10%）仅在上表以文字作对照，其模型与原始结果文件不随本仓库提交；仓库根目录只保留 ResNet-18 与 ViT-B/16 的评测笔记本、权重及模型文件夹。
- `requirements.txt`、`LICENSE`：依赖与原教程许可。

## 运行

安装 Python、PyTorch、torchvision、matplotlib、Jupyter（ViT 另需 `transformers`、`safetensors`）。两个评测笔记本可直接打开查看已保存的执行输出；完整测试集复测：

```bash
python [32365500021-吴欣晓]-CIFAR10作业-ResNet18/predict.py --data data
python [32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/predict.py --data data
```

数据未随仓库上传，若本机尚无 CIFAR-10 可加 `--download`；ViT 的公开 ImageNet-21k 基础权重会自动下载。CIFAR-10 原始数据集不在提交包内。

源教程：https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html
