# CIFAR-10 图像分类实验：教学模型、CIFAR-ECNN、ResNet-18 与 ViT-B/16

- 班级：机器（科创）241
- 姓名：吴欣晓
- 学号：32365500021

基于 PyTorch Tutorials 的 Training a Classifier 完成 CIFAR-10 教学模型复现，并进行 CIFAR-ECNN 和 ResNet-18 对照实验。准确率均为本项目代码的实际结果。

## 实测结果

| 模型 | 训练设置 | 测试准确率 |
| --- | --- | ---: |
| 原教学模型 | 2 轮，batch 4，SGD | 54.73% |
| CIFAR-ECNN | 8 轮，batch 32，AdamW | 80.10% |
| CIFAR-10 ResNet-18 | 随机初始化，100 轮，batch 32，SGD | 93.95% |
| ViT-B/16 | ImageNet-21k 预训练，12 轮微调，batch 8 × 梯度累积 4 | **96.50%** |

ResNet-18 使用 45,000 张 CIFAR-10 训练图训练，另以固定种子分层留出 5,000 张训练集图像用于验证；根据验证准确率选中第 98 轮（94.72%），之后在官方 10,000 张测试图上评估一次，答对 9,395 张。前 44 轮在本机 RTX 3050 运行，保存包含优化器状态的检查点后，在服务器第二张 RTX 4090 从第 45 轮续训至第 100 轮。100 轮记录的 GPU 训练秒数合计约 **114.9 分钟**，不含数据集与检查点传输时间。服务器 PyTorch 2.8.0+cu128。

## CIFAR-ECNN 改进

原教学网络为 2 层卷积；ECNN 改为 3 个卷积块、共 6 层 3×3 卷积，通道为 32、64、128。每层含 BatchNorm 和 ReLU，每个卷积块后最大池化与 Dropout；分类端使用全局平均池化和 128→10 全连接，不含残差连接。训练使用随机裁剪、水平翻转、AdamW、余弦学习率衰减及 0.05 标签平滑。训练耗时 272.45 秒，使用本机 RTX 3050。

## 文件

- `cifar10_tutorial.ipynb`：教学模型已执行笔记本及输出。
- `cifar_net.pt`：教学模型权重。
- `改进模型CIFAR-ECNN/`：CIFAR-ECNN 定义、权重、训练记录和实测结果。
- `[32365500021-吴欣晓]-CIFAR10作业-ResNet18/`：ResNet-18 训练与独立测试脚本、配置、逐轮记录、划分、结果及权重。
- `[32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/`：适配服务器显存的 ImageNet-21k 微调实验，含约 54 MiB 的 FP16 微调参数及独立评测脚本。RTX 4090 完成 12 轮；验证集最佳为第 11 轮（97.06%），官方测试集一次评估为 9,650/10,000（96.50%）。
- `课堂记录单.docx`：实验记录。
- `LICENSE`：PyTorch 原教程许可。

## 运行

安装 Python、PyTorch、torchvision、matplotlib 和 Jupyter 后可运行教学笔记本。使用 `python [32365500021-吴欣晓]-CIFAR10作业-ResNet18/predict.py --data data` 可载入 ResNet-18 权重并评估 CIFAR-10 测试集；使用 `python [32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/predict.py --data data` 可下载 ImageNet-21k 基础权重、加载随包提供的 FP16 微调参数并复测 ViT-B/16。若尚无数据，可给任一命令加 `--download`。CIFAR-10 原始数据不随仓库上传。

源教程：https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html

ResNet-18 先在本机完成 44 轮，再迁移含优化器状态的检查点至服务器 RTX 4090 续训 56 轮。验证集选择第 98 轮，官方测试集结果为 9,395/10,000（93.95%）。训练历史、配置、划分和最终权重均已附上。

实验执行、结果整理和文档排版使用了 AI 辅助；所有准确率来自实际运行记录。
