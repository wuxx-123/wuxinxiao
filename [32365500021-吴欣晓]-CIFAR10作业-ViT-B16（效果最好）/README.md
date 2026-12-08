# ViT-B/16 CIFAR-10 微调实验

- 班级：机器（科创）241
- 姓名：吴欣晓
- 学号：32365500021
基于 `google/vit-base-patch16-224-in21k` ImageNet-21k 预训练权重微调 CIFAR-10。为适配服务器共享 GPU 显存，使用 128×128 输入、batch 8、4 步梯度累积（有效 batch 32）、FP16 自动混合精度，并冻结 embedding 和前 8 个 encoder block，仅训练后 4 个 block 与分类头。训练和模型选择使用官方训练集分层划分；只在选出最佳验证 checkpoint 后评估测试集一次。

脚本：`train.py`。使用 128×128 输入、batch 8、梯度累积 4 步、FP16；冻结 embedding 和前 8 个 encoder block，仅训练后 4 个 block 与分类头。12 轮训练后，5,000 张分层验证图选中第 11 轮（97.06%）；随后在官方 10,000 张测试图上评估一次，正确 9,650 张，准确率 **96.50%**。RTX 4090 训练轮次耗时合计约 2,281 秒（38 分钟），峰值 allocated 显存约 0.8 GiB。逐轮训练记录和结果位于 `results/`。微调参数以 FP16 单独导出，文件约 54 MiB，可用 `python [32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/predict.py --data data` 复测；公开的 ImageNet-21k 基础权重会自动下载。本实验属于迁移学习，不能表述为从零训练。

服务器环境使用 Python 3.9、CUDA PyTorch 2.8.0 和 torchvision。现有 Transformers 环境的 PyTorch 元数据过时，因此在单独目录 `pydeps/` 安装兼容版，不改共享环境：`python -m pip install --target pydeps --no-deps transformers==4.40.2 tokenizers==0.19.1`。启动脚本 `run.sh` 会使用 Hugging Face 镜像和独立缓存目录。复现实验前需准备 CIFAR-10 于仓库根目录 `data/`。用 `python [32365500021-吴欣晓]-CIFAR10作业-ViT-B16（效果最好）/predict.py --data data` 可下载基础权重并载入 `finetuned_blocks_fp16.safetensors` 直接复测；该精简文件包含 embedding 后的第 8-11 层、最终 layer norm 和分类头参数。

## 实验结果图

- `figures/training_curves.png`：12 轮微调损失与训练/验证准确率曲线；
- `figures/confusion_matrix.png`：官方测试集 10×10 混淆矩阵（本次复算总体准确率 96.49%，96.50% 为四位小数舍入）；
- `figures/predictions.png`：16 张测试图预测示例，绿色为正确、红色为错误（8 对 8 错）。

以上图片由 `results/finetuned_blocks_fp16.safetensors` 在官方 CIFAR-10 测试集上重新推理生成，与 `results/test_result.json` 的 9,650/10,000 一致。
