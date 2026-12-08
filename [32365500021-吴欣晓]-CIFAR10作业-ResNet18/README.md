# CIFAR-10 ResNet-18 补充实验

- 班级：机器（科创）241
- 姓名：吴欣晓
- 学号：32365500021
- torchvision ResNet-18，CIFAR stem，随机初始化，无预训练。
- 训练 45,000 张；从官方训练集分层留出 5,000 张验证；随机种子 42。
- SGD lr=0.1、momentum=0.9、weight_decay=0.0005；余弦退火；batch=32；100 轮。
- 前 44 轮在本机 RTX 3050，后 56 轮在服务器第二张 RTX 4090 续训。
- 验证集最佳第 98 轮（94.72%）；最终官方测试 9,395/10,000（93.95%）。
- 所有轮次 GPU 秒数之和 6,892.0 秒，不含检查点和数据传输。
- `history.json`、`training.log`、`config.json`、`split.json`、`test_result.json` 和 `resnet18_cifar10.pt` 为复现与核验材料。

## 实验结果图

- `figures/training_curves.png`：100 轮训练损失与训练/验证准确率曲线；
- `figures/confusion_matrix.png`：官方测试集 10×10 混淆矩阵（总体准确率 93.95%）；
- `figures/predictions.png`：16 张测试图预测示例，绿色为正确、红色为错误（8 对 8 错）。

以上图片由 `resnet18_cifar10.pt` 在官方 CIFAR-10 测试集上重新推理生成，与 `test_result.json` 的 9,395/10,000 一致。
