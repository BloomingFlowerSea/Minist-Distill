# MNIST 知识蒸馏实验

[English README](README_en.md)

这是一个基于 PyTorch 的 MNIST 知识蒸馏（Knowledge Distillation）入门项目，参考 Hinton、Vinyals 和 Dean 在 2015 年提出的经典蒸馏思想：先训练一个较大的 Teacher MLP，再让更小的 Student MLP 同时学习真实标签和 Teacher 的软标签分布。

项目重点不是追求复杂模型，而是用很低的硬件门槛把“蒸馏到底在做什么”跑通、看懂、改得动。

## 这个项目可以学到什么

- 如何搭建一个完整的 Teacher-Student 蒸馏流程。
- 什么是 hard label、soft target、temperature 和 dark knowledge。
- 为什么学生模型不仅可以学真实标签，还可以学 Teacher 对类别相似性的判断。
- 如何对比普通监督训练 Student 和蒸馏 Student 的测试集表现。
- 如何用 PyTorch 写一个不依赖 `torchvision` 的 MNIST IDX 数据加载器。
- 如何保存、加载、评估 checkpoint。
- 如何通过 `hidden_size`、`temperature`、`distill_weight` 做小规模消融实验。

## 配置要求

这个项目的亮点是配置要求很低，适合在普通笔记本或入门显卡上学习。

### 最低可玩配置

- Python 3.11+
- PyTorch
- CPU 即可运行
- 内存建议 4GB+
- 磁盘空间约几百 MB

CPU 可以完成训练和评估，只是 Teacher 或大 Student 训练会慢一些。

### 推荐配置

- NVIDIA GPU，可用显存 2GB+
- CUDA 版 PyTorch
- 内存 8GB+

本项目在 RTX 3060 Laptop GPU 6GB 上可以很轻松地训练和评估所有示例模型。由于 MNIST 很小，模型也是 MLP，不需要高端显卡。

## 项目结构

```text
.
├── pyproject.toml
├── README.md
├── README_en.md
├── scripts
│   ├── check_dataset.py
│   ├── check_model.py
│   ├── evaluate_model.py
│   ├── train_distill.py
│   └── train_supervised.py
├── src
│   └── mnist_distill
│       ├── dataset.py
│       ├── engine.py
│       ├── main.py
│       └── model.py
└── data
    └── MNIST
        └── raw
```

## 模型结构

所有模型都是用于 MNIST 分类的全连接 ReLU 网络。

- 输入：`28 x 28 = 784` 维像素
- 输出：10 类 logits
- Teacher：两层隐藏层，每层 1200 个 ReLU 单元
- Student：两层隐藏层，宽度可配置，例如 100、300、500、800

Teacher 使用 dropout 和可选 max-norm 权重约束；Student 默认不使用 dropout。

参数量参考：

| 模型 | 隐藏层宽度 | 参数量 |
|---|---:|---:|
| Teacher | 1200, 1200 | 2,395,210 |
| Student-800 | 800, 800 | 1,276,810 |
| Student-500 | 500, 500 | 648,010 |
| Student-300 | 300, 300 | 328,810 |
| Student-100 | 100, 100 | 89,610 |

Student 隐藏层宽度为 `h` 时，参数量为：

```text
h^2 + 796h + 10
```

## 蒸馏目标

蒸馏训练时，Student 同时学习两种信号：

- hard loss：Student logits 与真实标签之间的交叉熵。
- soft loss：Student 与 Teacher 在 temperature 缩放后概率分布之间的 KL 散度。

核心代码如下：

```python
hard_loss = F.cross_entropy(student_logits, labels)
soft_loss = F.kl_div(
    F.log_softmax(student_logits / temperature, dim=1),
    F.softmax(teacher_logits / temperature, dim=1),
    reduction="batchmean",
) * (temperature ** 2)

loss = (1.0 - distill_weight) * hard_loss + distill_weight * soft_loss
```

其中：

- `temperature` 越大，Teacher 输出分布越平滑。
- `distill_weight` 控制 hard label 和 soft target 的权重比例。
- `temperature ** 2` 是经典知识蒸馏中的梯度尺度修正。

## 安装

推荐使用 Python 3.11 或更高版本。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install torch
```

如果使用 Conda，请安装与你的显卡驱动匹配的 CUDA 版 PyTorch。

## 数据准备

项目直接读取 MNIST 官方 IDX 文件，不依赖 `torchvision` 下载和缓存。

数据默认放在：

```text
data/MNIST/raw
```

需要包含以下文件，未解压或 `.gz` 压缩版本都可以：

```text
train-images-idx3-ubyte
train-labels-idx1-ubyte
t10k-images-idx3-ubyte
t10k-labels-idx1-ubyte
```

## 快速开始

以下命令都在项目根目录执行。

### 1. 检查数据集

```bash
PYTHONPATH=src python scripts/check_dataset.py
```

### 2. 训练 Teacher

```bash
PYTHONPATH=src python scripts/train_supervised.py \
  --model teacher \
  --student-hidden-size 1200 \
  --device cuda
```

checkpoint 会保存到：

```text
checkpoints/teacher/1200_last.pt
```

说明：当前脚本里 `--student-hidden-size` 对 Teacher 架构没有影响，只影响保存文件名。Teacher 架构固定为 1200-1200 MLP。

如果没有 GPU，可以使用：

```bash
PYTHONPATH=src python scripts/train_supervised.py \
  --model teacher \
  --student-hidden-size 1200 \
  --device cpu
```

### 3. 训练普通 Student

例如训练两层 500 hidden units 的 Student：

```bash
PYTHONPATH=src python scripts/train_supervised.py \
  --model student \
  --student-hidden-size 500 \
  --device cuda
```

checkpoint 会保存到：

```text
checkpoints/student/500_last.pt
```

### 4. 蒸馏 Student

例如使用 `T=8`、`distill_weight=0.5` 蒸馏一个 Student-500：

```bash
PYTHONPATH=src python scripts/train_distill.py \
  --teacher-checkpoint checkpoints/teacher/1200_last.pt \
  --student-hidden-size 500 \
  --temperature 8 \
  --distill-weight 0.5 \
  --device cuda
```

checkpoint 会保存到：

```text
checkpoints/distilled_student/500_8.0_0.5_last.pt
```

### 5. 评估 checkpoint

```bash
PYTHONPATH=src python scripts/evaluate_model.py \
  --checkpoint checkpoints/distilled_student/500_8.0_0.5_last.pt \
  --device cuda
```

没有 GPU 时把 `--device cuda` 改成 `--device cpu`。

## 示例测试结果

以下结果在 MNIST test set 的 10,000 张图片上评估得到。

| 模型 | checkpoint | 参数量 | 测试 loss | 测试准确率 | 测试错误数 |
|---|---|---:|---:|---:|---:|
| Teacher | `checkpoints/teacher/last.pt` | 2,395,210 | 0.0653 | 98.26% | 174 |
| Student-100 | `checkpoints/student/100_last.pt` | 89,610 | 0.1370 | 97.50% | 250 |
| Student-300 | `checkpoints/student/last.pt` | 328,810 | 0.1243 | 97.87% | 213 |
| Student-500 | `checkpoints/student/500_last.pt` | 648,010 | 0.1065 | 98.04% | 196 |
| Student-800 | `checkpoints/student/800_last.pt` | 1,276,810 | 0.1304 | 97.68% | 232 |
| Distill-100-T4 | `checkpoints/distilled_student/100_4.0_0.5_last.pt` | 89,610 | 0.0958 | 97.93% | 207 |
| Distill-300-T5 | `checkpoints/distilled_student/300_5.0_0.5_last.pt` | 328,810 | 0.0764 | 98.14% | 186 |
| Distill-300-T10 | `checkpoints/distilled_student/300_last.pt` | 328,810 | 0.0819 | 98.02% | 198 |
| Distill-500-T8 | `checkpoints/distilled_student/500_8_0.5_last.pt` | 648,010 | 0.0733 | 98.24% | 176 |
| Distill-500-T10 | `checkpoints/distilled_student/500_last.pt` | 648,010 | 0.0742 | 98.24% | 176 |
| Distill-800-T10 | `checkpoints/distilled_student/800_last.pt` | 1,276,810 | 0.0705 | 98.29% | 171 |

这些结果用于复现实验参考。不同硬件、PyTorch 版本、随机种子和训练配置可能带来小幅差异。

## 常用命令

检查模型是否能正常前向传播：

```bash
PYTHONPATH=src python scripts/check_model.py
```

只跑少量 batch 做调试：

```bash
PYTHONPATH=src python scripts/train_supervised.py \
  --model student \
  --student-hidden-size 300 \
  --max-train-batches 5 \
  --device cuda
```

只评估部分测试集：

```bash
PYTHONPATH=src python scripts/evaluate_model.py \
  --checkpoint checkpoints/student/500_last.pt \
  --max-test-batches 5 \
  --device cuda
```

## 上传 GitHub 前的建议

通常不建议把以下内容提交到 GitHub：

- `data/`
- `checkpoints/`
- `__pycache__/`
- `.pt` checkpoint 文件

可以在 `.gitignore` 中忽略这些文件，保持仓库轻量。

## 参考

Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*.

