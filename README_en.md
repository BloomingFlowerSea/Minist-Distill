# MNIST Knowledge Distillation

[中文 README](README.md)

This is a small PyTorch project for learning knowledge distillation on MNIST. It follows the classic idea from Hinton, Vinyals, and Dean's 2015 paper: train a larger MLP teacher first, then train a smaller MLP student with both hard labels and the teacher's softened output distribution.

The goal is not to build a complex model. The goal is to make knowledge distillation easy to run, inspect, and modify on low-end hardware.

## What You Can Learn

- How to build a complete teacher-student distillation pipeline.
- What hard labels, soft targets, temperature, and dark knowledge mean in practice.
- Why a student can learn not only the correct class, but also the teacher's class-similarity information.
- How to compare supervised students and distilled students on a held-out test set.
- How to implement an MNIST IDX data loader without `torchvision`.
- How to save, load, and evaluate PyTorch checkpoints.
- How to run small ablation experiments with `hidden_size`, `temperature`, and `distill_weight`.

## Hardware and Software Requirements

This project is intentionally lightweight. It is suitable for laptops, CPUs, and entry-level GPUs.

### Minimum Setup

- Python 3.11+
- PyTorch
- CPU-only execution is supported
- 4GB+ RAM recommended
- A few hundred MB of disk space

Training works on CPU, although the teacher and larger students will take longer.

### Recommended Setup

- NVIDIA GPU with 2GB+ VRAM
- CUDA-enabled PyTorch
- 8GB+ RAM

The full experiment runs comfortably on an RTX 3060 Laptop GPU with 6GB VRAM. Because MNIST is small and the models are MLPs, no high-end GPU is required.

## Project Structure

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

## Model Architecture

All models are fully connected ReLU networks for MNIST classification.

- Input: `28 x 28 = 784` pixels
- Output: 10 class logits
- Teacher: two hidden layers, each with 1200 ReLU units
- Student: two hidden layers with configurable width, for example 100, 300, 500, or 800

The teacher uses dropout and optional max-norm weight constraints. Students are smaller MLPs without dropout by default.

Trainable parameter counts:

| Model | Hidden size | Parameters |
|---|---:|---:|
| Teacher | 1200, 1200 | 2,395,210 |
| Student-800 | 800, 800 | 1,276,810 |
| Student-500 | 500, 500 | 648,010 |
| Student-300 | 300, 300 | 328,810 |
| Student-100 | 100, 100 | 89,610 |

For a student hidden width `h`, the parameter count is:

```text
h^2 + 796h + 10
```

## Distillation Objective

The student is trained with a weighted sum of two losses:

- Hard loss: cross entropy between student logits and ground-truth labels.
- Soft loss: KL divergence between student and teacher distributions after temperature scaling.

Core implementation:

```python
hard_loss = F.cross_entropy(student_logits, labels)
soft_loss = F.kl_div(
    F.log_softmax(student_logits / temperature, dim=1),
    F.softmax(teacher_logits / temperature, dim=1),
    reduction="batchmean",
) * (temperature ** 2)

loss = (1.0 - distill_weight) * hard_loss + distill_weight * soft_loss
```

- A larger `temperature` produces a smoother teacher distribution.
- `distill_weight` controls the balance between hard labels and soft teacher targets.
- `temperature ** 2` is the standard gradient-scale correction used in knowledge distillation.

## Installation

Python 3.11 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install torch
```

If you use Conda, install a CUDA-enabled PyTorch build that matches your GPU driver.

## Data

This project reads the original MNIST IDX files directly. It does not depend on `torchvision` for download or preprocessing.

Default data path:

```text
data/MNIST/raw
```

Expected files, either uncompressed or `.gz`:

```text
train-images-idx3-ubyte
train-labels-idx1-ubyte
t10k-images-idx3-ubyte
t10k-labels-idx1-ubyte
```

## Quick Start

Run all commands from the repository root.

### 1. Check the Dataset

```bash
PYTHONPATH=src python scripts/check_dataset.py
```

### 2. Train a Teacher

```bash
PYTHONPATH=src python scripts/train_supervised.py \
  --model teacher \
  --student-hidden-size 1200 \
  --device cuda
```

The checkpoint is saved to:

```text
checkpoints/teacher/1200_last.pt
```

Note: in the current script, `--student-hidden-size` only affects the teacher checkpoint filename. The teacher architecture itself is fixed as a 1200-1200 MLP.

For CPU training:

```bash
PYTHONPATH=src python scripts/train_supervised.py \
  --model teacher \
  --student-hidden-size 1200 \
  --device cpu
```

### 3. Train a Supervised Student

Example: train a student with two 500-unit hidden layers.

```bash
PYTHONPATH=src python scripts/train_supervised.py \
  --model student \
  --student-hidden-size 500 \
  --device cuda
```

The checkpoint is saved to:

```text
checkpoints/student/500_last.pt
```

### 4. Distill the Teacher into a Student

Example: distill a Student-500 with `T=8` and `distill_weight=0.5`.

```bash
PYTHONPATH=src python scripts/train_distill.py \
  --teacher-checkpoint checkpoints/teacher/1200_last.pt \
  --student-hidden-size 500 \
  --temperature 8 \
  --distill-weight 0.5 \
  --device cuda
```

The checkpoint is saved to:

```text
checkpoints/distilled_student/500_8.0_0.5_last.pt
```

### 5. Evaluate a Checkpoint

```bash
PYTHONPATH=src python scripts/evaluate_model.py \
  --checkpoint checkpoints/distilled_student/500_8.0_0.5_last.pt \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable.

## Example Test Results

The following results were measured on the MNIST test set with 10,000 images.

| Model | Checkpoint | Parameters | Test loss | Test accuracy | Test errors |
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

These numbers are intended as a reproducibility reference. Results may vary slightly with hardware, PyTorch version, random seed, CUDA kernels, and training configuration.

## Useful Commands

Check model construction:

```bash
PYTHONPATH=src python scripts/check_model.py
```

Run a short debug training pass:

```bash
PYTHONPATH=src python scripts/train_supervised.py \
  --model student \
  --student-hidden-size 300 \
  --max-train-batches 5 \
  --device cuda
```

Evaluate only a few test batches:

```bash
PYTHONPATH=src python scripts/evaluate_model.py \
  --checkpoint checkpoints/student/500_last.pt \
  --max-test-batches 5 \
  --device cuda
```

## Notes Before Pushing to GitHub

Large generated artifacts usually should not be committed:

- `data/`
- `checkpoints/`
- `__pycache__/`
- `.pt` checkpoint files

Add them to `.gitignore` if you want a lightweight repository.

## Reference

Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*.

