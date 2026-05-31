from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Metrics:
    """一次评估或训练汇总出来的指标。"""

    loss: float
    accuracy: float
    correct: int
    total: int

    @property
    def errors(self) -> int:
        return self.total - self.correct


@dataclass(frozen=True)
class DistillationMetrics:
    """一次蒸馏训练汇总出来的指标。"""

    loss: float
    hard_loss: float
    soft_loss: float
    accuracy: float
    correct: int
    total: int

    @property
    def errors(self) -> int:
        return self.total - self.correct


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    max_norm: float | None = None,
    max_batches: int | None = None,
) -> Metrics:
    """监督训练一个 epoch。

    这里训练的是普通分类目标：模型输出 logits，loss 使用 CrossEntropyLoss。
    如果 max_norm 不为 None，会在每次 optimizer.step() 后调用模型的 apply_max_norm。
    """

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if max_norm is not None:
            apply_max_norm = getattr(model, "apply_max_norm", None)
            if apply_max_norm is None:
                raise TypeError("model does not provide apply_max_norm")
            apply_max_norm(max_norm)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += logits.argmax(dim=1).eq(labels).sum().item()
        total += batch_size

        if max_batches is not None and batch_index >= max_batches:
            break

    return _metrics(total_loss, correct, total)


def train_distillation_epoch(
    student: nn.Module,
    teacher: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    temperature: float = 5.0,
    distill_weight: float = 0.5,
    max_batches: int | None = None,
) -> DistillationMetrics:
    """使用 teacher 的 soft targets 蒸馏训练 student 一个 epoch。

    总损失由两部分组成：
    - hard loss: student logits 和真实标签之间的 CrossEntropyLoss。
    - soft loss: student/teacher 在 temperature 下概率分布之间的 KL 散度。

    乘以 temperature ** 2 是 Hinton 蒸馏里常用的梯度尺度修正。
    distill_weight 越大，训练越偏向 teacher 的 soft targets。
    """

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not 0.0 <= distill_weight <= 1.0:
        raise ValueError(f"distill_weight must be in [0, 1], got {distill_weight}")

    student.train()
    teacher.eval()

    total_loss = 0.0
    total_hard_loss = 0.0
    total_soft_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            teacher_logits = teacher(images)

        student_logits = student(images)
        hard_loss = F.cross_entropy(student_logits, labels)
        soft_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction="batchmean",
        ) * (temperature**2)
        loss = (1.0 - distill_weight) * hard_loss + distill_weight * soft_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_hard_loss += hard_loss.item() * batch_size
        total_soft_loss += soft_loss.item() * batch_size
        correct += student_logits.argmax(dim=1).eq(labels).sum().item()
        total += batch_size

        if max_batches is not None and batch_index >= max_batches:
            break

    if total == 0:
        raise ValueError("cannot compute metrics with zero samples")
    return DistillationMetrics(
        loss=total_loss / total,
        hard_loss=total_hard_loss / total,
        soft_loss=total_soft_loss / total,
        accuracy=correct / total,
        correct=int(correct),
        total=int(total),
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> Metrics:
    """在验证集或测试集上评估模型。"""

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += logits.argmax(dim=1).eq(labels).sum().item()
        total += batch_size

        if max_batches is not None and batch_index >= max_batches:
            break

    return _metrics(total_loss, correct, total)


def _metrics(total_loss: float, correct: int, total: int) -> Metrics:
    if total == 0:
        raise ValueError("cannot compute metrics with zero samples")
    return Metrics(
        loss=total_loss / total,
        accuracy=correct / total,
        correct=int(correct),
        total=int(total),
    )
