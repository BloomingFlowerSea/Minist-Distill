from __future__ import annotations

import torch

from mnist_distill.dataset import get_mnist_dataloaders
from mnist_distill.model import (
    count_trainable_parameters,
    create_student_model,
    create_teacher_model,
)


def main() -> None:
    train_loader, _ = get_mnist_dataloaders(batch_size=128, num_workers=0)
    images, _ = next(iter(train_loader))

    teacher = create_teacher_model()
    student = create_student_model()
    tiny_student = create_student_model(hidden_size=30)

    with torch.no_grad():
        teacher_logits = teacher(images)
        student_logits = student(images)
        tiny_logits = tiny_student(images)

    print(f"input batch: {tuple(images.shape)}")
    print(f"teacher logits: {tuple(teacher_logits.shape)}")
    print(f"student logits: {tuple(student_logits.shape)}")
    print(f"tiny student logits: {tuple(tiny_logits.shape)}")
    print(f"teacher parameters: {count_trainable_parameters(teacher):,}")
    print(f"student parameters: {count_trainable_parameters(student):,}")
    print(f"tiny student parameters: {count_trainable_parameters(tiny_student):,}")


if __name__ == "__main__":
    main()

