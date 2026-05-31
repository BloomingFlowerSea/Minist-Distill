from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import torch
from torch import nn

from mnist_distill.dataset import get_mnist_dataloaders
from mnist_distill.engine import DistillationMetrics, train_distillation_epoch
from mnist_distill.model import (
    MLP,
    count_trainable_parameters,
    create_student_model,
    create_teacher_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill a trained teacher into a student MLP.")

    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data/MNIST"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/distilled_student"))

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--momentum", type=float, default=0.9)

    parser.add_argument("--student-hidden-size", type=int, default=800)
    parser.add_argument("--temperature", type=float, default=20.0)
    parser.add_argument("--distill-weight", type=float, default=0.5)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")

    # 调试用参数：只跑少量 batch，确认代码能通。
    parser.add_argument("--max-train-batches", type=int, default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_device(args.device)
    pin_memory = device.type == "cuda"

    train_loader, _ = get_mnist_dataloaders(
        root=args.data_root,
        batch_size=args.batch_size,
        normalize=True,
        flatten=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    teacher_checkpoint = torch.load(args.teacher_checkpoint, map_location=device, weights_only=False)
    teacher = build_model_from_checkpoint(teacher_checkpoint).to(device)
    teacher.load_state_dict(teacher_checkpoint["model_state_dict"])
    teacher.eval()

    student = create_student_model(hidden_size=args.student_hidden_size).to(device)
    if args.student_checkpoint is not None:
        student_checkpoint = torch.load(args.student_checkpoint, map_location=device, weights_only=False)
        student.load_state_dict(student_checkpoint["model_state_dict"])

    optimizer = build_optimizer(args, student)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    last_path = args.output_dir / f"{args.student_hidden_size}_{args.temperature}_{args.distill_weight}_last.pt"

    print(f"device: {device}")
    print(f"teacher checkpoint: {args.teacher_checkpoint}")
    print(f"student checkpoint: {args.student_checkpoint}")
    print(f"student hidden size: {args.student_hidden_size}")
    print(f"temperature: {args.temperature}")
    print(f"distill weight: {args.distill_weight}")
    print(f"teacher parameters: {count_trainable_parameters(teacher):,}")
    print(f"student parameters: {count_trainable_parameters(student):,}")
    print(f"checkpoint dir: {args.output_dir}")

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_distillation_epoch(
            student=student,
            teacher=teacher,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            temperature=args.temperature,
            distill_weight=args.distill_weight,
            max_batches=args.max_train_batches,
        )

        checkpoint = build_checkpoint(
            args=args,
            student=student,
            optimizer=optimizer,
            epoch=epoch,
            train_metrics=train_metrics,
        )
        if epoch == args.epochs:
            torch.save(checkpoint, last_path)

        print(
            f"epoch {epoch:03d} | "
            f"loss {train_metrics.loss:.4f} "
            f"hard {train_metrics.hard_loss:.4f} "
            f"soft {train_metrics.soft_loss:.4f} "
            f"acc {train_metrics.accuracy * 100:.2f}% "
            f"errors {train_metrics.errors}"
        )

    print(f"last checkpoint: {last_path}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --device cpu if you want CPU training.")
    return torch.device(name)


def build_optimizer(args: argparse.Namespace, model: nn.Module) -> torch.optim.Optimizer:
    if args.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    raise ValueError(f"unknown optimizer: {args.optimizer}")


def build_model_from_checkpoint(checkpoint: dict[str, Any]) -> MLP:
    model_type = checkpoint["model_type"]
    config = checkpoint.get("model_config", {})

    if model_type == "teacher":
        return create_teacher_model(
            dropout=float(config.get("dropout", 0.5)),
            input_dropout=float(config.get("input_dropout", 0.0)),
        )
    if model_type == "student":
        return create_student_model(hidden_size=int(config.get("hidden_size", 800)))

    raise ValueError(f"unknown model type in checkpoint: {model_type}")


def build_checkpoint(
    *,
    args: argparse.Namespace,
    student: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_metrics: DistillationMetrics,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_type": "student",
        "model_config": {
            "hidden_size": args.student_hidden_size,
        },
        "model_state_dict": student.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_metrics": train_metrics.__dict__,
        "distillation_config": {
            "teacher_checkpoint": str(args.teacher_checkpoint),
            "student_checkpoint": None
            if args.student_checkpoint is None
            else str(args.student_checkpoint),
            "temperature": args.temperature,
            "distill_weight": args.distill_weight,
        },
    }


if __name__ == "__main__":
    main()

