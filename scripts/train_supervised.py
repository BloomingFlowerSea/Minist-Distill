from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import torch
from torch import nn

from mnist_distill.dataset import get_mnist_dataloaders
from mnist_distill.engine import Metrics, train_one_epoch
from mnist_distill.model import (
    MLP,
    count_trainable_parameters,
    create_student_model,
    create_teacher_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a teacher or student MLP on MNIST with hard labels."
    )

    parser.add_argument("--model", choices=["teacher", "student"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/MNIST"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--momentum", type=float, default=0.9)

    parser.add_argument("--student-hidden-size", type=int, default=800)
    parser.add_argument("--teacher-dropout", type=float, default=0.5)
    parser.add_argument("--teacher-input-dropout", type=float, default=0.0)
    parser.add_argument("--teacher-max-norm", type=float, default=4.0)
    parser.add_argument("--no-teacher-max-norm", action="store_true")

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

    model = build_model(args).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(args, model)
    max_norm = teacher_max_norm(args)

    run_dir = args.output_dir / args.model
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / f"{args.student_hidden_size}_last.pt"

    print(f"device: {device}")
    print(f"model: {args.model}")
    print(f"parameters: {count_trainable_parameters(model):,}")
    print(f"checkpoint dir: {run_dir}")

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            max_norm=max_norm,
            max_batches=args.max_train_batches,
        )

        checkpoint = build_checkpoint(
            args=args,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            train_metrics=train_metrics,
        )
        if epoch == args.epochs:
            torch.save(checkpoint, last_path)

        print(
            f"epoch {epoch:03d} | "
            f"train loss {train_metrics.loss:.4f} "
            f"acc {train_metrics.accuracy * 100:.2f}% "
            f"errors {train_metrics.total - train_metrics.correct}"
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


def build_model(args: argparse.Namespace) -> MLP:
    if args.model == "teacher":
        return create_teacher_model(
            dropout=args.teacher_dropout,
            input_dropout=args.teacher_input_dropout,
        )
    if args.model == "student":
        return create_student_model(hidden_size=args.student_hidden_size)
    raise ValueError(f"unknown model type: {args.model}")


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


def teacher_max_norm(args: argparse.Namespace) -> float | None:
    if args.model != "teacher":
        return None
    if args.no_teacher_max_norm:
        return None
    return args.teacher_max_norm


def build_checkpoint(
    *,
    args: argparse.Namespace,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_metrics: Metrics,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_type": args.model,
        "model_config": model_config(args),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_metrics": train_metrics.__dict__,
    }


def model_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.model == "teacher":
        return {
            "dropout": args.teacher_dropout,
            "input_dropout": args.teacher_input_dropout,
        }
    return {
        "hidden_size": args.student_hidden_size,
    }


if __name__ == "__main__":
    main()
