from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch import nn

from mnist_distill.dataset import get_mnist_dataloaders
from mnist_distill.engine import evaluate
from mnist_distill.model import MLP, count_trainable_parameters, create_student_model, create_teacher_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved MNIST MLP checkpoint.")

    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/MNIST"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-test-batches", type=int, default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    pin_memory = device.type == "cuda"

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model_from_checkpoint(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    _, test_loader = get_mnist_dataloaders(
        root=args.data_root,
        batch_size=args.batch_size,
        test_batch_size=args.batch_size,
        normalize=True,
        flatten=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    metrics = evaluate(
        model,
        test_loader,
        nn.CrossEntropyLoss(),
        device,
        max_batches=args.max_test_batches,
    )

    print(f"checkpoint: {args.checkpoint}")
    print(f"device: {device}")
    print(f"model: {checkpoint.get('model_type', 'unknown')}")
    print(f"parameters: {count_trainable_parameters(model):,}")
    print(f"test loss: {metrics.loss:.4f}")
    print(f"test accuracy: {metrics.accuracy * 100:.2f}%")
    print(f"test correct: {metrics.correct}/{metrics.total}")
    print(f"test errors: {metrics.errors}")


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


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


if __name__ == "__main__":
    main()

