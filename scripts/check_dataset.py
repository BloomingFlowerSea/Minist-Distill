from __future__ import annotations

from mnist_distill.dataset import get_mnist_dataloaders


def main() -> None:
    train_loader, test_loader = get_mnist_dataloaders(
        batch_size=128,
        num_workers=0,
    )

    train_images, train_labels = next(iter(train_loader))
    test_images, test_labels = next(iter(test_loader))

    print(f"train batches: {len(train_loader)}")
    print(f"test batches: {len(test_loader)}")
    print(f"train batch images: {tuple(train_images.shape)} {train_images.dtype}")
    print(f"train batch labels: {tuple(train_labels.shape)} {train_labels.dtype}")
    print(f"test batch images: {tuple(test_images.shape)} {test_images.dtype}")
    print(f"test batch labels: {tuple(test_labels.shape)} {test_labels.dtype}")
    print(f"train label range: {int(train_labels.min())}..{int(train_labels.max())}")


if __name__ == "__main__":
    main()

