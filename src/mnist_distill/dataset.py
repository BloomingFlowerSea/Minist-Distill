from __future__ import annotations

import gzip
import struct
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import DataLoader, Dataset


Split = Literal["train", "test"]

# MNIST 官方训练集统计量。输入先缩放到 [0, 1]，再按该均值/标准差标准化。
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class MNISTIdxDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """从本地 MNIST IDX 原始文件构建 PyTorch Dataset。

    该类不依赖 torchvision 的下载和 processed 缓存，而是直接读取
    data/MNIST/raw 下的 IDX 文件。因此只要原始文件已经存在，就可以离线使用。

    返回样本格式：
        image: 默认形状为 (1, 28, 28)，类型为 torch.float32。
        label: 标量类别 id，范围 0..9，类型为 torch.int64。
    """

    def __init__(
        self,
        root: str | Path = "data/MNIST",
        split: Split = "train",
        *,
        normalize: bool = True,
        flatten: bool = False,
    ) -> None:
        # root 可以传 data/MNIST，也可以直接传 data/MNIST/raw；
        # _raw_dir 会在后续负责兼容这两种目录形式。
        self.root = Path(root)
        self.split = split
        self.normalize = normalize
        self.flatten = flatten

        # 先读取 IDX 文件，得到 uint8 图像张量和 int64 标签张量。
        # 此时 images 的形状是 (N, 1, 28, 28)，像素值范围为 0..255。
        self.images, self.labels = load_mnist_tensors(self.root, split)

        # 神经网络训练通常使用浮点输入。这里把像素从 0..255 缩放到 0..1。
        self.images = self.images.float().div_(255.0)
        if self.normalize:
            # 标准化后，输入分布更适合常规优化器训练。
            # 这一步和很多 MNIST baseline 的预处理保持一致。
            self.images.sub_(MNIST_MEAN).div_(MNIST_STD)

        if self.flatten:
            # Hinton 蒸馏论文中的 MNIST 实验使用全连接网络时，
            # 通常需要把 28x28 图像展平成 784 维向量。
            self.images = self.images.view(self.images.size(0), -1)

    def __len__(self) -> int:
        # Dataset 长度就是标签数量，也等于图像数量。
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        # DataLoader 会反复调用这里拿单个样本，然后自动拼成 batch。
        return self.images[index], self.labels[index]


def get_mnist_dataloaders(
    root: str | Path = "data/MNIST",
    *,
    batch_size: int = 128,
    test_batch_size: int | None = None,
    normalize: bool = True,
    flatten: bool = False,
    num_workers: int = 2,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """创建训练集和测试集 DataLoader。

    参数说明：
        root: MNIST 数据目录，默认读取 data/MNIST/raw。
        batch_size: 训练集 batch size。
        test_batch_size: 测试集 batch size；不传时复用 batch_size。
        normalize: 是否使用 MNIST 均值/标准差标准化。
        flatten: 是否把图像从 (1, 28, 28) 展平成 (784,)。
        num_workers: DataLoader 子进程数量。
        pin_memory: 使用 CUDA 训练时可设为 True，加快 CPU 到 GPU 拷贝。
    """

    # 训练集需要 shuffle=True，避免模型按固定样本顺序学习。
    train_dataset = MNISTIdxDataset(
        root=root,
        split="train",
        normalize=normalize,
        flatten=flatten,
    )
    # 测试集只用于评估，不需要打乱顺序。
    test_dataset = MNISTIdxDataset(
        root=root,
        split="test",
        normalize=normalize,
        flatten=flatten,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size or batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def load_mnist_tensors(root: str | Path, split: Split) -> tuple[torch.Tensor, torch.Tensor]:
    """读取指定 split 的 MNIST 图像和标签张量。

    这个函数只负责文件解析和一致性检查，不做归一化、展平等训练预处理。
    预处理放在 MNISTIdxDataset 里，方便后续按实验需求切换。
    """

    # 找到真正存放 IDX 文件的 raw 目录。
    raw_dir = _raw_dir(Path(root))
    # 根据 split 选择训练集或测试集对应的图像文件、标签文件。
    image_path, label_path = _split_files(raw_dir, split)

    images = _read_idx_images(image_path)
    labels = _read_idx_labels(label_path)
    # MNIST 的图像文件和标签文件应当一一对应；数量不一致说明数据损坏或路径传错。
    if images.size(0) != labels.size(0):
        raise ValueError(
            f"image/label count mismatch for {split}: "
            f"{images.size(0)} images vs {labels.size(0)} labels"
        )
    return images, labels


def _raw_dir(root: Path) -> Path:
    """兼容 data/MNIST 和 data/MNIST/raw 两种 root 写法。"""

    if (root / "raw").is_dir():
        return root / "raw"
    if root.is_dir():
        return root
    raise FileNotFoundError(f"MNIST root does not exist: {root}")


def _split_files(raw_dir: Path, split: Split) -> tuple[Path, Path]:
    """根据 split 返回 MNIST 官方文件名。"""

    if split == "train":
        image_name = "train-images-idx3-ubyte"
        label_name = "train-labels-idx1-ubyte"
    elif split == "test":
        image_name = "t10k-images-idx3-ubyte"
        label_name = "t10k-labels-idx1-ubyte"
    else:
        raise ValueError(f"unknown MNIST split: {split}")

    return _find_idx_file(raw_dir, image_name), _find_idx_file(raw_dir, label_name)


def _find_idx_file(raw_dir: Path, name: str) -> Path:
    """优先读取已解压文件；如果不存在，再回退到 .gz 压缩文件。"""

    path = raw_dir / name
    if path.exists():
        return path

    gz_path = raw_dir / f"{name}.gz"
    if gz_path.exists():
        return gz_path

    raise FileNotFoundError(f"missing MNIST IDX file: {path} or {gz_path}")


def _read_bytes(path: Path) -> bytes:
    """读取普通 IDX 文件或 gzip 压缩的 IDX 文件。"""

    if path.suffix == ".gz":
        with gzip.open(path, "rb") as file:
            return file.read()
    return path.read_bytes()


def _read_idx_images(path: Path) -> torch.Tensor:
    """解析 MNIST 图像 IDX 文件，返回形状为 (N, 1, 28, 28) 的 uint8 张量。"""

    data = _read_bytes(path)
    if len(data) < 16:
        raise ValueError(f"invalid MNIST image file, header too short: {path}")

    # MNIST 图像文件头共 16 字节，四个无符号大端整数：
    # magic number、图像数量、行数、列数。
    magic, count, rows, cols = struct.unpack_from(">IIII", data, 0)
    if magic != 2051:
        raise ValueError(f"invalid MNIST image magic in {path}: {magic}")

    # 头部之后每个像素占 1 字节，因此总长度必须严格匹配。
    expected = 16 + count * rows * cols
    if len(data) != expected:
        raise ValueError(f"invalid MNIST image file length in {path}: {len(data)} != {expected}")

    # data[16:] 是连续像素区。bytearray 让 buffer 可写，避免 torch.frombuffer 警告。
    flat = torch.frombuffer(bytearray(data[16:]), dtype=torch.uint8)
    # MNIST 原始文件按 N x rows x cols 存储，这里补上 channel 维度，变成 NCHW。
    return flat.clone().view(count, 1, rows, cols)


def _read_idx_labels(path: Path) -> torch.Tensor:
    """解析 MNIST 标签 IDX 文件，返回形状为 (N,) 的 int64 张量。"""

    data = _read_bytes(path)
    if len(data) < 8:
        raise ValueError(f"invalid MNIST label file, header too short: {path}")

    # MNIST 标签文件头共 8 字节，两个无符号大端整数：
    # magic number 和标签数量。
    magic, count = struct.unpack_from(">II", data, 0)
    if magic != 2049:
        raise ValueError(f"invalid MNIST label magic in {path}: {magic}")

    # 头部之后每个标签占 1 字节，因此总长度必须是 8 + count。
    expected = 8 + count
    if len(data) != expected:
        raise ValueError(f"invalid MNIST label file length in {path}: {len(data)} != {expected}")

    labels = torch.frombuffer(bytearray(data[8:]), dtype=torch.uint8)
    # 交叉熵损失需要类别标签是 torch.long / int64。
    return labels.clone().long()
