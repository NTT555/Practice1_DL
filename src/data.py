"""Chuẩn bị FashionMNIST từ các tệp IDX nén trong repo."""

import gzip
import struct
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset


def _read_dataset(raw_dir: Path, prefix: str, count: int) -> TensorDataset:
    """Đọc một cặp IDX theo thứ tự gốc và đưa cường độ pixel về [0, 1]."""
    with gzip.open(raw_dir / f"{prefix}-images-idx3-ubyte.gz", "rb") as stream:
        header = stream.read(16)
        if header != struct.pack(">IIII", 2051, count, 28, 28):
            raise ValueError(f"Header IDX của ảnh {prefix} không hợp lệ.")
        pixels = bytearray(stream.read())
    with gzip.open(raw_dir / f"{prefix}-labels-idx1-ubyte.gz", "rb") as stream:
        if stream.read(8) != struct.pack(">II", 2049, count):
            raise ValueError(f"Header IDX của nhãn {prefix} không hợp lệ.")
        labels = bytearray(stream.read())

    if len(pixels) != count * 28 * 28 or len(labels) != count:
        raise ValueError(f"Số ảnh hoặc nhãn {prefix} không khớp với header.")
    if max(labels) > 9:
        raise ValueError(f"Nhãn {prefix} nằm ngoài khoảng 0–9.")
    images = torch.frombuffer(pixels, dtype=torch.uint8).reshape(count, 1, 28, 28)
    targets = torch.frombuffer(labels, dtype=torch.uint8).long()
    return TensorDataset(images.float().div_(255), targets)


def create_dataloaders(
    raw_dir: str | Path = Path(__file__).resolve().parents[1] / "data/FashionMNIST/raw",
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Trả về loader train, validation, test (54.000, 6.000 và 10.000 ảnh).

    raw_dir chứa bốn tệp IDX .gz. Mỗi batch gồm ảnh float32 [B, 1, 28, 28]
    trong [0, 1] và nhãn long [B]. Chỉ train được xáo trộn theo epoch.
    Gọi lại với cùng seed để tái lập cách chia và thứ tự batch cho mô hình kế tiếp.
    """
    raw_dir = Path(raw_dir)
    training_pool = _read_dataset(raw_dir, "train", 60_000)
    test = _read_dataset(raw_dir, "t10k", 10_000)
    labels = training_pool.tensors[1]
    generator = torch.Generator().manual_seed(seed)
    train_indices = []
    validation_indices = []
    for label in range(10):
        indices = torch.where(labels == label)[0]
        if len(indices) != 6_000:
            raise ValueError(f"Lớp {label} phải có 6.000 ảnh trong tập train gốc.")
        shuffled = indices[torch.randperm(len(indices), generator=generator)]
        validation_indices.extend(shuffled[:600].tolist())
        train_indices.extend(shuffled[600:].tolist())

    train = Subset(training_pool, train_indices)
    validation = Subset(training_pool, sorted(validation_indices))
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True,
                   generator=torch.Generator().manual_seed(seed)),
        DataLoader(validation, batch_size=batch_size),
        DataLoader(test, batch_size=batch_size),
    )
