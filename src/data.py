"""Tiền xử lý dữ liệu FashionMNIST: Dataset, transforms và DataLoader.

Cách dùng trong phần Model / Train:

    from src.data import get_dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=64)

Mỗi batch gồm ảnh float32 ``[B, 1, 28, 28]`` và nhãn int64 ``[B]``.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# Tính bằng compute_mean_std() trên 55.000 ảnh train (seed=42, val_ratio=1/12),
# không dùng ảnh validation hay test để tránh rò rỉ dữ liệu.
MEAN = 0.2861
STD = 0.3531


def load_dataset(train=True, transform=None, data_dir=DATA_DIR):
    """Đọc FashionMNIST; tự giải nén file .gz có sẵn, chỉ tải khi thiếu file."""
    return datasets.FashionMNIST(
        root=str(data_dir), train=train, download=True, transform=transform
    )


def split_indices(targets, val_ratio=1 / 12, seed=42):
    """Chia train/validation theo từng lớp để hai tập đều cân bằng nhãn."""
    generator = torch.Generator().manual_seed(seed)
    train_idx, val_idx = [], []
    for label in torch.unique(targets):
        idx = torch.where(targets == label)[0]
        idx = idx[torch.randperm(len(idx), generator=generator)]
        n_val = round(len(idx) * val_ratio)
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return torch.cat(train_idx).tolist(), torch.cat(val_idx).tolist()


def compute_mean_std(images):
    """Mean và std của pixel sau khi đưa về [0, 1]; images là uint8 [N, 28, 28]."""
    pixels = images.float() / 255.0
    return pixels.mean().item(), pixels.std().item()


def get_transforms(augment=False):
    """Pipeline biến đổi ảnh. Chỉ đặt augment=True cho tập train."""
    steps = []
    if augment:
        steps += [
            transforms.RandomCrop(28, padding=2),    # dịch ảnh tối đa 2 pixel
            transforms.RandomHorizontalFlip(p=0.5),  # lật trái - phải
        ]
    steps += [
        transforms.ToTensor(),                  # [0, 255] -> [0, 1], [1, 28, 28]
        transforms.Normalize((MEAN,), (STD,)),  # (x - mean) / std
    ]
    return transforms.Compose(steps)


def get_dataloaders(batch_size=64, val_ratio=1 / 12, augment=True, seed=42,
                    num_workers=0, data_dir=DATA_DIR):
    """Trả về (train_loader, val_loader, test_loader)."""
    # Hai Dataset riêng để augmentation không lọt sang tập validation.
    train_full = load_dataset(True, get_transforms(augment=augment), data_dir)
    eval_full = load_dataset(True, get_transforms(augment=False), data_dir)
    test_set = load_dataset(False, get_transforms(augment=False), data_dir)

    train_idx, val_idx = split_indices(train_full.targets, val_ratio, seed)

    train_loader = DataLoader(
        Subset(train_full, train_idx), batch_size=batch_size, shuffle=True,
        num_workers=num_workers, generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        Subset(eval_full, val_idx), batch_size=batch_size, num_workers=num_workers
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, num_workers=num_workers)
    return train_loader, val_loader, test_loader
