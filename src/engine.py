"""Huấn luyện và đánh giá mô hình phân loại ảnh trên các batch có nhãn."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


def _run_epoch(
    model: nn.Module,
    batches: Iterable[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device | str,
    optimizer: Optimizer | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    sample_count = 0

    # Chỉ tính gradient khi huấn luyện
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            images, labels = images.to(device), labels.to(device)
            if training:
                # Xóa gradient của batch trước
                optimizer.zero_grad(set_to_none=True)
            # Lan truyền thuận
            logits = model(images)
            # Tính giá trị mất mát
            loss = criterion(logits, labels)
            if training:
                # Lan truyền ngược
                loss.backward()
                # Cập nhật trọng số
                optimizer.step()

            # Cộng dồn loss và số dự đoán đúng theo số ảnh
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.detach().argmax(dim=1) == labels).sum().item()
            sample_count += batch_size

    if sample_count == 0:
        raise ValueError("Cần ít nhất một mẫu để tính loss và accuracy.")
    return {"loss": total_loss / sample_count, "accuracy": correct / sample_count}


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Cập nhật model trên device qua một lượt loader, trả loss và accuracy (0–1).

    Mỗi batch gồm ảnh [B, 1, 28, 28] và nhãn long [B]. Model đã đặt trên
    device, trả logits [B, 10]. Criterion tính loss trung bình đều theo mẫu.
    """
    return _run_epoch(model, loader, criterion, device, optimizer)


def evaluate(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Đặt model ở chế độ đánh giá, trả loss trung bình theo mẫu và accuracy (0–1).

    Quy ước batch, criterion và device giống train_one_epoch. Hàm tắt tính
    gradient trong vòng lặp và giữ nguyên trọng số.
    """
    return _run_epoch(model, loader, criterion, device, optimizer=None)
