"""Các mô hình phân loại ảnh FashionMNIST."""

from torch import Tensor, nn


class MLPBaseline(nn.Module):
    """Phân loại ảnh xám 28 × 28 bằng MLP có một lớp ẩn."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Nhận batch float32 [B, 1, 28, 28], trả về logits [B, 10]."""
        return self.network(images)


class CNNClassifier(nn.Module):
    """CNN phân loại ảnh FashionMNIST với hai khối tích chập lần lượt có 16 và 32 kênh đầu ra."""

    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Nhận batch float32 [B, 1, 28, 28], trả về logits [B, 10]."""
        features = self.block1(images)
        features = self.block2(features)
        return self.classifier(features)
