import torch
import torch.nn as nn


class TinyPenCNN(nn.Module):
    """
    Compact 2D-CNN (~49.5K params, ~50 KB in int8) designed for both
    live PC inference and future TinyML deployment on ESP32-C3.
    Input shape: (N, 1, 28, 28) in [0.0, 1.0].
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            # 28x28 -> 14x14
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # 14x14 -> 7x7
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # 7x7 -> 3x3
            nn.Conv2d(32, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # 3x3 -> 1x1 (spatially aware aggregation preserving top/bottom/left/right)
            nn.Conv2d(48, 64, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(ckpt_path: str, device: torch.device = torch.device("cpu")):
    """Load trained TinyPenCNN along with its saved class labels."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    dataset_name = ckpt.get("dataset", "unknown")

    model = TinyPenCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, classes, dataset_name