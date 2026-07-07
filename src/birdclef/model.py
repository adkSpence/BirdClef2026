import torch.nn as nn


class TinyCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # (16, 128, 313) -> (16, 64, 156)

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # (32, 64, 156) -> (32, 32, 78)

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # (64, H, W) -> (64, 1, 1), any H/W -> fixed size
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)          # (batch, 64, 1, 1)
        x = x.flatten(1)              # (batch, 64)
        return self.classifier(x)     # (batch, num_classes) -- raw logits
