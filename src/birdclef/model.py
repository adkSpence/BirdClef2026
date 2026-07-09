import torch
import torch.nn as nn
import torchvision.models as tvm


def build_resnet18(num_classes, pretrained=True):
    """
    ResNet18 adapted for 1-channel spectrogram input and our class count.

    - conv1 is rebuilt for 1 input channel instead of 3. If pretrained,
      the new 1-channel weights are initialized by averaging the pretrained
      3-channel weights across the channel dim, so the layer starts from
      ImageNet-derived filters rather than from scratch.
    - fc is replaced with a fresh Linear(512, num_classes). There's no
      meaningfully pretrained mapping from ImageNet classes to bird species,
      so this layer is always randomly initialized.
    """
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tvm.resnet18(weights=weights)

    old_conv1 = model.conv1  # Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
    new_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if pretrained:
        with torch.no_grad():
            new_conv1.weight.copy_(old_conv1.weight.mean(dim=1, keepdim=True))
    model.conv1 = new_conv1

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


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
