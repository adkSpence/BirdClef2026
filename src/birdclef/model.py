import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

# Architectures that timm can create with in_chans=1 and num_classes set
# directly -- no manual conv1 surgery needed (unlike torchvision ResNet).
TIMM_ARCHS = {
    # BirdCLEF-favored CNN backbones, sorted by parameter count.
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "eca_nfnet_l0": "eca_nfnet_l0",
}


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


class TimmWrapper(nn.Module):
    """
    Wrap any timm backbone for our 1-channel, fixed-size spectrogram input.

    timm's create_model handles in_chans and num_classes natively, so unlike
    torchvision's resnet18 we don't need manual conv1 weight-averaging. We do
    need to resize the spectrogram to the backbone's expected square input
    (e.g. 384x384 for tf_efficientnetv2_s) since CNN backbones from timm are
    typically trained at a fixed resolution and don't adaptive-pool as
    gracefully across arbitrary aspect ratios.
    """

    def __init__(self, arch_key, num_classes, pretrained=True, input_size=None):
        super().__init__()
        if arch_key not in TIMM_ARCHS:
            raise ValueError(
                f"unknown arch '{arch_key}'. Choices: {sorted(TIMM_ARCHS)}"
            )
        model_name = TIMM_ARCHS[arch_key]
        self.base_model = timm.create_model(
            model_name, pretrained=pretrained, num_classes=num_classes, in_chans=1
        )
        # Resolve default input size from the model config if not provided.
        if input_size is None:
            cfg = getattr(self.base_model, "default_cfg", {}) or {}
            input_size = cfg.get("input_size", (3, 384, 384))
        # timm reports input_size as (channels, H, W); keep H=W.
        self.input_size = (input_size[1], input_size[2])

    def forward(self, x):
        x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.base_model(x)


class ViTSmall(nn.Module):
    def __init__(self, num_classes, pretrained=True, input_size=(224, 224)):
        """
        ViT-Small/16, pretrained on ImageNet via timm, adapted for our
        1-channel spectrograms and class count. timm's create_model handles
        both adaptations natively (in_chans, num_classes) -- no manual
        weight-averaging hack needed here, unlike torchvision's resnet18.

        ViT requires a fixed square input (224x224 for this pretrained
        checkpoint), unlike a CNN's adaptive pooling which accepts any
        spectrogram shape. We resize inside forward() so the rest of the
        pipeline (Dataset, training loop) doesn't need to know or care
        which architecture is consuming its output.
        """
        super().__init__()
        self.base_model = timm.create_model(
            "vit_small_patch16_224", pretrained=pretrained, num_classes=num_classes, in_chans=1
        )
        self.input_size = input_size

    def forward(self, x):
        x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.base_model(x)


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


def build_model(arch, num_classes, pretrained=True):
    """
    Factory that dispatches to the right constructor by arch name.
    Used by train.py / infer.py / kaggle kernels so there's one place
    that knows the mapping from string -> nn.Module.
    """
    if arch == "resnet18":
        return build_resnet18(num_classes, pretrained=pretrained)
    if arch == "vit_small":
        return ViTSmall(num_classes, pretrained=pretrained)
    if arch in TIMM_ARCHS:
        return TimmWrapper(arch, num_classes, pretrained=pretrained)
    raise ValueError(
        f"unknown arch '{arch}'. Choices: resnet18, vit_small, {sorted(TIMM_ARCHS)}"
    )