"""
BirdCLEF+ 2026 submission/inference kernel.

Self-contained (mirrors src/birdclef/{audio,model,infer}.py). Runs with
internet disabled, matching the real grading environment. Loads our
already-trained weights from the attached model-weights dataset, predicts
every 5-second window of every file in test_soundscapes, and writes
/kaggle/working/submission.csv.
"""

import time
from pathlib import Path

import librosa
import librosa.feature
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

# ---------------------------------------------------------------- config ---

DATA_ROOT = Path("/kaggle/input/competitions/birdclef-2026")
# MUST match the ARCH used by the training kernel that produced these weights.
# The previous version of this file hardcoded resnet18 while the training
# kernel was saving vit_small -> submission could never use the real weights.
ARCH = "efficientnetv2_s"
MODEL_WEIGHTS_PATH = Path("/kaggle/input/datasets/adkspence/birdclef-2026-resnet18-weights/model.pt")
OUTPUT_PATH = Path("/kaggle/working/submission.csv")

# Overlapping-window hop in seconds. None = non-overlapping (5s grid).
# 2.5 gives two looks at each moment of audio (TTA), typically +0.005-0.01.
HOP_SECONDS = 2.5
# If True, load the EMA shadow weights from the checkpoint instead of the
# raw model weights. EMA weights are smoother and usually score higher.
USE_EMA = True

SR = 32000
DURATION_S = 5.0
N_SAMPLES = int(SR * DURATION_S)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
FMIN = 40
FMAX = 16000

# ----------------------------------------------------------------- audio ---


def waveform_to_mel_tensor(y):
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y, sr=SR, hop_length=HOP_LENGTH, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX
    )
    mel_spectrogram = librosa.pcen(mel_spectrogram * (2**31), sr=SR, hop_length=HOP_LENGTH)
    tensor = torch.from_numpy(mel_spectrogram).float()
    return tensor.unsqueeze(0)


# --------------------------------------------------------------- windows ---


def sliding_windows(waveform, window_samples=N_SAMPLES, hop_samples=None):
    """
    Split a waveform into windows of window_samples with optional overlap.

    Yields (window, end_time_seconds). end_time_seconds snaps to the
    competition's 5s grid regardless of hop, so overlapping windows get
    averaged back onto the same row_id in predict_soundscape.
    """
    if hop_samples is None:
        hop_samples = window_samples

    n_windows = int(np.ceil((len(waveform) - window_samples) / hop_samples)) + 1
    n_windows = max(1, n_windows)

    for i in range(n_windows):
        start = i * hop_samples
        end = start + window_samples
        window = waveform[start:end]
        if len(window) < window_samples:
            window = np.pad(window, (0, window_samples - len(window)), mode="constant")
        end_time_seconds = int(round(end / SR / DURATION_S)) * DURATION_S
        yield window, int(end_time_seconds)


def predict_soundscape(model, path, class_list, device, hop_seconds=None):
    """
    All of a file's windows are stacked into ONE batch and run through the
    model in a single forward pass. If hop_seconds is set, windows overlap
    and their predictions are averaged per row_id (TTA).
    """
    soundscape_id = path.stem
    waveform, _ = librosa.load(path, sr=SR)

    hop_samples = int(hop_seconds * SR) if hop_seconds is not None else None

    windows = []
    end_times = []
    for window, end_time in sliding_windows(waveform, hop_samples=hop_samples):
        windows.append(waveform_to_mel_tensor(window))
        end_times.append(end_time)

    batch = torch.stack(windows).to(device)

    with torch.no_grad():
        logits = model(batch)
        probs = torch.sigmoid(logits).cpu().numpy()

    row_probs = {}
    for end_time, window_probs in zip(end_times, probs):
        row_id = f"{soundscape_id}_{end_time}"
        row_probs.setdefault(row_id, []).append(window_probs)

    rows = []
    for row_id, prob_list in row_probs.items():
        avg_probs = np.mean(prob_list, axis=0)
        row = {"row_id": row_id}
        row.update({label: float(p) for label, p in zip(class_list, avg_probs)})
        rows.append(row)

    rows.sort(key=lambda r: int(r["row_id"].rsplit("_", 1)[1]))
    return rows


# ---------------------------------------------------------------- model ---


def build_resnet18(num_classes, pretrained=False):
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tvm.resnet18(weights=weights)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


TIMM_ARCHS = {
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "eca_nfnet_l0": "eca_nfnet_l0",
}


class TimmWrapper(nn.Module):
    def __init__(self, arch_key, num_classes, pretrained=False, input_size=None):
        super().__init__()
        model_name = TIMM_ARCHS[arch_key]
        self.base_model = timm.create_model(
            model_name, pretrained=pretrained, num_classes=num_classes, in_chans=1
        )
        if input_size is None:
            cfg = getattr(self.base_model, "default_cfg", {}) or {}
            input_size = cfg.get("input_size", (3, 384, 384))
        self.input_size = (input_size[1], input_size[2])

    def forward(self, x):
        x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.base_model(x)


class ViTSmall(nn.Module):
    def __init__(self, num_classes, pretrained=False, input_size=(224, 224)):
        super().__init__()
        self.base_model = timm.create_model(
            "vit_small_patch16_224", pretrained=pretrained, num_classes=num_classes, in_chans=1
        )
        self.input_size = input_size

    def forward(self, x):
        x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.base_model(x)


def build_model(arch, num_classes, pretrained=False):
    if arch == "resnet18":
        return build_resnet18(num_classes, pretrained=pretrained)
    if arch == "vit_small":
        return ViTSmall(num_classes, pretrained=pretrained)
    if arch in TIMM_ARCHS:
        return TimmWrapper(arch, num_classes, pretrained=pretrained)
    raise ValueError(f"unknown arch '{arch}'")


# ----------------------------------------------------------------- main ---


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tax = pd.read_csv(DATA_ROOT / "taxonomy.csv")
    class_list = sorted(tax["primary_label"].astype(str))

    model = build_model(ARCH, num_classes=len(class_list), pretrained=False).to(device)
    checkpoint = torch.load(MODEL_WEIGHTS_PATH, map_location=device)
    # Prefer EMA shadow weights if present (they generalize better), else
    # fall back to the raw model weights.
    if USE_EMA and "ema_state" in checkpoint:
        state = checkpoint["ema_state"]
        print("loaded EMA shadow weights")
    else:
        state = checkpoint["model_state"]
        print("loaded raw model weights")
    model.load_state_dict(state)
    model.eval()
    print(f"architecture: {ARCH}, weights: {MODEL_WEIGHTS_PATH}")

    test_dir = DATA_ROOT / "test_soundscapes"
    test_files = sorted(test_dir.glob("*.ogg"))
    print(f"found {len(test_files)} test soundscape files")

    all_rows = []
    start = time.time()
    for i, path in enumerate(test_files):
        rows = predict_soundscape(model, path, class_list, device, hop_seconds=HOP_SECONDS)
        all_rows.extend(rows)
        if i % 20 == 0:
            elapsed = time.time() - start
            per_file = elapsed / (i + 1)
            remaining = per_file * (len(test_files) - i - 1)
            print(f"  processed {i + 1}/{len(test_files)}  "
                  f"elapsed={elapsed:.1f}s  avg={per_file:.3f}s/file  est_remaining={remaining:.1f}s")

    total_elapsed = time.time() - start
    print(f"total inference time: {total_elapsed:.1f}s for {len(test_files)} files")

    submission = pd.DataFrame(all_rows, columns=["row_id"] + class_list)
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"wrote {len(submission)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()