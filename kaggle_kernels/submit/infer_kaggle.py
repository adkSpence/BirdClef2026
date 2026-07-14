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
import torch
import torch.nn as nn
import torchvision.models as tvm

# ---------------------------------------------------------------- config ---

DATA_ROOT = Path("/kaggle/input/competitions/birdclef-2026")
MODEL_WEIGHTS_PATH = Path("/kaggle/input/datasets/adkspence/birdclef-2026-resnet18-weights/model.pt")
OUTPUT_PATH = Path("/kaggle/working/submission.csv")

SR = 32000
DURATION_S = 5.0
N_SAMPLES = int(SR * DURATION_S)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

# ----------------------------------------------------------------- audio ---


def waveform_to_mel_tensor(y):
    mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP_LENGTH, n_fft=N_FFT, n_mels=N_MELS)
    mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)

    tensor = torch.from_numpy(mel_spectrogram).float()
    tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-6)
    return tensor.unsqueeze(0)


def sliding_windows(waveform, window_samples=N_SAMPLES):
    n_windows = int(np.ceil(len(waveform) / window_samples))
    for i in range(n_windows):
        start = i * window_samples
        end = start + window_samples
        window = waveform[start:end]
        if len(window) < window_samples:
            window = np.pad(window, (0, window_samples - len(window)), mode="constant")
        end_time_seconds = (i + 1) * (window_samples // SR)
        yield window, end_time_seconds


def predict_soundscape(model, path, class_list, device):
    """
    All of a file's windows (~12 for a 60s clip) are stacked into ONE batch
    and run through the model in a single forward pass, instead of one
    model call per window. This is the fix for the previous submission
    timing out -- ~600 files x 12 windows = 7200 tiny sequential GPU calls
    was far too slow; batching per-file cuts that to ~600 batched calls.
    """
    soundscape_id = path.stem
    waveform, _ = librosa.load(path, sr=SR)

    windows = []
    end_times = []
    for window, end_time in sliding_windows(waveform):
        windows.append(waveform_to_mel_tensor(window))
        end_times.append(end_time)

    batch = torch.stack(windows).to(device)

    with torch.no_grad():
        logits = model(batch)
        # sigmoid, not softmax: model is trained multi-label (BCEWithLogitsLoss),
        # so each class's probability is independent, not competing.
        probs = torch.sigmoid(logits).cpu().numpy()

    rows = []
    for end_time, window_probs in zip(end_times, probs):
        row = {"row_id": f"{soundscape_id}_{end_time}"}
        row.update({label: float(p) for label, p in zip(class_list, window_probs)})
        rows.append(row)

    return rows


# ---------------------------------------------------------------- model ---


def build_resnet18(num_classes, pretrained=False):
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tvm.resnet18(weights=weights)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ----------------------------------------------------------------- main ---


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tax = pd.read_csv(DATA_ROOT / "taxonomy.csv")
    class_list = sorted(tax["primary_label"].astype(str))

    model = build_resnet18(num_classes=len(class_list), pretrained=False).to(device)
    checkpoint = torch.load(MODEL_WEIGHTS_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print("model weights loaded")

    test_dir = DATA_ROOT / "test_soundscapes"
    test_files = sorted(test_dir.glob("*.ogg"))
    print(f"found {len(test_files)} test soundscape files")

    all_rows = []
    start = time.time()
    for i, path in enumerate(test_files):
        rows = predict_soundscape(model, path, class_list, device)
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
