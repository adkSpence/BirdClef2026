"""
BirdCLEF+ 2026 training kernel.

Self-contained (no local package import) since Kaggle script kernels run as
a single file. This mirrors src/birdclef/{dataset,model,split,weights,checkpoint,train}.py
exactly -- if you change the local package, port the change here too.
"""

import os
from pathlib import Path

import librosa
import librosa.feature
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tvm
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------- config ---

DATA_ROOT = Path("/kaggle/input/competitions/birdclef-2026")
CHECKPOINT_DIR = Path("/kaggle/working/checkpoints")
BATCH_SIZE = 32
EPOCHS = 15
LR = 3e-4
VAL_FRAC = 0.15
MIN_VAL_COUNT = 3

SR = 32000
DURATION_S = 5.0
N_SAMPLES = int(SR * DURATION_S)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

# -------------------------------------------------------------- dataset ---


class BirdClefDataset(Dataset):
    def __init__(self, df, audio_dir, class_list, train=True):
        self.df = df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.label_to_idx = {label: i for i, label in enumerate(class_list)}
        self.train = train

    def __len__(self):
        return len(self.df)

    def _load_fixed_length_waveform(self, path):
        audio_file, sr = librosa.load(path, sr=SR)

        if len(audio_file) > N_SAMPLES:
            if self.train:
                start = np.random.randint(0, len(audio_file) - N_SAMPLES + 1)
            else:
                start = 0
            audio_file = audio_file[start:start + N_SAMPLES]
        else:
            audio_file = np.pad(audio_file, (0, N_SAMPLES - len(audio_file)), mode="constant")

        return audio_file

    def _waveform_to_mel_tensor(self, y):
        mel_spectrogram = librosa.feature.melspectrogram(
            y=y, sr=SR, hop_length=HOP_LENGTH, n_fft=N_FFT, n_mels=N_MELS
        )
        mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)

        tensor = torch.from_numpy(mel_spectrogram).float()
        tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-6)
        return tensor.unsqueeze(0)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = os.path.join(self.audio_dir, row["filename"])
        audio = self._load_fixed_length_waveform(audio_path)
        label_idx = self.label_to_idx[row["primary_label"]]

        mel_tensor = self._waveform_to_mel_tensor(audio)
        return mel_tensor, label_idx


# ---------------------------------------------------------------- model ---


def build_resnet18(num_classes, pretrained=True):
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tvm.resnet18(weights=weights)

    old_conv1 = model.conv1
    new_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if pretrained:
        with torch.no_grad():
            new_conv1.weight.copy_(old_conv1.weight.mean(dim=1, keepdim=True))
    model.conv1 = new_conv1

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ---------------------------------------------------------------- split ---


def train_val_split(df, val_frac=0.15, min_val_count=3, seed=42):
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []

    for label, group in df.groupby("primary_label"):
        idx = group.index.to_numpy().copy()
        if len(idx) < min_val_count:
            train_idx.extend(idx)
            continue
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_frac)))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])

    train_df = df.loc[train_idx].reset_index(drop=True)
    val_df = df.loc[val_idx].reset_index(drop=True)
    return train_df, val_df


# -------------------------------------------------------------- weights ---


def compute_class_weights(df, class_list):
    counts = df["primary_label"].value_counts()
    weights = []
    for label in class_list:
        count = counts.get(label, 0)
        if count == 0:
            weights.append(1.0)
        else:
            weights.append(1.0 / (count ** 0.5))

    weights = torch.tensor(weights, dtype=torch.float32)
    weights = weights / weights.mean()
    return weights


# ------------------------------------------------------------ checkpoint ---


def save_checkpoint(path, model, optimizer, epoch, **extra):
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        **extra,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer=None, map_location=None):
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    start_epoch = checkpoint["epoch"] + 1
    extra = {
        k: v for k, v in checkpoint.items()
        if k not in ("epoch", "model_state", "optimizer_state")
    }
    return start_epoch, extra


# ---------------------------------------------------------------- train ---


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for specs, labels in loader:
            specs, labels = specs.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(specs)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * specs.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += specs.size(0)

    return total_loss / total, correct / total


def main():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    latest_ckpt = CHECKPOINT_DIR / "latest.pt"
    best_ckpt = CHECKPOINT_DIR / "best.pt"

    device = get_device()
    print("device:", device)

    tax = pd.read_csv(DATA_ROOT / "taxonomy.csv")
    class_list = sorted(tax["primary_label"].astype(str))

    df = pd.read_csv(DATA_ROOT / "train.csv")
    train_df, val_df = train_val_split(df, val_frac=VAL_FRAC, min_val_count=MIN_VAL_COUNT)
    print(f"train clips: {len(train_df)}  val clips: {len(val_df)}")

    audio_dir = DATA_ROOT / "train_audio"
    train_ds = BirdClefDataset(train_df, audio_dir=audio_dir, class_list=class_list, train=True)
    val_ds = BirdClefDataset(val_df, audio_dir=audio_dir, class_list=class_list, train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = build_resnet18(num_classes=len(class_list), pretrained=True).to(device)

    class_weights = compute_class_weights(train_df, class_list).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    start_epoch = 0
    best_val_loss = float("inf")
    if latest_ckpt.exists():
        start_epoch, extra = load_checkpoint(latest_ckpt, model, optimizer, map_location=device)
        best_val_loss = extra.get("best_val_loss", float("inf"))
        print(f"resumed from checkpoint at epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f} train_acc={train_acc:.3f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

        save_checkpoint(latest_ckpt, model, optimizer, epoch=epoch, best_val_loss=best_val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(best_ckpt, model, optimizer, epoch=epoch, best_val_loss=best_val_loss)
            print(f"  new best val_loss={val_loss:.4f}, saved to {best_ckpt}")


if __name__ == "__main__":
    main()
