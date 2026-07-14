"""
BirdCLEF+ 2026 training kernel.

Self-contained (no local package import) since Kaggle script kernels run as
a single file. This mirrors src/birdclef/{audio,dataset,model,split,weights,
checkpoint,labels,train}.py exactly -- if you change the local package, port
the change here too.
"""

import ast
import os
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
from torch.utils.data import ConcatDataset, DataLoader, Dataset

# ---------------------------------------------------------------- config ---

DATA_ROOT = Path("/kaggle/input/competitions/birdclef-2026")
ARCH = "vit_small"  # "resnet18" or "vit_small"
CHECKPOINT_DIR = Path(f"/kaggle/working/checkpoints_{ARCH}")
BATCH_SIZE = 32
EPOCHS = 30
LR = 3e-4
VAL_FRAC = 0.15
MIN_VAL_COUNT = 3
PATIENCE = 3

# soundscape training data is tiny (~570 windows) next to ~30K clean clips --
# without oversampling it would be under 2% of each epoch, effectively
# invisible. Repeating it ~10x brings it to roughly 15% of each epoch.
SOUNDSCAPE_REPEAT = 10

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


# ---------------------------------------------------------------- labels ---


def parse_secondary_labels(s):
    if not isinstance(s, str) or s.strip() == "":
        return []
    return ast.literal_eval(s)


def multi_hot(species_list, label_to_idx, num_classes):
    vec = np.zeros(num_classes, dtype=np.float32)
    for species in species_list:
        if species in label_to_idx:
            vec[label_to_idx[species]] = 1.0
    return vec


def _hhmmss_to_seconds(s):
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + int(sec)


def load_soundscape_labels(csv_path):
    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
    df["start_s"] = df["start"].apply(_hhmmss_to_seconds)
    df["end_s"] = df["end"].apply(_hhmmss_to_seconds)
    df["species_list"] = df["primary_label"].str.split(";")
    return df


def soundscape_train_eval_split(labels_df, eval_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    files = np.array(labels_df["filename"].unique(), dtype=object)
    rng.shuffle(files)

    n_eval = max(1, int(round(len(files) * eval_frac)))
    eval_files = set(files[:n_eval])

    eval_df = labels_df[labels_df["filename"].isin(eval_files)].reset_index(drop=True)
    train_df = labels_df[~labels_df["filename"].isin(eval_files)].reset_index(drop=True)
    return train_df, eval_df


# -------------------------------------------------------------- dataset ---


class BirdClefDataset(Dataset):
    def __init__(self, df, audio_dir, class_list, train=True):
        self.df = df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.class_list = class_list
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

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = os.path.join(self.audio_dir, row["filename"])
        audio = self._load_fixed_length_waveform(audio_path)

        species = [row["primary_label"]] + parse_secondary_labels(row.get("secondary_labels"))
        target = multi_hot(species, self.label_to_idx, len(self.class_list))

        mel_tensor = waveform_to_mel_tensor(audio)
        return mel_tensor, target


class SoundscapeDataset(Dataset):
    def __init__(self, labels_df, audio_dir, class_list):
        self.df = labels_df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.class_list = class_list
        self.label_to_idx = {label: i for i, label in enumerate(class_list)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = os.path.join(self.audio_dir, row["filename"])

        full_waveform, _ = librosa.load(audio_path, sr=SR)
        start_sample = int(row["start_s"] * SR)
        end_sample = int(row["end_s"] * SR)
        window = full_waveform[start_sample:end_sample]
        if len(window) < N_SAMPLES:
            window = np.pad(window, (0, N_SAMPLES - len(window)), mode="constant")

        target = multi_hot(row["species_list"], self.label_to_idx, len(self.class_list))

        mel_tensor = waveform_to_mel_tensor(window)
        return mel_tensor, target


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


class ViTSmall(nn.Module):
    def __init__(self, num_classes, pretrained=True, input_size=(224, 224)):
        super().__init__()
        self.base_model = timm.create_model(
            "vit_small_patch16_224", pretrained=pretrained, num_classes=num_classes, in_chans=1
        )
        self.input_size = input_size

    def forward(self, x):
        x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.base_model(x)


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


def compute_pos_weights(df, class_list, max_weight=20.0):
    label_to_idx = {label: i for i, label in enumerate(class_list)}
    num_classes = len(class_list)
    pos_counts = np.zeros(num_classes, dtype=np.float64)

    for _, row in df.iterrows():
        species = [row["primary_label"]] + parse_secondary_labels(row.get("secondary_labels"))
        pos_counts += multi_hot(species, label_to_idx, num_classes)

    total = len(df)
    pos_weights = []
    for count in pos_counts:
        if count == 0:
            pos_weights.append(1.0)
        else:
            neg_count = total - count
            weight = (neg_count / count) ** 0.5
            pos_weights.append(min(weight, max_weight))

    return torch.tensor(pos_weights, dtype=torch.float32)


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
    top1_hits = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for specs, targets in loader:
            specs, targets = specs.to(device), targets.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(specs)
            loss = criterion(logits, targets)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * specs.size(0)
            preds = logits.argmax(dim=1)
            top1_hits += targets[torch.arange(targets.size(0)), preds].sum().item()
            total += specs.size(0)

    return total_loss / total, top1_hits / total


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

    soundscape_labels_path = DATA_ROOT / "train_soundscapes_labels.csv"
    combined_train_ds = train_ds
    soundscape_eval_ds = None
    if soundscape_labels_path.exists():
        labels_df = load_soundscape_labels(soundscape_labels_path)
        sc_train_df, sc_eval_df = soundscape_train_eval_split(labels_df, eval_frac=0.2)
        print(f"soundscape windows: {len(sc_train_df)} train (x{SOUNDSCAPE_REPEAT}), {len(sc_eval_df)} held-out eval")

        soundscape_audio_dir = DATA_ROOT / "train_soundscapes"
        sc_train_ds = SoundscapeDataset(sc_train_df, audio_dir=soundscape_audio_dir, class_list=class_list)
        soundscape_eval_ds = SoundscapeDataset(sc_eval_df, audio_dir=soundscape_audio_dir, class_list=class_list)

        combined_train_ds = ConcatDataset([train_ds] + [sc_train_ds] * SOUNDSCAPE_REPEAT)
    else:
        print("no train_soundscapes_labels.csv found, training on train_audio only")

    train_loader = DataLoader(combined_train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    if ARCH == "vit_small":
        model = ViTSmall(num_classes=len(class_list), pretrained=True).to(device)
    else:
        model = build_resnet18(num_classes=len(class_list), pretrained=True).to(device)
    print("architecture:", ARCH)

    pos_weight = compute_pos_weights(train_df, class_list).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    if latest_ckpt.exists():
        start_epoch, extra = load_checkpoint(latest_ckpt, model, optimizer, map_location=device)
        best_val_loss = extra.get("best_val_loss", float("inf"))
        print(f"resumed from checkpoint at epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        train_loss, train_hit = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_hit = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f} train_top1hit={train_hit:.3f}  "
              f"val_loss={val_loss:.4f} val_top1hit={val_hit:.3f}")

        save_checkpoint(latest_ckpt, model, optimizer, epoch=epoch, best_val_loss=best_val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            save_checkpoint(best_ckpt, model, optimizer, epoch=epoch, best_val_loss=best_val_loss)
            print(f"  new best val_loss={val_loss:.4f}, saved to {best_ckpt}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"  no val_loss improvement for {PATIENCE} epochs, stopping early")
                break

    if soundscape_eval_ds is not None:
        soundscape_eval_loader = DataLoader(soundscape_eval_ds, batch_size=BATCH_SIZE, shuffle=False)
        sc_loss, sc_hit = run_epoch(model, soundscape_eval_loader, criterion, optimizer, device, train=False)
        print(f"held-out soundscape eval (realistic domain-shift check): "
              f"loss={sc_loss:.4f} top1hit={sc_hit:.3f}")


if __name__ == "__main__":
    main()
