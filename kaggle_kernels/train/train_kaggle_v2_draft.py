"""
BirdCLEF+ 2026 training kernel.

Self-contained (no local package import) since Kaggle script kernels run as
a single file. This mirrors src/birdclef/{audio,augment,dataset,model,split,
weights,checkpoint,labels,ema,metrics,train}.py exactly -- if you change the
local package, port the change here too.
"""

import argparse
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
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset

# ---------------------------------------------------------------- config ---

DATA_ROOT = Path("/kaggle/input/competitions/birdclef-2026")
ARCH = "efficientnetv2_s"  # resnet18 | vit_small | efficientnetv2_s | convnext_tiny | eca_nfnet_l0
CHECKPOINT_DIR = Path(f"/kaggle/working/checkpoints_{ARCH}")
BATCH_SIZE = 32
EPOCHS = 30
LR = 3e-4
WEIGHT_DECAY = 1e-2
VAL_FRAC = 0.15
MIN_VAL_COUNT = 3
PATIENCE = 5
MIXUP_ALPHA = 0.2
SPEC_AUG = True
EMA_DECAY = 0.999
MONITOR = "soundscape_auroc"  # "soundscape_auroc" | "val_loss"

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


# --------------------------------------------------------------- augment ---


def spec_augment(spec, time_mask_param=80, freq_mask_param=24, n_time_masks=2, n_freq_masks=2):
    if spec.dim() != 3:
        raise ValueError(f"expected (1, n_mels, time); got {spec.shape}")
    out = spec.clone()
    _, n_mels, n_frames = out.shape
    for _ in range(n_freq_masks):
        if freq_mask_param > 0 and n_mels > 1:
            f = torch.randint(0, min(freq_mask_param, n_mels - 1), (1,)).item()
            f0 = torch.randint(0, n_mels - f, (1,)).item()
            out[:, f0:f0 + f, :] = 0.0
    for _ in range(n_time_masks):
        if time_mask_param > 0 and n_frames > 1:
            t = torch.randint(0, min(time_mask_param, n_frames - 1), (1,)).item()
            t0 = torch.randint(0, n_frames - t, (1,)).item()
            out[:, :, t0:t0 + t] = 0.0
    return out


def mixup_batch(specs, targets, alpha=0.2):
    if alpha <= 0:
        return specs, targets
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    perm = torch.randperm(specs.size(0), device=specs.device)
    mixed_specs = lam * specs + (1 - lam) * specs[perm]
    mixed_targets = lam * targets + (1 - lam) * targets[perm]
    return mixed_specs, mixed_targets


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
    def __init__(self, df, audio_dir, class_list, train=True, spec_aug=False):
        self.df = df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.class_list = class_list
        self.label_to_idx = {label: i for i, label in enumerate(class_list)}
        self.train = train
        self.spec_aug = spec_aug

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
        if self.spec_aug:
            mel_tensor = spec_augment(mel_tensor)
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


TIMM_ARCHS = {
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "eca_nfnet_l0": "eca_nfnet_l0",
}


class TimmWrapper(nn.Module):
    def __init__(self, arch_key, num_classes, pretrained=True, input_size=None):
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
    def __init__(self, num_classes, pretrained=True, input_size=(224, 224)):
        super().__init__()
        self.base_model = timm.create_model(
            "vit_small_patch16_224", pretrained=pretrained, num_classes=num_classes, in_chans=1
        )
        self.input_size = input_size

    def forward(self, x):
        x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.base_model(x)


def build_model(arch, num_classes, pretrained=True):
    if arch == "resnet18":
        return build_resnet18(num_classes, pretrained=pretrained)
    if arch == "vit_small":
        return ViTSmall(num_classes, pretrained=pretrained)
    if arch in TIMM_ARCHS:
        return TimmWrapper(arch, num_classes, pretrained=pretrained)
    raise ValueError(f"unknown arch '{arch}'")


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
    checkpoint = {"epoch": epoch, "model_state": model.state_dict(),
                  "optimizer_state": optimizer.state_dict(), **extra}
    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer=None, map_location=None):
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = checkpoint["epoch"] + 1
    extra = {k: v for k, v in checkpoint.items()
             if k not in ("epoch", "model_state", "optimizer_state")}
    return start_epoch, extra


# ------------------------------------------------------------------ ema ---


class ModelEMA:
    def __init__(self, model, decay=0.999):
        import copy
        self.decay = decay
        self.model = copy.deepcopy(model)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_p, model_p in zip(self.model.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(model_p, alpha=1 - self.decay)
        for ema_b, model_b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(model_b)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)


# --------------------------------------------------------------- metrics ---


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_logits = []
    all_targets = []
    for specs, targets in loader:
        specs = specs.to(device)
        all_logits.append(model(specs).cpu())
        all_targets.append(targets)
    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))

    aurocs = []
    for i in range(targets.shape[1]):
        if targets[:, i].sum() == 0 or targets[:, i].sum() == targets.shape[0]:
            continue
        try:
            aurocs.append(roc_auc_score(targets[:, i], probs[:, i]))
        except ValueError:
            continue
    macro_auroc = float(np.mean(aurocs)) if aurocs else float("nan")
    try:
        micro_map = float(average_precision_score(targets, probs, average="micro"))
    except ValueError:
        micro_map = float("nan")
    return {"macro_auroc": macro_auroc, "micro_map": micro_map}


# ---------------------------------------------------------------- train ---


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, criterion, optimizer, device, train, ema=None, mixup_alpha=0.0):
    model.train(train)
    total_loss = 0.0
    top1_hits = 0
    total = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for specs, targets in loader:
            specs, targets = specs.to(device), targets.to(device)
            if train and mixup_alpha > 0:
                specs, targets = mixup_batch(specs, targets, alpha=mixup_alpha)
            if train:
                optimizer.zero_grad()
            logits = model(specs)
            loss = criterion(logits, targets)
            if train:
                loss.backward()
                optimizer.step()
                if ema is not None:
                    ema.update(model)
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
    train_ds = BirdClefDataset(train_df, audio_dir=audio_dir, class_list=class_list, train=True, spec_aug=SPEC_AUG)
    val_ds = BirdClefDataset(val_df, audio_dir=audio_dir, class_list=class_list, train=False)

    soundscape_labels_path = DATA_ROOT / "train_soundscapes_labels.csv"
    combined_train_ds = train_ds
    soundscape_eval_ds = None
    monitor = MONITOR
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
        if monitor == "soundscape_auroc":
            print("  -> no soundscape data; falling back to val_loss for monitoring")
            monitor = "val_loss"

    train_loader = DataLoader(combined_train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    soundscape_eval_loader = None
    if soundscape_eval_ds is not None:
        soundscape_eval_loader = DataLoader(soundscape_eval_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(ARCH, num_classes=len(class_list), pretrained=True).to(device)
    print("architecture:", ARCH)

    pos_weight = compute_pos_weights(train_df, class_list).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    ema = ModelEMA(model, decay=EMA_DECAY) if EMA_DECAY > 0 else None
    if ema is not None:
        ema.model = ema.model.to(device)
    eval_model = ema.model if ema is not None else model

    start_epoch = 0
    best_metric = float("inf") if monitor == "val_loss" else -float("inf")
    epochs_without_improvement = 0
    if latest_ckpt.exists():
        start_epoch, extra = load_checkpoint(latest_ckpt, model, optimizer, map_location=device)
        best_metric = extra.get("best_metric", best_metric)
        if ema is not None and "ema_state" in extra:
            ema.load_state_dict(extra["ema_state"])
        print(f"resumed from checkpoint at epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        train_loss, train_hit = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True,
            ema=ema, mixup_alpha=MIXUP_ALPHA,
        )
        scheduler.step()

        val_metrics = evaluate_model(eval_model, val_loader, device)
        msg = (f"epoch {epoch:3d}  train_loss={train_loss:.4f} train_top1hit={train_hit:.3f}  "
               f"val_auroc={val_metrics['macro_auroc']:.4f} val_map={val_metrics['micro_map']:.4f}")

        sc_auroc = None
        if soundscape_eval_loader is not None:
            sc_metrics = evaluate_model(eval_model, soundscape_eval_loader, device)
            sc_auroc = sc_metrics["macro_auroc"]
            msg += f"  sc_auroc={sc_auroc:.4f} sc_map={sc_metrics['micro_map']:.4f}"
        print(msg)

        if monitor == "soundscape_auroc":
            current = sc_auroc if sc_auroc is not None else float("-inf")
            improved = current > best_metric
        else:
            current = -val_metrics["macro_auroc"]
            improved = current < best_metric

        extra = {"best_metric": best_metric, "monitor": monitor}
        if ema is not None:
            extra["ema_state"] = ema.state_dict()
        save_checkpoint(latest_ckpt, model, optimizer, epoch=epoch, **extra)

        if improved:
            best_metric = current
            epochs_without_improvement = 0
            save_checkpoint(best_ckpt, model, optimizer, epoch=epoch, **extra)
            print(f"  new best {monitor}={best_metric:.4f}, saved to {best_ckpt}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"  no {monitor} improvement for {PATIENCE} epochs, stopping early")
                break

    if soundscape_eval_loader is not None:
        sc_metrics = evaluate_model(eval_model, soundscape_eval_loader, device)
        print(f"final held-out soundscape eval: "
              f"auroc={sc_metrics['macro_auroc']:.4f} map={sc_metrics['micro_map']:.4f}")


if __name__ == "__main__":
    main()