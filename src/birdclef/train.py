import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from birdclef.checkpoint import load_checkpoint, save_checkpoint
from birdclef.dataset import BirdClefDataset, SoundscapeDataset
from birdclef.labels import load_soundscape_labels, soundscape_train_eval_split
from birdclef.model import ViTSmall, build_resnet18
from birdclef.split import train_val_split
from birdclef.weights import compute_pos_weights

# soundscape training data is tiny (~570 windows) next to ~30K clean clips --
# without oversampling it would be under 2% of each epoch, effectively
# invisible. Repeating it ~10x brings it to roughly 15% of each epoch: enough
# to matter, not so much that the model just memorizes those few recordings.
SOUNDSCAPE_REPEAT = 10


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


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
            # multi-label "accuracy" analog: does the model's single highest-
            # confidence guess land on ANY of the true present species?
            preds = logits.argmax(dim=1)
            top1_hits += targets[torch.arange(targets.size(0)), preds].sum().item()
            total += specs.size(0)

    return total_loss / total, top1_hits / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--min-val-count", type=int, default=3)
    parser.add_argument("--patience", type=int, default=3,
                         help="stop if val_loss hasn't improved for this many epochs")
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "vit_small"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = checkpoint_dir / "latest.pt"
    best_ckpt = checkpoint_dir / "best.pt"

    device = get_device()
    print("device:", device)

    tax = pd.read_csv(data_root / "taxonomy.csv")
    class_list = sorted(tax["primary_label"].astype(str))

    df = pd.read_csv(data_root / "train.csv")
    train_df, val_df = train_val_split(df, val_frac=args.val_frac, min_val_count=args.min_val_count)
    print(f"train clips: {len(train_df)}  val clips: {len(val_df)}")

    audio_dir = data_root / "train_audio"
    train_ds = BirdClefDataset(train_df, audio_dir=audio_dir, class_list=class_list, train=True)
    val_ds = BirdClefDataset(val_df, audio_dir=audio_dir, class_list=class_list, train=False)

    soundscape_labels_path = data_root / "train_soundscapes_labels.csv"
    combined_train_ds = train_ds
    soundscape_eval_ds = None
    if soundscape_labels_path.exists():
        labels_df = load_soundscape_labels(soundscape_labels_path)
        sc_train_df, sc_eval_df = soundscape_train_eval_split(labels_df, eval_frac=0.2)
        print(f"soundscape windows: {len(sc_train_df)} train (x{SOUNDSCAPE_REPEAT}), {len(sc_eval_df)} held-out eval")

        soundscape_audio_dir = data_root / "train_soundscapes"
        sc_train_ds = SoundscapeDataset(sc_train_df, audio_dir=soundscape_audio_dir, class_list=class_list)
        soundscape_eval_ds = SoundscapeDataset(sc_eval_df, audio_dir=soundscape_audio_dir, class_list=class_list)

        combined_train_ds = ConcatDataset([train_ds] + [sc_train_ds] * SOUNDSCAPE_REPEAT)
    else:
        print("no train_soundscapes_labels.csv found, training on train_audio only")

    train_loader = DataLoader(combined_train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    if args.arch == "vit_small":
        model = ViTSmall(num_classes=len(class_list), pretrained=True).to(device)
    else:
        model = build_resnet18(num_classes=len(class_list), pretrained=True).to(device)
    print("architecture:", args.arch)

    pos_weight = compute_pos_weights(train_df, class_list).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    if latest_ckpt.exists():
        start_epoch, extra = load_checkpoint(latest_ckpt, model, optimizer, map_location=device)
        best_val_loss = extra.get("best_val_loss", float("inf"))
        print(f"resumed from checkpoint at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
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
            if epochs_without_improvement >= args.patience:
                print(f"  no val_loss improvement for {args.patience} epochs, stopping early")
                break

    if soundscape_eval_ds is not None:
        soundscape_eval_loader = DataLoader(soundscape_eval_ds, batch_size=args.batch_size, shuffle=False)
        sc_loss, sc_hit = run_epoch(model, soundscape_eval_loader, criterion, optimizer, device, train=False)
        print(f"held-out soundscape eval (realistic domain-shift check): "
              f"loss={sc_loss:.4f} top1hit={sc_hit:.3f}")


if __name__ == "__main__":
    main()
