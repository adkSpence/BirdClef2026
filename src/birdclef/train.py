import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from birdclef.checkpoint import load_checkpoint, save_checkpoint
from birdclef.dataset import BirdClefDataset
from birdclef.model import build_resnet18
from birdclef.split import train_val_split
from birdclef.weights import compute_class_weights


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--min-val-count", type=int, default=3)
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

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = build_resnet18(num_classes=len(class_list), pretrained=True).to(device)

    class_weights = compute_class_weights(train_df, class_list).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    best_val_loss = float("inf")
    if latest_ckpt.exists():
        start_epoch, extra = load_checkpoint(latest_ckpt, model, optimizer, map_location=device)
        best_val_loss = extra.get("best_val_loss", float("inf"))
        print(f"resumed from checkpoint at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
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
