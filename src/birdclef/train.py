import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from birdclef.augment import mixup_batch
from birdclef.checkpoint import load_checkpoint, save_checkpoint
from birdclef.dataset import BirdClefDataset, SoundscapeDataset
from birdclef.ema import ModelEMA
from birdclef.labels import load_soundscape_labels, soundscape_train_eval_split
from birdclef.metrics import evaluate_model
from birdclef.model import build_model
from birdclef.split import train_val_split
from birdclef.weights import compute_pos_weights

# soundscape training data is tiny (~570 windows) next to ~30K clean clips --
# without oversampling it would be under 2% of each epoch, effectively
# invisible. Repeating it ~10x brings it to roughly 15% of each epoch: enough
# to matter, not so much that the model just memorizes those few recordings.
SOUNDSCAPE_REPEAT = 10


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def run_epoch(model, loader, criterion, optimizer, device, train, ema=None, mixup_alpha=0.0):
    """
    One pass over the DataLoader.

    - train=True: forward, backward, optimizer step, EMA update. Applies
      MixUp with the given alpha (0 disables it).
    - train=False: inference-only (no_grad), no augmentation. Returns loss
      and a top-1-hit metric for quick human-readable progress; the real
      model-selection metric (macro AUROC) is computed separately by
      evaluate_model() on whichever loader we care about.

    ema is only updated when train=True; it tracks the optimizer's steps.
    """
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
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--min-val-count", type=int, default=3)
    parser.add_argument("--patience", type=int, default=5,
                        help="stop if monitored metric hasn't improved for this many epochs")
    parser.add_argument("--arch", default="efficientnetv2_s",
                        choices=["resnet18", "vit_small", "efficientnetv2_s", "convnext_tiny", "eca_nfnet_l0"])
    parser.add_argument("--mixup-alpha", type=float, default=0.2,
                        help="MixUp beta parameter; 0 disables")
    parser.add_argument("--spec-aug", action="store_true", default=True,
                        help="apply SpecAugment in the training Dataset")
    parser.add_argument("--no-spec-aug", dest="spec_aug", action="store_false")
    parser.add_argument("--ema-decay", type=float, default=0.999,
                        help="EMA decay; 0 disables EMA")
    parser.add_argument("--monitor", default="soundscape_auroc",
                        choices=["val_loss", "soundscape_auroc"],
                        help="which metric to use for best-checkpoint / early stopping")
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
    train_ds = BirdClefDataset(
        train_df, audio_dir=audio_dir, class_list=class_list, train=True, spec_aug=args.spec_aug
    )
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
        if args.monitor == "soundscape_auroc":
            print("  -> no soundscape data; falling back to val_loss for monitoring")
            args.monitor = "val_loss"

    train_loader = DataLoader(combined_train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    soundscape_eval_loader = None
    if soundscape_eval_ds is not None:
        soundscape_eval_loader = DataLoader(soundscape_eval_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(args.arch, num_classes=len(class_list), pretrained=True).to(device)
    print("architecture:", args.arch)

    pos_weight = compute_pos_weights(train_df, class_list).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Cosine annealing: LR smoothly decays to ~0 over training. Better than
    # constant LR for fine-grained tasks -- later epochs do useful work at a
    # smaller LR instead of bouncing around the optimum at full LR.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # EMA shadow model, used for all evaluation and checkpointing. The real
    # model is what gets gradient updates; the EMA is what we eval/save.
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        ema.model = ema.model.to(device)
    eval_model = ema.model if ema is not None else model

    start_epoch = 0
    best_metric = float("inf") if args.monitor == "val_loss" else -float("inf")
    epochs_without_improvement = 0
    if latest_ckpt.exists():
        start_epoch, extra = load_checkpoint(latest_ckpt, model, optimizer, map_location=device)
        best_metric = extra.get("best_metric", best_metric)
        if ema is not None and "ema_state" in extra:
            ema.load_state_dict(extra["ema_state"])
        print(f"resumed from checkpoint at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        train_loss, train_hit = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True,
            ema=ema, mixup_alpha=args.mixup_alpha,
        )
        scheduler.step()

        # --- evaluation on val (clean clips) + held-out soundscape ---
        val_metrics = evaluate_model(eval_model, val_loader, device)
        msg = (f"epoch {epoch:3d}  train_loss={train_loss:.4f} train_top1hit={train_hit:.3f}  "
               f"val_auroc={val_metrics['macro_auroc']:.4f} val_map={val_metrics['micro_map']:.4f}")

        sc_auroc = None
        if soundscape_eval_loader is not None:
            sc_metrics = evaluate_model(eval_model, soundscape_eval_loader, device)
            sc_auroc = sc_metrics["macro_auroc"]
            msg += f"  sc_auroc={sc_auroc:.4f} sc_map={sc_metrics['micro_map']:.4f}"
        print(msg)

        # --- checkpoint on the MONITORED metric ---
        # For soundscape_auroc (default): higher is better.
        # For val_loss (legacy): we negate val AUROC so "lower is better".
        if args.monitor == "soundscape_auroc":
            current = sc_auroc if sc_auroc is not None else float("-inf")
            improved = current > best_metric
        else:
            current = -val_metrics["macro_auroc"]
            improved = current < best_metric

        extra = {"best_metric": best_metric, "monitor": args.monitor}
        if ema is not None:
            extra["ema_state"] = ema.state_dict()
        save_checkpoint(latest_ckpt, model, optimizer, epoch=epoch, **extra)

        if improved:
            best_metric = current
            epochs_without_improvement = 0
            save_checkpoint(best_ckpt, model, optimizer, epoch=epoch, **extra)
            print(f"  new best {args.monitor}={best_metric:.4f}, saved to {best_ckpt}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"  no {args.monitor} improvement for {args.patience} epochs, stopping early")
                break

    # final held-out soundscape eval summary
    if soundscape_eval_loader is not None:
        sc_metrics = evaluate_model(eval_model, soundscape_eval_loader, device)
        print(f"final held-out soundscape eval (realistic domain-shift check): "
              f"auroc={sc_metrics['macro_auroc']:.4f} map={sc_metrics['micro_map']:.4f}")


if __name__ == "__main__":
    main()