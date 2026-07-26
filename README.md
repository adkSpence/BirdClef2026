# BirdCLEF+ 2026

Working through the [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026) Kaggle competition: identifying which species (birds, amphibians, mammals, reptiles, insects) are vocalizing in soundscape recordings from the Brazilian Pantanal.

## 🏆 Score to beat

The official competition is over, so nothing here counts for anything — except to me. Each row has to beat the one above it.

| Model | Private | Public |
|---|---|---|
| ResNet18 (baseline, 15 epochs, no domain-shift handling) | 0.74868 | 0.71661 |
| + multi-label (secondary labels + soundscape data) + early stopping | **0.79833** | **0.81462** |

**Target: mid-to-high 80s, then the 90s.**

## The problem

- 234 target classes (mostly birds, plus amphibians, insects, mammals, one reptile), heavily imbalanced (some classes have 1 training clip, some ~500).
- Training data: short, clean, single-species recordings from xeno-canto / iNaturalist.
- Test data: noisy, multi-species 1-minute soundscapes from real field recorders.
- Core challenge: a model trained on clean isolated calls has to generalize to messy, multi-source field audio — significant domain shift between train and test distributions.

## Approach

Audio -> mel-spectrogram -> treat as an image -> CNN-based classifier (transfer learning from an ImageNet-pretrained backbone), trained with attention to class imbalance and the zero-shot classes that have no training examples at all.

Multi-label, not single-label: a clip's `secondary_labels` and real `train_soundscapes_labels.csv` windows (noisy, multi-species recordings, closer to the actual test distribution) are trained on jointly with `BCEWithLogitsLoss`, since recordings genuinely can contain more than one audible species at once. Early stopping on validation loss to avoid the overfitting a fixed-epoch-count run was prone to.

### Current improvement track (targeting +0.03–0.06 AUC)

Based on a literature audit of recent BirdCLEF winning solutions:

**Audio pipeline**
- **PCEN** (Per-Channel Energy Normalization) replaces `power_to_db` + per-instance z-score. Designed for bioacoustics — preserves quiet/distant calls, normalizes dynamic range across recordings.
- Tighter mel filterbank (`fmin=40 Hz`, `fmax=16000 Hz`) focused on vocalization-relevant bands.

**Augmentation** (was previously zero — biggest gap vs literature)
- **MixUp** (α=0.2) on spectrogram batches — highest-ROI augmentation for audio classification, especially with class imbalance.
- **SpecAugment** (time/frequency masking) in the training Dataset.

**Training**
- **AdamW** + **cosine annealing** LR schedule (fixed LR was suboptimal for fine-grained tasks).
- **EMA** (Exponential Moving Average) of weights — reliable +0.005–0.01 on fine-grained tasks.
- **Soundscape AUROC** as the checkpoint-selection metric (was val_loss on clean clips — now selects checkpoints that generalize to the test distribution).

**Architecture**
- **EfficientNetV2-S** as the new default backbone (was ResNet18). Also supports ConvNeXt-Tiny and ECA-NFNet-L0 via `timm`.
- Fixed the train/infer architecture mismatch bug (train kernel saved ViT-Small, infer kernel hardcoded ResNet18).

**Inference**
- **Overlapping-window TTA** (2.5s hop averaged onto the 5s grid) — typically +0.005–0.01.
- Loads EMA shadow weights by default.

## Layout

- `notebooks/` — exploratory work (EDA, visualization). Disposable; not where the real logic lives.
- `src/birdclef/` — the actual package (`audio`, `augment`, `dataset`, `model`, `ema`, `metrics`, `train`, `infer`, ...), developed and run locally.
- `data/` — competition data, gitignored.
- `kaggle_kernels/` — scripts pushed to Kaggle to run at scale: `train/` (training kernel), `submit/` (inference/submission kernel), `model_weights/` (trained weights, uploaded as a Kaggle Dataset). Manually kept in sync with `src/birdclef/` — not auto-generated.

## Setup

```bash
uv sync
```

Requires a Kaggle API token at `~/.kaggle/access_token` to download competition data (`kaggle.json` is not supported by newer Kaggle CLI versions).

## Status

Multi-label training (secondary labels + real soundscape data) and early stopping meaningfully beat the single-label baseline. Now implementing the literature-backed improvement track (PCEN, MixUp, SpecAugment, EfficientNetV2-S, AdamW+cosine, EMA, soundscape-AUROC checkpointing, overlapping-window TTA) to push from 0.79 → high 80s / 90s.