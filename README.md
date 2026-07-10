# BirdCLEF+ 2026

Working through the [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026) Kaggle competition: identifying which species (birds, amphibians, mammals, reptiles, insects) are vocalizing in soundscape recordings from the Brazilian Pantanal.

##  Score to beat

The official competition is over, so nothing here counts for anything except to me. Each row has to beat the one above it.

| Model | Private | Public |
|---|---|---|
| ResNet18 (baseline, 15 epochs, no domain-shift handling) | 0.74868 | 0.71661 |

## The problem

- 234 target classes (mostly birds, plus amphibians, insects, mammals, one reptile), heavily imbalanced (some classes have 1 training clip, some ~500).
- Training data: short, clean, single-species recordings from xeno-canto / iNaturalist.
- Test data: noisy, multi-species 1-minute soundscapes from real field recorders.
- Core challenge: a model trained on clean isolated calls has to generalize to messy, multi-source field audio — significant domain shift between train and test distributions.

## Approach

Audio -> mel-spectrogram -> treat as an image -> CNN-based classifier (transfer learning from an ImageNet-pretrained backbone), trained with attention to class imbalance and the zero-shot classes that have no training examples at all.

## Layout

- `notebooks/` — exploratory work (EDA, visualization). Disposable; not where the real logic lives.
- `src/birdclef/` — the actual package (dataset, model, training loop), developed and run locally.
- `data/` — competition data, gitignored.
- `kaggle_kernels/` — scripts pushed to Kaggle to run at scale: `train/` (training kernel), `submit/` (inference/submission kernel), `model_weights/` (trained weights, uploaded as a Kaggle Dataset). Manually kept in sync with `src/birdclef/` — not auto-generated.

## Setup

```bash
uv sync
```

Requires a Kaggle API token at `~/.kaggle/access_token` to download competition data (`kaggle.json` is not supported by newer Kaggle CLI versions).

## Status

First working submission landed (see score above). Next: tackle domain shift (clean training clips vs. noisy test soundscapes) and try architecture/engineering improvements against the baseline.
