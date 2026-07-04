# BirdCLEF+ 2026

Working through the [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026) Kaggle competition: identifying which species (birds, amphibians, mammals, reptiles, insects) are vocalizing in soundscape recordings from the Brazilian Pantanal.

## The problem

- 234 target classes (mostly birds, plus amphibians, insects, mammals, one reptile), heavily imbalanced (some classes have 1 training clip, some ~500).
- Training data: short, clean, single-species recordings from xeno-canto / iNaturalist.
- Test data: noisy, multi-species 1-minute soundscapes from real field recorders.
- Core challenge: a model trained on clean isolated calls has to generalize to messy, multi-source field audio — significant domain shift between train and test distributions.

## Approach

Audio -> mel-spectrogram -> treat as an image -> CNN-based classifier (transfer learning from an ImageNet-pretrained backbone), trained with attention to class imbalance and the zero-shot classes that have no training examples at all.

## Layout

- `notebooks/` — exploratory work (EDA, visualization). Disposable; not where the real logic lives.
- `src/birdclef/` — the actual package (dataset, model, training loop) once code stabilizes out of the notebooks.
- `data/` — competition data, gitignored.
- `submission/` — final Kaggle inference notebook, assembled from `src/birdclef` once the pipeline works.

## Setup

```bash
uv sync
```

Requires a Kaggle API token at `~/.kaggle/access_token` to download competition data (`kaggle.json` is not supported by newer Kaggle CLI versions).

## Status

Early stage: data exploration and pipeline scaffolding.
