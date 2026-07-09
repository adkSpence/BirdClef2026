import numpy as np


def train_val_split(df, val_frac=0.15, min_val_count=3, seed=42):
    """
    Stratified split by primary_label. Classes with fewer than min_val_count
    total clips are kept entirely in train -- there isn't enough data to hold
    an example out without either starving training or validating on a class
    the model never trained on.
    """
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
