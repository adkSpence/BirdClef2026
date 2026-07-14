import ast

import numpy as np
import pandas as pd


def parse_secondary_labels(s):
    """
    train.csv stores secondary_labels as a string-encoded Python list,
    e.g. "[]" or "['326272', '67107']". ast.literal_eval safely parses
    this without executing arbitrary code (unlike eval()).
    """
    if not isinstance(s, str) or s.strip() == "":
        return []
    return ast.literal_eval(s)


def _hhmmss_to_seconds(s):
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + int(sec)


def load_soundscape_labels(csv_path):
    """
    Load train_soundscapes_labels.csv, drop the exact-duplicate rows we
    found on inspection (every window happens to appear twice, identically),
    and parse start/end into seconds + the semicolon-separated species
    string into a list, ready for SoundscapeDataset.
    """
    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
    df["start_s"] = df["start"].apply(_hhmmss_to_seconds)
    df["end_s"] = df["end"].apply(_hhmmss_to_seconds)
    df["species_list"] = df["primary_label"].str.split(";")
    return df


def soundscape_train_eval_split(labels_df, eval_frac=0.2, seed=42):
    """
    Split by FILE, not by window -- windows from the same recording share
    background noise/acoustic conditions, so splitting by window would let
    the model "recognize the recording" rather than genuinely generalize,
    silently leaking information between train and eval.
    """
    rng = np.random.default_rng(seed)
    files = np.array(labels_df["filename"].unique(), dtype=object)
    rng.shuffle(files)

    n_eval = max(1, int(round(len(files) * eval_frac)))
    eval_files = set(files[:n_eval])

    eval_df = labels_df[labels_df["filename"].isin(eval_files)].reset_index(drop=True)
    train_df = labels_df[~labels_df["filename"].isin(eval_files)].reset_index(drop=True)
    return train_df, eval_df


def multi_hot(species_list, label_to_idx, num_classes):
    """
    Build a multi-hot float vector of length num_classes: 1.0 for each
    species in species_list that's a known class, 0.0 elsewhere. Species
    not in label_to_idx (shouldn't normally happen, but real-world label
    data can be messy) are silently skipped rather than raising.
    """
    vec = np.zeros(num_classes, dtype=np.float32)
    for species in species_list:
        if species in label_to_idx:
            vec[label_to_idx[species]] = 1.0
    return vec
