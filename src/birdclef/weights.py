import numpy as np
import torch

from birdclef.labels import multi_hot, parse_secondary_labels


def compute_pos_weights(df, class_list, max_weight=20.0):
    """
    Per-class pos_weight for nn.BCEWithLogitsLoss, using primary_label +
    secondary_labels together (multi-label counts, not single-label).

    pos_weight semantics differ from CrossEntropyLoss's per-example weight:
    pos_weight=1.0 is neutral; values >1 make the loss penalize a MISSED
    positive of that class more heavily, which is what we want for rare
    classes (raise recall on species we rarely see). The natural formula is
    num_negative / num_positive per class, dampened with sqrt (same reasoning
    as before -- a class with 1-2 positives would otherwise get an extreme,
    training-destabilizing weight) and capped at max_weight as a hard safety
    limit.

    Classes with zero positive examples get a placeholder pos_weight of 1.0
    -- they never appear as a positive target, so this value is never
    actually used, but BCEWithLogitsLoss still needs a finite number here.
    """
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
