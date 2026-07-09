import torch


def compute_class_weights(df, class_list):
    """
    Per-class loss weights using 1/sqrt(count) inverse-frequency weighting,
    indexed to match class_list order (same order used for label_to_idx).

    Classes with zero training examples get a placeholder weight of 1.0 --
    since they never appear as a target, their weight is never actually
    used by CrossEntropyLoss, but we still need a valid (non-inf) number
    in the tensor.

    Weights are normalized to have mean 1.0, so the overall loss scale
    stays comparable to unweighted training (only the *relative* per-class
    emphasis changes).
    """
    counts = df["primary_label"].value_counts()
    weights = []
    for label in class_list:
        count = counts.get(label, 0)
        if count == 0:
            weights.append(1.0)
        else:
            weights.append(1.0 / (count ** 0.5))

    weights = torch.tensor(weights, dtype=torch.float32)
    weights = weights / weights.mean()
    return weights
