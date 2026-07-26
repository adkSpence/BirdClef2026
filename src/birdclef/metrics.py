import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


@torch.no_grad()
def evaluate_model(model, loader, device):
    """
    Run the model over a DataLoader and compute metrics for multi-label
    classification.

    Returns a dict with:
      - macro_auroc: unweighted mean of per-class AUROC, treating each class
        independently. This is the metric the competition optimizes.
      - micro_map: mean average precision aggregated across all classes,
        sensitive to overall ranking quality on rare classes.

    Classes with only one true label value in the batch are skipped for
    AUROC (roc_auc_score would raise), mirroring how the competition
    handles classes that never appear positive in a given slice.
    """
    model.eval()
    all_logits = []
    all_targets = []

    for specs, targets in loader:
        specs = specs.to(device)
        all_logits.append(model(specs).cpu())
        all_targets.append(targets)

    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))  # sigmoid

    aurocs = []
    for i in range(targets.shape[1]):
        if targets[:, i].sum() == 0 or targets[:, i].sum() == targets.shape[0]:
            continue  # undefined for single-class slices
        try:
            aurocs.append(roc_auc_score(targets[:, i], probs[:, i]))
        except ValueError:
            continue

    macro_auroc = float(np.mean(aurocs)) if aurocs else float("nan")

    try:
        micro_map = float(average_precision_score(targets, probs, average="micro"))
    except ValueError:
        micro_map = float("nan")

    return {"macro_auroc": macro_auroc, "micro_map": micro_map}