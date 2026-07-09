import torch


def save_checkpoint(path, model, optimizer, epoch, **extra):
    """
    Save everything needed to resume training later:
    - model weights
    - optimizer state (Adam's momentum/variance buffers -- resuming without
      these means the first steps after resume are effectively cold-started)
    - current epoch number
    - anything else worth keeping (e.g. best_val_loss), passed as extra kwargs
    """
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        **extra,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer=None, map_location=None):
    """
    Load a checkpoint into model (and optimizer, if provided).
    Returns (start_epoch, extra) so the training loop knows where to resume:
    start_epoch = the checkpoint's epoch + 1 (the next epoch to run).
    """
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    start_epoch = checkpoint["epoch"] + 1
    extra = {
        k: v for k, v in checkpoint.items()
        if k not in ("epoch", "model_state", "optimizer_state")
    }
    return start_epoch, extra
