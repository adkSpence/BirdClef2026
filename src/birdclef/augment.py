"""
Audio and spectrogram augmentations for BirdCLEF training.

SpecAugment (time/freq masking) is applied on the mel spectrogram tensor.
MixUp is applied on (spectrogram, multi-hot target) pairs inside the
training loop, not here -- it needs the full batch.
"""

import torch


def spec_augment(
    spec,
    time_mask_param=80,
    freq_mask_param=24,
    n_time_masks=2,
    n_freq_masks=2,
):
    """
    Apply SpecAugment to a single mel spectrogram tensor of shape
    (1, n_mels, time_frames). Masks are applied in-place on a clone.

    - time_mask_param: max width of each time mask (in frames)
    - freq_mask_param: max width of each frequency mask (in mel bins)
    - n_time_masks / n_freq_masks: how many masks of each type to apply

    Values follow the original SpecAugment paper's defaults for 128-mel
    spectrograms and are mild enough not to destroy the signal.
    """
    if spec.dim() != 3:
        raise ValueError(f"expected (1, n_mels, time); got {spec.shape}")

    out = spec.clone()
    _, n_mels, n_frames = out.shape

    for _ in range(n_freq_masks):
        if freq_mask_param > 0 and n_mels > 1:
            f = torch.randint(0, min(freq_mask_param, n_mels - 1), (1,)).item()
            f0 = torch.randint(0, n_mels - f, (1,)).item()
            out[:, f0:f0 + f, :] = 0.0

    for _ in range(n_time_masks):
        if time_mask_param > 0 and n_frames > 1:
            t = torch.randint(0, min(time_mask_param, n_frames - 1), (1,)).item()
            t0 = torch.randint(0, n_frames - t, (1,)).item()
            out[:, :, t0:t0 + t] = 0.0

    return out


def mixup_batch(specs, targets, alpha=0.2):
    """
    MixUp for a batch of spectrograms and multi-hot targets.

    Returns (mixed_specs, mixed_targets). alpha is the Beta distribution
    parameter; alpha=0.2 means most mixes are fairly gentle (one sample
    dominates), which works well for fine-grained multi-label audio.

    Multi-label note: MixUp blends multi-hot vectors directly, so if sample
    A has species [1, 0, 1] and sample B has [0, 1, 1], a 70/30 mix yields
    [0.7, 0.3, 1.0] -- both species lists partially present. This is the
    intended behavior for BCEWithLogitsLoss.
    """
    if alpha <= 0:
        return specs, targets

    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    # sample a random permutation of the batch and blend
    perm = torch.randperm(specs.size(0), device=specs.device)
    mixed_specs = lam * specs + (1 - lam) * specs[perm]
    mixed_targets = lam * targets + (1 - lam) * targets[perm]
    return mixed_specs, mixed_targets