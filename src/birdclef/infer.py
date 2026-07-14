import numpy as np
import librosa
import torch

from birdclef.audio import SR, N_SAMPLES, waveform_to_mel_tensor


def sliding_windows(waveform, window_samples=N_SAMPLES):
    """
    Split a full waveform into consecutive, non-overlapping windows of
    exactly window_samples. The last window is zero-padded if the waveform
    doesn't divide evenly (same padding logic as training, just applied
    per-chunk instead of to the whole clip).

    Yields (window, end_time_seconds) pairs. end_time_seconds is the
    row_id suffix the competition expects: 5, 10, 15, ... for each
    successive 5-second window.
    """
    n_windows = int(np.ceil(len(waveform) / window_samples))
    for i in range(n_windows):
        start = i * window_samples
        end = start + window_samples
        window = waveform[start:end]
        if len(window) < window_samples:
            window = np.pad(window, (0, window_samples - len(window)), mode="constant")
        end_time_seconds = (i + 1) * (window_samples // SR)
        yield window, end_time_seconds


def predict_soundscape(model, path, class_list, device):
    """
    Run inference on one full soundscape file. All of the file's windows
    (~12 for a 60s clip) are stacked into a single batch and run through
    the model in ONE forward pass, instead of one model call per window --
    this is the difference between ~7200 tiny GPU calls and ~600 batched
    ones across a full test set, which matters a lot for staying within
    the competition's inference time limit.

    Returns a list of dicts, one per 5-second window:
    {"row_id": ..., class_1: prob, class_2: prob, ...}
    """
    soundscape_id = path.stem
    waveform, _ = librosa.load(path, sr=SR)

    windows = []
    end_times = []
    for window, end_time in sliding_windows(waveform):
        windows.append(waveform_to_mel_tensor(window))
        end_times.append(end_time)

    batch = torch.stack(windows).to(device)  # (n_windows, 1, N_MELS, time_frames)

    model.eval()
    with torch.no_grad():
        logits = model(batch)
        # Use sigmoid since there could be more than 1 species of bird in a recording
        probs = torch.sigmoid(logits).cpu().numpy()  # (n_windows, num_classes)

    rows = []
    for end_time, window_probs in zip(end_times, probs):
        row = {"row_id": f"{soundscape_id}_{end_time}"}
        row.update({label: float(p) for label, p in zip(class_list, window_probs)})
        rows.append(row)

    return rows
