import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch

from birdclef.audio import DURATION_S, SR, N_SAMPLES, waveform_to_mel_tensor
from birdclef.model import build_model


def sliding_windows(waveform, window_samples=N_SAMPLES, hop_samples=None):
    """
    Split a full waveform into windows of exactly window_samples, with an
    optional hop smaller than window_samples for overlapping-window TTA.

    hop_samples=None (default): non-overlapping, equivalent to the original
      competition-window cadence (5s, 10s, 15s, ...).
    hop_samples < window_samples: overlapping windows. Each window's
      prediction is averaged into its time slot, so a 2.5s hop over a 5s
      window produces two looks at each moment of audio -> smoother, more
      robust predictions. This is the standard BirdCLEF inference TTA.

    Yields (window, end_time_seconds) pairs. end_time_seconds is the
    row_id suffix the competition expects: 5, 10, 15, ... for each
    successive 5-second window, regardless of hop.
    """
    if hop_samples is None:
        hop_samples = window_samples

    n_windows = int(np.ceil((len(waveform) - window_samples) / hop_samples)) + 1
    n_windows = max(1, n_windows)

    # The row_id cadence is fixed at 5s boundaries by the competition,
    # so end_time is always computed from the non-overlapping grid even
    # when we use overlapping windows internally.
    for i in range(n_windows):
        start = i * hop_samples
        end = start + window_samples
        window = waveform[start:end]
        if len(window) < window_samples:
            window = np.pad(window, (0, window_samples - len(window)), mode="constant")
        # Map to the nearest 5s boundary the competition expects.
        end_time_seconds = int(round(end / SR / DURATION_S)) * DURATION_S
        yield window, int(end_time_seconds)


def predict_soundscape(model, path, class_list, device, hop_seconds=None):
    """
    Run inference on one full soundscape file. All of the file's windows
    (~12 for a 60s clip, more with overlapping hop) are stacked into a
    single batch and run through the model in ONE forward pass, instead of
    one model call per window -- this is the difference between ~7200 tiny
    GPU calls and ~600 batched ones across a full test set, which matters
    a lot for staying within the competition's inference time limit.

    If hop_seconds is set (e.g. 2.5), overlapping windows are produced and
    averaged per row_id for test-time augmentation.

    Returns a list of dicts, one per 5-second window:
    {"row_id": ..., class_1: prob, class_2: prob, ...}
    """
    soundscape_id = path.stem
    waveform, _ = librosa.load(path, sr=SR)

    hop_samples = int(hop_seconds * SR) if hop_seconds is not None else None

    windows = []
    end_times = []
    for window, end_time in sliding_windows(waveform, hop_samples=hop_samples):
        windows.append(waveform_to_mel_tensor(window))
        end_times.append(end_time)

    batch = torch.stack(windows).to(device)  # (n_windows, 1, N_MELS, time_frames)

    model.eval()
    with torch.no_grad():
        logits = model(batch)
        # Use sigmoid since there could be more than 1 species of bird in a recording
        probs = torch.sigmoid(logits).cpu().numpy()  # (n_windows, num_classes)

    # Average overlapping-window predictions back onto each row_id.
    row_probs = {}
    for end_time, window_probs in zip(end_times, probs):
        row_id = f"{soundscape_id}_{end_time}"
        if row_id not in row_probs:
            row_probs[row_id] = []
        row_probs[row_id].append(window_probs)

    rows = []
    for row_id, prob_list in row_probs.items():
        avg_probs = np.mean(prob_list, axis=0)
        row = {"row_id": row_id}
        row.update({label: float(p) for label, p in zip(class_list, avg_probs)})
        rows.append(row)

    # sort by end_time so the output reads naturally
    rows.sort(key=lambda r: int(r["row_id"].rsplit("_", 1)[1]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--weights", required=True, help="path to model checkpoint (.pt)")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--arch", default="efficientnetv2_s",
                        choices=["resnet18", "vit_small", "efficientnetv2_s", "convnext_tiny", "eca_nfnet_l0"])
    parser.add_argument("--hop-seconds", type=float, default=None,
                        help="overlapping-window hop in seconds (e.g. 2.5 for TTA); default non-overlapping")
    parser.add_argument("--use-ema", action="store_true",
                        help="load EMA shadow weights from checkpoint if present")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    data_root = Path(args.data_root)
    tax = pd.read_csv(data_root / "taxonomy.csv")
    class_list = sorted(tax["primary_label"].astype(str))

    model = build_model(args.arch, num_classes=len(class_list), pretrained=False).to(device)
    checkpoint = torch.load(args.weights, map_location=device)
    state = checkpoint["ema_state"] if args.use_ema and "ema_state" in checkpoint else checkpoint["model_state"]
    model.load_state_dict(state)
    model.eval()
    print(f"loaded weights from {args.weights}" + (" (EMA)" if state is not checkpoint.get("model_state") else ""))

    test_dir = data_root / "test_soundscapes"
    test_files = sorted(test_dir.glob("*.ogg"))
    print(f"found {len(test_files)} test soundscape files")

    all_rows = []
    for i, path in enumerate(test_files):
        rows = predict_soundscape(model, path, class_list, device, hop_seconds=args.hop_seconds)
        all_rows.extend(rows)
        if (i + 1) % 20 == 0 or (i + 1) == len(test_files):
            print(f"  processed {i + 1}/{len(test_files)}")

    submission = pd.DataFrame(all_rows, columns=["row_id"] + class_list)
    submission.to_csv(args.output, index=False)
    print(f"wrote {len(submission)} rows to {args.output}")


if __name__ == "__main__":
    main()