import librosa
import librosa.feature
import numpy as np
import torch

SR = 32000
DURATION_S = 5.0
N_SAMPLES = int(SR * DURATION_S)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
FMIN = 40  # capture low-frequency amphibian/mammal calls
FMAX = 16000  # Nyquist at SR=32000; bird vocalizations rarely exceed this


def waveform_to_mel_tensor(y):
    """
    Compute the mel spectrogram (N_FFT, HOP_LENGTH, N_MELS, FMIN, FMAX),
    apply PCEN (Per-Channel Energy Normalization), and return a torch.Tensor
    of shape (1, N_MELS, time_frames).

    PCEN replaces the classic dB + per-instance z-score pipeline. It was
    designed for bioacoustics: it preserves quiet/distant calls that
    per-instance standardization crushes, handles dynamic range without
    a manual ref=np.max, and normalizes across recordings so quiet and
    loud clips are on the same footing. No additional normalization is
    needed -- PCEN's output is already well-scaled.

    This is THE single definition of "how a waveform becomes model input" --
    both training (dataset.py) and inference (infer.py) call this, so the
    two can never silently drift out of sync with each other.
    """
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
    )
    # PCEN expects float32; the 2**31 scaling matches librosa's internal
    # expectation for integer-valued power spectrograms.
    mel_spectrogram = librosa.pcen(
        mel_spectrogram * (2**31), sr=SR, hop_length=HOP_LENGTH
    )

    tensor = torch.from_numpy(mel_spectrogram).float()
    return tensor.unsqueeze(0)