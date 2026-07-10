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


def waveform_to_mel_tensor(y):
    """
    Compute the mel spectrogram (N_FFT, HOP_LENGTH, N_MELS), convert to dB,
    normalize to zero mean / unit variance, and return a torch.Tensor of
    shape (1, N_MELS, time_frames).

    This is THE single definition of "how a waveform becomes model input" --
    both training (dataset.py) and inference (infer.py) call this, so the
    two can never silently drift out of sync with each other.
    """
    mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP_LENGTH, n_fft=N_FFT, n_mels=N_MELS)
    mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)

    tensor = torch.from_numpy(mel_spectrogram).float()
    tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-6)
    return tensor.unsqueeze(0)
