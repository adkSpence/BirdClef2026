from pathlib import Path

import librosa
import librosa.feature
import numpy as np
import torch
import os
from torch.utils.data import Dataset

SR = 32000
DURATION_S = 5.0
N_SAMPLES = int(SR * DURATION_S)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128


class BirdClefDataset(Dataset):
    def __init__(self, df, audio_dir, class_list, train=True):
        """
        df: pandas DataFrame, subset of train.csv rows for this split
        audio_dir: Path to the folder containing train_audio/
        class_list: sorted list of all 234 primary_label strings (from taxonomy.csv),
                    used to build a fixed label -> integer index mapping
        train: if True, crop a random N_SAMPLES window from clips longer than
               N_SAMPLES (data augmentation). If False, crop deterministically
               (e.g. always the first N_SAMPLES / a center window) so eval is
               reproducible.
        """
        self.df = df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.label_to_idx = {label: i for i, label in enumerate(class_list)}
        self.train = train

    def __len__(self):
        return len(self.df)

    def _load_fixed_length_waveform(self, path):
        """
        Load the audio file at SR, then crop or zero-pad it to
        exactly N_SAMPLES samples. Return a 1D numpy array of length N_SAMPLES.
        """
        audio_file, sr = librosa.load(path, sr=SR)

        if len(audio_file) > N_SAMPLES:
            if self.train:
                start = np.random.randint(0, len(audio_file) - N_SAMPLES + 1)
            else:
                start = 0
            audio_file = audio_file[start:start + N_SAMPLES]
        else:
            audio_file = np.pad(audio_file, (0, N_SAMPLES - len(audio_file)), mode="constant")

        return audio_file

    def _waveform_to_mel_tensor(self, y):
        """
        Compute the mel spectrogram (use N_FFT, HOP_LENGTH, N_MELS),
        convert to dB scale, and return a torch.Tensor of shape (1, N_MELS, time_frames).
        """
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP_LENGTH, n_fft=N_FFT, n_mels=N_MELS)
        mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)

        tensor = torch.from_numpy(mel_spectrogram).float()
        tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-6)  # zero mean, unit variance
        return tensor.unsqueeze(0)  # add channel dim: (n_mels, time) -> (1, n_mels, time)

    def __getitem__(self, idx):
        """
        1. get the row at position idx from self.df
        2. build the full audio file path from audio_dir + row['filename']
        3. load + fix-length the waveform (use _load_fixed_length_waveform)
        4. convert to mel tensor (use _waveform_to_mel_tensor)
        5. look up the integer label from row['primary_label'] using self.label_to_idx
        6. return (mel_tensor, label_idx)
        """
        row = self.df.iloc[idx]
        audio_path = os.path.join(self.audio_dir, row['filename'])
        audio = self._load_fixed_length_waveform(audio_path)
        label_idx = self.label_to_idx[row['primary_label']]

        mel_tensor = self._waveform_to_mel_tensor(audio)
        return mel_tensor, label_idx
