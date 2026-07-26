from pathlib import Path

import librosa
import numpy as np
import os
from torch.utils.data import Dataset

from birdclef.augment import spec_augment
from birdclef.audio import SR, N_SAMPLES, waveform_to_mel_tensor
from birdclef.labels import multi_hot, parse_secondary_labels


class BirdClefDataset(Dataset):
    def __init__(self, df, audio_dir, class_list, train=True, spec_aug=False):
        """
        df: pandas DataFrame, subset of train.csv rows for this split
        audio_dir: Path to the folder containing train_audio/
        class_list: sorted list of all 234 primary_label strings (from taxonomy.csv),
                    used to build a fixed label -> integer index mapping
        train: if True, crop a random N_SAMPLES window from clips longer than
               N_SAMPLES (data augmentation). If False, crop deterministically
               (e.g. always the first N_SAMPLES / a center window) so eval is
               reproducible.
        spec_aug: if True, apply SpecAugment (time/freq masking) to the mel
                  spectrogram. Should only be True for the training split;
                  val/eval must see the unmasked spectrogram so scores are
                  comparable and reproducible.

        Targets are multi-hot vectors (primary_label + secondary_labels),
        not a single class index -- a clip can genuinely contain more than
        one audible species, and treating secondary species as "wrong"
        (as plain single-label classification does) throws away real
        signal and injects label noise.
        """
        self.df = df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.class_list = class_list
        self.label_to_idx = {label: i for i, label in enumerate(class_list)}
        self.train = train
        self.spec_aug = spec_aug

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

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = os.path.join(self.audio_dir, row['filename'])
        audio = self._load_fixed_length_waveform(audio_path)

        species = [row['primary_label']] + parse_secondary_labels(row.get('secondary_labels'))
        target = multi_hot(species, self.label_to_idx, len(self.class_list))

        mel_tensor = waveform_to_mel_tensor(audio)
        if self.spec_aug:
            mel_tensor = spec_augment(mel_tensor)
        return mel_tensor, target


class SoundscapeDataset(Dataset):
    def __init__(self, labels_df, audio_dir, class_list):
        """
        labels_df: rows from train_soundscapes_labels.csv, expected columns
                   filename, start_s, end_s (seconds, already parsed from
                   HH:MM:SS), species_list (list of species strings).
        audio_dir: Path to the folder containing train_soundscapes/

        Unlike BirdClefDataset, there is no random cropping here: the label
        applies to one EXACT time range in the file, so we must extract
        precisely that window every time, not an arbitrary N_SAMPLES slice.
        """
        self.df = labels_df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.class_list = class_list
        self.label_to_idx = {label: i for i, label in enumerate(class_list)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = os.path.join(self.audio_dir, row['filename'])

        full_waveform, _ = librosa.load(audio_path, sr=SR)
        start_sample = int(row['start_s'] * SR)
        end_sample = int(row['end_s'] * SR)
        window = full_waveform[start_sample:end_sample]
        if len(window) < N_SAMPLES:
            window = np.pad(window, (0, N_SAMPLES - len(window)), mode="constant")

        target = multi_hot(row['species_list'], self.label_to_idx, len(self.class_list))

        mel_tensor = waveform_to_mel_tensor(window)
        return mel_tensor, target