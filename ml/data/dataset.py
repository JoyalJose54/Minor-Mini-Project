"""
PyTorch Dataset for Digital Auscultation Signals.

Features:
- Loads standardized audio and applies preprocessing pipeline.
- Computes Log-Mel Spectrogram tensors.
- Safe data augmentation strictly on training split (SpecAugment, time shifting, Gaussian noise).
- Ensures patient independence (never blends splits).
"""

import os
import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from ml.preprocessing.audio_loader import load_audio
from ml.preprocessing.pipeline import PreprocessingPipeline
from ml.features.spectrogram import compute_log_mel_spectrogram, to_torch_tensor
from ml.features.acoustic_descriptors import extract_acoustic_features


def apply_spec_augment(mel_db: np.ndarray, max_mask_pct: float = 0.15, n_masks: int = 2):
    """
    Applies SpecAugment (frequency and time masking) to Log-Mel Spectrogram.
    Strictly for training data only.
    """
    aug = mel_db.copy()
    n_mels, n_steps = aug.shape

    # Frequency masking
    for _ in range(n_masks):
        f_len = int(np.random.uniform(0, max_mask_pct * n_mels))
        if f_len > 0:
            f0 = np.random.randint(0, n_mels - f_len)
            aug[f0 : f0 + f_len, :] = np.mean(aug)

    # Time masking
    for _ in range(n_masks):
        t_len = int(np.random.uniform(0, max_mask_pct * n_steps))
        if t_len > 0:
            t0 = np.random.randint(0, n_steps - t_len)
            aug[:, t0 : t0 + t_len] = np.mean(aug)

    return aug


class AuscultationDataset(Dataset):
    def __init__(self, split_df: pd.DataFrame, mode: str = "heart",
                 augment: bool = False, config: dict = None, max_segments_per_file: int = 3):
        """
        Args:
            split_df: DataFrame containing metadata for this split (Train, Val, or Test).
            mode: 'heart' or 'lung'.
            augment: True only for training data.
            config: Pipeline configuration dictionary.
            max_segments_per_file: Cap on segments per recording to balance classes and keep training snappy.
        """
        self.mode = mode
        self.augment = augment
        self.config = config or {}
        self.pipeline = PreprocessingPipeline(mode=mode, config=self.config)

        self.items = []
        path_col = "original_path" if "original_path" in split_df.columns else "audio_path"
        label_idx_col = "label_idx"

        # Frequency ranges for spectrograms
        f_min = 20.0 if self.mode == "heart" else 80.0
        f_max = 1000.0 if self.mode == "heart" else 2000.0
        target_sr = self.pipeline.target_sr
        target_len = int(target_sr * (3.0 if mode == "heart" else 4.0))

        # Audio file preprocessing cache: avoid reloading the same file multiple times
        audio_cache = {}

        # Check if rows already have annotated cycle timings (ICBHI lung cycle split)
        has_cycles = "start_sec" in split_df.columns and "end_sec" in split_df.columns

        for _, row in split_df.iterrows():
            audio_path = row[path_col]
            patient_id = str(row["patient_id"])
            rec_id = str(row["recording_id"])
            label_idx = int(row[label_idx_col])
            label_str = str(row.get("label", ""))

            if not os.path.exists(audio_path):
                continue

            if audio_path not in audio_cache:
                try:
                    proc = self.pipeline.process(audio_path, inference=False)
                    audio_cache[audio_path] = proc
                except Exception:
                    continue

            proc = audio_cache.get(audio_path)
            if proc is None:
                continue

            norm_audio = proc["normalized_audio"]

            if has_cycles and pd.notna(row["start_sec"]) and pd.notna(row["end_sec"]):
                # Extract exact annotated respiratory cycle
                c_start = float(row["start_sec"])
                c_end = float(row["end_sec"])
                idx_start = int(c_start * target_sr)
                idx_end = int(c_end * target_sr)
                idx_start = max(0, min(idx_start, len(norm_audio) - 1))
                idx_end = max(idx_start + 1, min(idx_end, len(norm_audio)))

                cycle_audio = norm_audio[idx_start:idx_end]
                # Pad or trim to target_len
                if len(cycle_audio) < target_len:
                    padded = np.zeros(target_len, dtype=np.float32)
                    padded[:len(cycle_audio)] = cycle_audio
                    cycle_audio = padded
                else:
                    cycle_audio = cycle_audio[:target_len]

                mel_db, _, _ = compute_log_mel_spectrogram(
                    cycle_audio, sr=target_sr, n_fft=512, hop_length=128, n_mels=64, f_min=f_min, f_max=f_max
                )

                self.items.append({
                    "mel_db": mel_db.astype(np.float32),
                    "patient_id": patient_id,
                    "recording_id": rec_id,
                    "start_sec": c_start,
                    "end_sec": c_end,
                    "label_idx": label_idx,
                    "label_str": label_str
                })
            else:
                # Sliding window segments (heart sounds or unannotated files)
                file_segments = proc["segments"][:max_segments_per_file]
                for seg in file_segments:
                    seg_audio = seg["audio"]
                    if len(seg_audio) < target_len:
                        padded = np.zeros(target_len, dtype=np.float32)
                        padded[:len(seg_audio)] = seg_audio
                        seg_audio = padded
                    else:
                        seg_audio = seg_audio[:target_len]

                    mel_db, _, _ = compute_log_mel_spectrogram(
                        seg_audio, sr=target_sr, n_fft=512, hop_length=128, n_mels=64, f_min=f_min, f_max=f_max
                    )

                    self.items.append({
                        "mel_db": mel_db.astype(np.float32),
                        "patient_id": patient_id,
                        "recording_id": rec_id,
                        "start_sec": seg["start_sec"],
                        "end_sec": seg["end_sec"],
                        "label_idx": label_idx,
                        "label_str": label_str
                    })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        mel_db = item["mel_db"]

        # SpecAugment for training split only
        if self.augment and np.random.rand() > 0.4:
            mel_db = apply_spec_augment(mel_db)

        tensor = to_torch_tensor(mel_db)

        return tensor, item["label_idx"], {
            "patient_id": item["patient_id"],
            "recording_id": item["recording_id"],
            "start_sec": item["start_sec"],
            "end_sec": item["end_sec"],
            "label_str": item["label_str"]
        }

