"""
Log-Mel Spectrogram Extraction for Deep Learning Models.

Converts audio segments to 1-channel Log-Mel Spectrogram tensors.
Extracts physical time and frequency coordinates for frontend visualization.
"""

import numpy as np
import librosa
import torch


def compute_log_mel_spectrogram(
    audio: np.ndarray,
    sr: int = 4000,
    n_fft: int = 512,
    win_length: int = 512,
    hop_length: int = 128,
    n_mels: int = 64,
    f_min: float = 20.0,
    f_max: float = 1000.0,
    top_db: float = 80.0
):
    """
    Computes Log-Mel Spectrogram with explicit frequency and time axes.

    Args:
        audio: 1D audio array.
        sr: Sampling rate (Hz).
        n_fft: FFT window size.
        win_length: Window length.
        hop_length: STFT hop length.
        n_mels: Number of Mel frequency bands.
        f_min: Lower cutoff frequency (Hz).
        f_max: Upper cutoff frequency (Hz).
        top_db: Dynamic range threshold in dB.

    Returns:
        log_mel_db: 2D np.ndarray of shape (n_mels, time_steps) in dB.
        time_axis: 1D np.ndarray of timestamps in seconds.
        freq_axis: 1D np.ndarray of center Mel frequencies in Hz.
    """
    # Compute Mel spectrogram using librosa
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=f_min,
        fmax=f_max,
        power=2.0
    )

    # Convert to logarithmic dB scale
    log_mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=top_db)

    # Calculate time and frequency axes
    time_axis = librosa.frames_to_time(np.arange(log_mel_db.shape[1]), sr=sr, hop_length=hop_length)
    freq_axis = librosa.mel_frequencies(n_mels=n_mels, fmin=f_min, fmax=f_max)

    return log_mel_db.astype(np.float32), time_axis, freq_axis


def standardize_spectrogram(spec: np.ndarray, eps: float = 1e-6):
    """
    Per-spectrogram zero-mean unit-variance standardization.
    Zero-leakage: does not depend on other samples in the dataset.
    """
    mean = np.mean(spec)
    std = np.std(spec)
    if std < eps:
        return np.zeros_like(spec, dtype=np.float32)
    return ((spec - mean) / (std + eps)).astype(np.float32)


def to_torch_tensor(spec: np.ndarray):
    """
    Converts (n_mels, time_steps) to (1, n_mels, time_steps) PyTorch Tensor.
    """
    standardized = standardize_spectrogram(spec)
    tensor = torch.from_numpy(standardized).unsqueeze(0)  # Shape: (1, n_mels, T)
    return tensor
