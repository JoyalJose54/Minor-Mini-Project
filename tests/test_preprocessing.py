"""
Unit Tests for Audio Ingestion, Digital Filters, Preprocessing, and Features.
"""

import numpy as np
import pytest
from ml.preprocessing.filters import (
    apply_bandpass_filter,
    remove_noise,
    normalize_audio,
    segment_audio
)
from ml.features.spectrogram import compute_log_mel_spectrogram, to_torch_tensor
from ml.features.acoustic_descriptors import extract_acoustic_features
from ml.preprocessing.audio_loader import load_audio, AudioValidationError


def test_bandpass_filter_heart_attenuation():
    """
    Heart bandpass is 25 Hz - 450 Hz.
    Verify that a 5 Hz artifact and a 1200 Hz noise are heavily attenuated,
    while a 100 Hz cardiac tone is preserved.
    """
    fs = 4000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    # Signal with 5 Hz (DC/wander), 100 Hz (cardiac), 1200 Hz (noise)
    sig = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 1200 * t)

    filtered = apply_bandpass_filter(sig, low_cutoff=25.0, high_cutoff=450.0, fs=fs, order=4)

    # In frequency domain, calculate energy
    fft_orig = np.abs(np.fft.rfft(sig))
    fft_filt = np.abs(np.fft.rfft(filtered))
    freqs = np.fft.rfftfreq(len(sig), 1 / fs)

    idx_5hz = np.argmin(np.abs(freqs - 5))
    idx_100hz = np.argmin(np.abs(freqs - 100))
    idx_1200hz = np.argmin(np.abs(freqs - 1200))

    # 100 Hz should be preserved (> 90% energy)
    assert fft_filt[idx_100hz] / fft_orig[idx_100hz] > 0.90
    # 5 Hz should be attenuated by > 90%
    assert fft_filt[idx_5hz] / fft_orig[idx_5hz] < 0.10
    # 1200 Hz should be attenuated by > 90%
    assert fft_filt[idx_1200hz] / fft_orig[idx_1200hz] < 0.10


def test_bandpass_filter_lung_attenuation():
    """
    Lung bandpass is 80 Hz - 1800 Hz.
    Verify that 40 Hz (S1/S2 heart sound bleed) is attenuated,
    while 300 Hz (wheeze) is preserved.
    """
    fs = 4000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    sig = np.sin(2 * np.pi * 40 * t) + np.sin(2 * np.pi * 300 * t)

    filtered = apply_bandpass_filter(sig, low_cutoff=80.0, high_cutoff=1800.0, fs=fs, order=4)

    fft_orig = np.abs(np.fft.rfft(sig))
    fft_filt = np.abs(np.fft.rfft(filtered))
    freqs = np.fft.rfftfreq(len(sig), 1 / fs)

    idx_40hz = np.argmin(np.abs(freqs - 40))
    idx_300hz = np.argmin(np.abs(freqs - 300))

    assert fft_filt[idx_300hz] / fft_orig[idx_300hz] > 0.90
    assert fft_filt[idx_40hz] / fft_orig[idx_40hz] < 0.15


def test_peak_normalization():
    """Verify that peak normalization scales the max amplitude to target value."""
    audio = np.array([-0.2, 0.4, -0.8, 0.1], dtype=np.float32)
    norm = normalize_audio(audio, method="peak", target_peak=0.95)
    assert np.isclose(np.max(np.abs(norm)), 0.95, atol=1e-5)


def test_segmentation_windowing():
    """Verify window duration and hop logic for segmentation."""
    fs = 4000
    # 6.0 seconds of audio
    audio = np.zeros(fs * 6, dtype=np.float32)
    segments = segment_audio(audio, sample_rate=fs, duration_sec=3.0, hop_sec=1.5)

    # At duration=3s, hop=1.5s, length=6s:
    # Seg 0: 0.0 - 3.0s (start=0, end=12000)
    # Seg 1: 1.5 - 4.5s (start=6000, end=18000)
    # Seg 2: 3.0 - 6.0s (start=12000, end=24000)
    assert len(segments) == 3
    for seg in segments:
        assert len(seg["audio"]) == 3 * fs
        assert seg["end_sec"] - seg["start_sec"] == 3.0


def test_log_mel_spectrogram_output():
    """Verify log-mel spectrogram dimensions, frequency axis, and tensor conversion."""
    fs = 4000
    audio = np.random.normal(0, 0.1, fs * 3).astype(np.float32)  # 3 seconds

    mel_db, time_ax, freq_ax = compute_log_mel_spectrogram(
        audio, sr=fs, n_fft=512, hop_length=128, n_mels=64, f_min=20.0, f_max=1000.0
    )

    assert mel_db.shape[0] == 64
    assert len(freq_ax) == 64
    assert freq_ax[0] >= 20.0
    assert freq_ax[-1] <= 1000.0
    assert len(time_ax) == mel_db.shape[1]

    # Check tensor shape
    tensor = to_torch_tensor(mel_db)
    assert tensor.shape == (1, 64, mel_db.shape[1])


def test_acoustic_feature_extraction():
    """Verify 52 handcrafted features extraction without NaNs or Infs."""
    fs = 4000
    audio = np.random.normal(0, 0.2, fs * 2).astype(np.float32)
    feats, names = extract_acoustic_features(audio, sr=fs)

    assert len(feats) == 52
    assert len(names) == 52
    assert not np.isnan(feats).any()
    assert not np.isinf(feats).any()
