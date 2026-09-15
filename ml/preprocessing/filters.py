"""
Digital Signal Processing (DSP) Filters, Noise Reduction, and Normalization.

Features:
- Butterworth Band-Pass Filters in Second-Order Sections (SOS) with zero-phase sosfiltfilt.
- Separate configurable frequency passbands for Heart (25-450 Hz) and Lung (80-1800 Hz).
- Conservative stationary noise suppression via soft spectral gating.
- Local Peak and RMS Amplitude Normalization (strictly zero-leakage).
- Fixed-duration overlapping window segmentation.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, stft, istft


def design_bandpass_filter(low_cutoff: float, high_cutoff: float, fs: int, order: int = 4):
    """
    Designs a digital Butterworth bandpass filter in Second-Order Sections (SOS) representation.
    Using SOS prevents numerical instability encountered in high-order direct-form (b, a) filters.
    """
    nyquist = 0.5 * fs
    low = max(low_cutoff / nyquist, 0.001)
    high = min(high_cutoff / nyquist, 0.999)

    if low >= high:
        raise ValueError(f"Low cutoff ({low_cutoff} Hz) must be less than high cutoff ({high_cutoff} Hz)")

    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sos


def apply_bandpass_filter(audio: np.ndarray, low_cutoff: float, high_cutoff: float, fs: int, order: int = 4):
    """
    Applies zero-phase bidirectional band-pass filtering to audio using SOS.
    Zero-phase filtering eliminates group delay and temporal shifts of acoustic transients.
    """
    sos = design_bandpass_filter(low_cutoff, high_cutoff, fs, order=order)
    # Ensure minimum length for sosfiltfilt
    padlen = 2 * (order * 2)
    if len(audio) <= padlen:
        # Pad temporarily if audio is very short
        padded = np.pad(audio, (padlen, padlen), mode="reflect")
        filtered = sosfiltfilt(sos, padded)
        return filtered[padlen : len(audio) + padlen].astype(np.float32)

    filtered = sosfiltfilt(sos, audio)
    return filtered.astype(np.float32)


def remove_noise(audio: np.ndarray, sample_rate: int, attenuation_db: float = 6.0):
    """
    Conservative stationary noise reduction via soft spectral gating.

    Computes STFT, estimates the stationary ambient noise floor from the lowest 15%
    energy frames, and applies soft attenuation capped at -attenuation_db (default -6 dB).
    This gently cleans background acoustic hiss without clipping fine crackles or murmurs.
    """
    nperseg = min(512, len(audio))
    noverlap = nperseg // 2

    f, t, Zxx = stft(audio, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    magnitude = np.abs(Zxx)
    phase = np.angle(Zxx)

    # Frame energy across frequency bins
    frame_energy = np.sum(magnitude ** 2, axis=0)
    # Identify lowest 15% energy frames to estimate background noise profile
    cutoff_idx = max(1, int(0.15 * len(frame_energy)))
    sorted_indices = np.argsort(frame_energy)
    noise_frames = sorted_indices[:cutoff_idx]

    noise_profile = np.mean(magnitude[:, noise_frames], axis=1, keepdims=True)

    # Soft Wiener-style attenuation mask
    snr = magnitude / (noise_profile + 1e-8)
    min_gain = 10.0 ** (-attenuation_db / 20.0)  # e.g., ~0.5 for -6dB
    gain_mask = np.clip(1.0 - (1.0 / (snr + 1.0)), min_gain, 1.0)

    Zxx_cleaned = (magnitude * gain_mask) * np.exp(1j * phase)
    _, cleaned_audio = istft(Zxx_cleaned, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)

    # Match output length to input
    if len(cleaned_audio) > len(audio):
        cleaned_audio = cleaned_audio[:len(audio)]
    elif len(cleaned_audio) < len(audio):
        cleaned_audio = np.pad(cleaned_audio, (0, len(audio) - len(cleaned_audio)))

    noise_metadata = {
        "attenuation_db": attenuation_db,
        "estimated_snr_db": float(10 * np.log10(np.mean(frame_energy) / (np.mean(frame_energy[noise_frames]) + 1e-8)))
    }

    return cleaned_audio.astype(np.float32), noise_metadata


def normalize_audio(audio: np.ndarray, method: str = "peak", target_peak: float = 0.95):
    """
    Per-sample amplitude normalization (guaranteed zero leakage).
    Supports 'peak' and 'rms'.
    """
    eps = 1e-8
    if method == "peak":
        peak = np.max(np.abs(audio))
        if peak > eps:
            return (target_peak * (audio / peak)).astype(np.float32)
        return audio.astype(np.float32)
    elif method == "rms":
        rms = np.sqrt(np.mean(audio ** 2))
        if rms > eps:
            return (audio / (rms + eps) * 0.1).astype(np.float32)
        return audio.astype(np.float32)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def segment_audio(audio: np.ndarray, sample_rate: int, duration_sec: float = 3.0,
                  hop_sec: float = 1.5, min_segment_sec: float = 1.0):
    """
    Slices audio into fixed-duration overlapping windows.
    Returns list of dicts: [{'audio': np.ndarray, 'start_sec': float, 'end_sec': float, 'segment_idx': int}]
    """
    window_samples = int(duration_sec * sample_rate)
    hop_samples = int(hop_sec * sample_rate)
    total_samples = len(audio)

    # If audio is shorter than window, pad to window_samples
    if total_samples < window_samples:
        if total_samples < int(min_segment_sec * sample_rate):
            return []
        padded = np.pad(audio, (0, window_samples - total_samples), mode="constant")
        return [{
            "audio": padded.astype(np.float32),
            "start_sec": 0.0,
            "end_sec": round(len(audio) / sample_rate, 3),
            "segment_idx": 0
        }]

    segments = []
    seg_idx = 0
    start = 0

    while start < total_samples:
        end = start + window_samples
        if end <= total_samples:
            seg = audio[start:end]
            segments.append({
                "audio": seg.astype(np.float32),
                "start_sec": round(start / sample_rate, 3),
                "end_sec": round(end / sample_rate, 3),
                "segment_idx": seg_idx
            })
            seg_idx += 1
            if end == total_samples:
                break
            start += hop_samples
        else:
            # Handle final tail segment if long enough
            tail_len = total_samples - start
            if tail_len >= int(min_segment_sec * sample_rate):
                tail = audio[start:total_samples]
                padded_tail = np.pad(tail, (0, window_samples - tail_len), mode="constant")
                segments.append({
                    "audio": padded_tail.astype(np.float32),
                    "start_sec": round(start / sample_rate, 3),
                    "end_sec": round(total_samples / sample_rate, 3),
                    "segment_idx": seg_idx
                })
            break

    return segments
