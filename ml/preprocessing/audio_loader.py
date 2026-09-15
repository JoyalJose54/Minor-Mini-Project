"""
Audio Ingestion, Validation, Mono Conversion, and Resampling.

Converts any input audio file (WAV, FLAC, OGG, MP3) to a standardized
internal representation:
- Single-channel (Mono)
- Floating-point 32-bit in [-1.0, 1.0]
- Standardized sampling rate (default 4,000 Hz)
"""

import io
import os
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
import math


class AudioValidationError(Exception):
    """Raised when an audio file cannot be decoded or fails validation."""
    pass


def load_audio(file_source, target_sr=4000, min_duration_sec=0.5):
    """
    Loads an audio file from path or byte buffer, converts to mono, resamples, and validates.

    Args:
        file_source: File path (str) or file-like binary buffer (io.BytesIO).
        target_sr: Target sample rate in Hz (default: 4000).
        min_duration_sec: Minimum valid duration in seconds.

    Returns:
        audio: 1D np.ndarray of shape (N,) float32.
        orig_sr: Original sample rate.
        info_dict: Dictionary containing original metadata.
    """
    try:
        if isinstance(file_source, (str, os.PathLike)):
            if not os.path.exists(file_source):
                raise AudioValidationError(f"Audio file does not exist: {file_source}")
            audio, orig_sr = sf.read(file_source, dtype="float32")
        elif isinstance(file_source, (bytes, bytearray)):
            audio, orig_sr = sf.read(io.BytesIO(file_source), dtype="float32")
        else:
            audio, orig_sr = sf.read(file_source, dtype="float32")
    except Exception as e:
        raise AudioValidationError(f"Failed to read audio file: {e}")

    # Check for empty audio
    if len(audio) == 0:
        raise AudioValidationError("Audio file contains zero samples.")

    # Convert multi-channel to mono
    if audio.ndim > 1:
        # Average across channels
        audio = np.mean(audio, axis=1)

    # Validate duration
    duration = len(audio) / orig_sr
    if duration < min_duration_sec:
        raise AudioValidationError(f"Audio duration ({duration:.2f}s) is shorter than minimum required ({min_duration_sec:.2f}s)")

    # Resample if needed using polyphase filtering to preserve clinical frequency content
    if orig_sr != target_sr:
        gcd = math.gcd(target_sr, orig_sr)
        up = target_sr // gcd
        down = orig_sr // gcd
        audio = resample_poly(audio, up, down).astype(np.float32)

    info_dict = {
        "original_sample_rate": orig_sr,
        "target_sample_rate": target_sr,
        "duration_sec": round(duration, 3),
        "total_samples": len(audio),
    }

    return audio.astype(np.float32), orig_sr, info_dict
