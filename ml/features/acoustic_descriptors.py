"""
Handcrafted Acoustic Feature Extractor for Baseline Classical ML (Random Forest / SVM).

Extracts 52 comprehensive acoustic features:
- 20 MFCCs (mean & std across time) -> 40
- Spectral Centroid (mean & std) -> 2
- Spectral Bandwidth (mean & std) -> 2
- Spectral Rolloff (85% energy, mean & std) -> 2
- Zero-Crossing Rate (ZCR, mean & std) -> 2
- Root-Mean-Square (RMS) Energy (mean & std) -> 2
- Spectral Flatness (mean & std) -> 2
Total: 52 features
"""

import numpy as np
import librosa


def extract_acoustic_features(audio: np.ndarray, sr: int = 4000):
    """
    Extracts fixed-length feature vector from an audio segment.

    Returns:
        features: 1D np.ndarray of shape (52,)
        feature_names: List of string names for interpretability.
    """
    feature_vals = []
    feature_names = []

    # 1. MFCCs (20 coefficients)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20, n_fft=512, hop_length=128)
    for i in range(20):
        feature_vals.append(float(np.mean(mfcc[i])))
        feature_names.append(f"mfcc_{i+1}_mean")
        feature_vals.append(float(np.std(mfcc[i])))
        feature_names.append(f"mfcc_{i+1}_std")

    # 2. Spectral Centroid
    cent = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=512, hop_length=128)
    feature_vals.append(float(np.mean(cent)))
    feature_names.append("spectral_centroid_mean")
    feature_vals.append(float(np.std(cent)))
    feature_names.append("spectral_centroid_std")

    # 3. Spectral Bandwidth
    bw = librosa.feature.spectral_bandwidth(y=audio, sr=sr, n_fft=512, hop_length=128)
    feature_vals.append(float(np.mean(bw)))
    feature_names.append("spectral_bandwidth_mean")
    feature_vals.append(float(np.std(bw)))
    feature_names.append("spectral_bandwidth_std")

    # 4. Spectral Rolloff (85%)
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85, n_fft=512, hop_length=128)
    feature_vals.append(float(np.mean(rolloff)))
    feature_names.append("spectral_rolloff_mean")
    feature_vals.append(float(np.std(rolloff)))
    feature_names.append("spectral_rolloff_std")

    # 5. Zero-Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=512, hop_length=128)
    feature_vals.append(float(np.mean(zcr)))
    feature_names.append("zcr_mean")
    feature_vals.append(float(np.std(zcr)))
    feature_names.append("zcr_std")

    # 6. RMS Energy
    rms = librosa.feature.rms(y=audio, frame_length=512, hop_length=128)
    feature_vals.append(float(np.mean(rms)))
    feature_names.append("rms_mean")
    feature_vals.append(float(np.std(rms)))
    feature_names.append("rms_std")

    # 7. Spectral Flatness
    flat = librosa.feature.spectral_flatness(y=audio, n_fft=512, hop_length=128)
    feature_vals.append(float(np.mean(flat)))
    feature_names.append("spectral_flatness_mean")
    feature_vals.append(float(np.std(flat)))
    feature_names.append("spectral_flatness_std")

    features = np.array(feature_vals, dtype=np.float32)
    # Replace any NaNs or Infs with zero
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features, feature_names
