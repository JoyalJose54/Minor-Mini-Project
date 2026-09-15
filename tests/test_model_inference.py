"""
Unit Tests for End-to-End Inference and Prediction Aggregation.
"""

import numpy as np
import pytest
from ml.inference.predict import predict_heart, predict_lung
from ml.data.download_datasets import generate_synthetic_heart_sound, generate_synthetic_lung_sound
import io
import soundfile as sf


def test_heart_inference():
    # Synthesize normal heart sound
    audio = generate_synthetic_heart_sound(duration_sec=8.0, sample_rate=4000, murmur=False)
    buf = io.BytesIO()
    sf.write(buf, audio, 4000, format="WAV")
    buf.seek(0)

    res = predict_heart(buf, architecture="custom_cnn")

    assert res["analysis_type"] == "heart"
    assert res["prediction"] in ["Murmur Absent", "Murmur Present"]
    assert 0.0 <= res["model_confidence_estimate"] <= 1.0
    assert "Murmur Absent" in res["probabilities"]
    assert "Murmur Present" in res["probabilities"]
    assert res["segments_analyzed"] >= 1
    assert "waveforms" in res["visualizations"]
    assert "spectrogram" in res["visualizations"]
    assert "disclaimer" in res


def test_lung_inference():
    # Synthesize lung sound with crackles
    audio, _ = generate_synthetic_lung_sound(duration_sec=10.0, sample_rate=4000, crackles=True, wheezes=False)
    buf = io.BytesIO()
    sf.write(buf, audio, 4000, format="WAV")
    buf.seek(0)

    res = predict_lung(buf, architecture="custom_cnn")

    assert res["analysis_type"] == "lung"
    assert res["prediction"] in ["Normal", "Crackles", "Wheezes", "Crackles + Wheezes"]
    assert 0.0 <= res["model_confidence_estimate"] <= 1.0
    assert len(res["probabilities"]) == 4
    assert res["segments_analyzed"] >= 1
    assert "waveforms" in res["visualizations"]
    assert "spectrogram" in res["visualizations"]
