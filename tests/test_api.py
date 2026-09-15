"""
Integration Tests for FastAPI Backend Endpoints.
"""

import io
import pytest
import soundfile as sf
import numpy as np
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "disclaimer" in data


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "heart" in data["supported_analyses"]
    assert "lung" in data["supported_analyses"]


def test_demo_samples_endpoint():
    response = client.get("/api/demo-samples")
    assert response.status_code == 200
    data = response.json()
    assert "heart" in data
    assert "lung" in data


def test_analyze_heart_endpoint():
    # Synthesize 3.5s of test audio
    fs = 4000
    t = np.linspace(0, 3.5, fs * 3 + int(fs * 0.5), endpoint=False)
    sig = 0.5 * np.sin(2 * np.pi * 60 * t).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, sig, fs, format="WAV")
    buf.seek(0)

    files = {"file": ("test_heart.wav", buf, "audio/wav")}
    response = client.post("/api/analyze/heart?architecture=custom_cnn", files=files)

    assert response.status_code == 200
    data = response.json()
    assert data["analysis_type"] == "heart"
    assert data["prediction"] in ["Murmur Absent", "Murmur Present"]
    assert 0.0 <= data["model_confidence_estimate"] <= 1.0
    assert "waveforms" in data["visualizations"]
    assert "spectrogram" in data["visualizations"]
    assert "disclaimer" in data
    assert len(data["segment_predictions"]) >= 1


def test_analyze_lung_endpoint():
    fs = 4000
    t = np.linspace(0, 4.5, fs * 4 + int(fs * 0.5), endpoint=False)
    sig = 0.5 * np.sin(2 * np.pi * 300 * t).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, sig, fs, format="WAV")
    buf.seek(0)

    files = {"file": ("test_lung.wav", buf, "audio/wav")}
    response = client.post("/api/analyze/lung?architecture=custom_cnn", files=files)

    assert response.status_code == 200
    data = response.json()
    assert data["analysis_type"] == "lung"
    assert data["prediction"] in ["Normal", "Crackles", "Wheezes", "Crackles + Wheezes"]
    assert 0.0 <= data["model_confidence_estimate"] <= 1.0
    assert "waveforms" in data["visualizations"]
    assert "spectrogram" in data["visualizations"]
    assert "disclaimer" in data
    assert len(data["segment_predictions"]) >= 1
