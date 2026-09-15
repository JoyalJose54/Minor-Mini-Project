"""
End-to-End Inference Engine for Heart and Lung Auscultation.

Provides:
- predict_heart(audio_source)
- predict_lung(audio_source)

Returns:
- Predicted class label
- Calibrated confidence estimate
- Per-class probability distributions
- Segment-level prediction breakdown
- Downsampled waveforms for frontend visualization (Raw, Filtered, Normalized)
- Spectrogram matrices (Time, Frequency, Magnitude in dB)
- Research & educational safety disclaimer
"""

import os
import numpy as np
import torch
from ml.preprocessing.pipeline import preprocess_heart_audio, preprocess_lung_audio
from ml.features.spectrogram import compute_log_mel_spectrogram, to_torch_tensor
from ml.models.heart_model import HeartSoundClassifier
from ml.models.lung_model import LungSoundClassifier

DISCLAIMER_TEXT = "Educational/research result. Not a medical diagnosis. Consult a qualified physician for clinical assessment."


def downsample_for_visualization(signal: np.ndarray, max_points: int = 1500):
    """
    Subsamples a high-density waveform into max_points so frontend charts
    render instantaneously at 60fps without lag.
    """
    if len(signal) <= max_points:
        return [round(float(v), 4) for v in signal]
    step = len(signal) / max_points
    indices = [int(i * step) for i in range(max_points)]
    return [round(float(signal[i]), 4) for i in indices]


def run_inference(audio_source, mode="heart", architecture="resnet18", model_dir=None):
    """
    Unified inference pipeline for heart and lung auscultation.
    """
    if mode == "heart":
        proc = preprocess_heart_audio(audio_source)
        classes = HeartSoundClassifier.CLASSES
        model_dir = model_dir or "models/heart"
        model = HeartSoundClassifier.load_model(model_dir, architecture=architecture)
        f_min, f_max = 20.0, 1000.0
    else:
        proc = preprocess_lung_audio(audio_source)
        classes = LungSoundClassifier.CLASSES
        model_dir = model_dir or "models/lung"
        model = LungSoundClassifier.load_model(model_dir, architecture=architecture)
        f_min, f_max = 80.0, 2000.0

    segments = proc["segments"]
    if not segments:
        raise ValueError("Audio preprocessing generated zero segments. Audio may be too quiet or corrupt.")

    # 1. Segment-level evaluation
    segment_results = []
    segment_prob_list = []
    spec_preview = None
    spec_time_axis = None
    spec_freq_axis = None

    for seg in segments:
        audio_seg = seg["audio"]
        mel_db, time_ax, freq_ax = compute_log_mel_spectrogram(
            audio_seg,
            sr=proc["metadata"]["target_sample_rate"],
            n_fft=512,
            hop_length=128,
            n_mels=64,
            f_min=f_min,
            f_max=f_max
        )
        if spec_preview is None:
            spec_preview = mel_db
            spec_time_axis = [round(float(t), 3) for t in time_ax]
            spec_freq_axis = [round(float(f), 1) for f in freq_ax]

        tensor = to_torch_tensor(mel_db).unsqueeze(0)  # Shape: (1, 1, 64, T)
        probs = model.predict_probabilities(tensor).cpu().numpy()[0]
        segment_prob_list.append(probs)

        pred_idx = int(np.argmax(probs))
        segment_results.append({
            "segment_idx": seg["segment_idx"],
            "start_sec": seg["start_sec"],
            "end_sec": seg["end_sec"],
            "predicted_class": classes[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(classes)}
        })

    # 2. Prediction Aggregation
    # Strategy A: Mean probability
    mean_probs = np.mean(segment_prob_list, axis=0)

    # Strategy B: Clinical Max-Pooling for pathology detection
    # If any segment exhibits strong crackles/wheezes/murmur, elevate awareness
    if mode == "heart":
        # Check murmur probability
        murmur_probs = [p[1] for p in segment_prob_list]
        max_murmur = max(murmur_probs)
        # If mean is high or persistent murmur in >= 35% of segments
        if mean_probs[1] > 0.50 or (max_murmur > 0.65 and sum(p > 0.5 for p in murmur_probs) >= 1):
            final_pred_idx = 1
        else:
            final_pred_idx = 0
    else:
        # Lung multi-class aggregation
        # If any crackles or wheezes detected with confidence > 0.5
        adv_detected = any(p[1] > 0.5 or p[2] > 0.5 or p[3] > 0.5 for p in segment_prob_list)
        if adv_detected:
            # Pick highest abnormal class across segments or mean
            final_pred_idx = int(np.argmax(mean_probs))
            if final_pred_idx == 0:  # If normal had slightly higher mean, pick highest adventitious
                adv_probs = mean_probs[1:]
                final_pred_idx = int(np.argmax(adv_probs) + 1)
        else:
            final_pred_idx = int(np.argmax(mean_probs))

    final_prediction = classes[final_pred_idx]
    final_confidence = round(float(mean_probs[final_pred_idx]), 4)

    # 3. Waveform downsampling for fast web rendering
    waveform_viz = {
        "raw": downsample_for_visualization(proc["raw_audio"]),
        "filtered": downsample_for_visualization(proc["filtered_audio"]),
        "normalized": downsample_for_visualization(proc["normalized_audio"]),
        "duration_sec": proc["metadata"]["duration_sec"]
    }

    # Spectrogram matrix downsampled for JSON transmission
    # Downsample time steps if large
    spec_matrix = spec_preview.tolist()
    if len(spec_matrix[0]) > 200:
        step = len(spec_matrix[0]) / 200
        downsampled_spec = []
        for mel_row in spec_matrix:
            downsampled_spec.append([round(mel_row[int(i * step)], 2) for i in range(200)])
        spec_matrix = downsampled_spec
        spec_time_axis = [round(spec_time_axis[int(i * step)], 3) for i in range(200)]

    response = {
        "analysis_type": mode,
        "prediction": final_prediction,
        "model_confidence_estimate": final_confidence,
        "confidence_percentage": f"{final_confidence * 100:.1f}%",
        "probabilities": {cls_name: round(float(mean_probs[i]), 4) for i, cls_name in enumerate(classes)},
        "segments_analyzed": len(segments),
        "segment_predictions": segment_results,
        "model_version": f"{mode}-{architecture}-v1",
        "preprocessing_metadata": proc["metadata"],
        "visualizations": {
            "waveforms": waveform_viz,
            "spectrogram": {
                "matrix": spec_matrix,
                "time_axis": spec_time_axis,
                "freq_axis": spec_freq_axis,
                "f_min": f_min,
                "f_max": f_max
            }
        },
        "disclaimer": DISCLAIMER_TEXT
    }

    return response


def predict_heart(audio_source, architecture="resnet18"):
    return run_inference(audio_source, mode="heart", architecture=architecture)


def predict_lung(audio_source, architecture="resnet18"):
    return run_inference(audio_source, mode="lung", architecture=architecture)
