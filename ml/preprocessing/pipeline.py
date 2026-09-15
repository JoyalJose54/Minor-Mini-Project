"""
Unified Digital Auscultation Preprocessing Pipeline.

Orchestrates:
Raw Audio -> Validation -> Mono -> Resample -> Noise Reduction -> SOS Bandpass -> Normalization -> Segmentation
"""

import os
import yaml
import numpy as np
from ml.preprocessing.audio_loader import load_audio
from ml.preprocessing.filters import (
    apply_bandpass_filter,
    remove_noise,
    normalize_audio,
    segment_audio
)


def load_audio_config(config_path="config/audio_config.yaml"):
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


class PreprocessingPipeline:
    def __init__(self, mode="heart", config=None):
        if mode not in ["heart", "lung"]:
            raise ValueError("Mode must be either 'heart' or 'lung'")
        self.mode = mode
        self.config = config or load_audio_config()

        # Extract parameters from config
        self.target_sr = self.config.get("audio", {}).get("target_sample_rate", 4000)
        self.norm_method = self.config.get("audio", {}).get("normalization_method", "peak")
        self.peak_target = self.config.get("audio", {}).get("peak_target", 0.95)

        dsp_cfg = self.config.get("dsp", {}).get(mode, {})
        self.low_cutoff = dsp_cfg.get("low_cutoff_hz", 25.0 if mode == "heart" else 80.0)
        self.high_cutoff = dsp_cfg.get("high_cutoff_hz", 450.0 if mode == "heart" else 1800.0)
        self.filter_order = dsp_cfg.get("filter_order", 4)

        nr_cfg = dsp_cfg.get("noise_reduction", {})
        self.nr_enabled = nr_cfg.get("enabled", True)
        self.nr_attenuation = nr_cfg.get("attenuation_db", 6.0)

        seg_cfg = dsp_cfg.get("segmentation", {})
        self.seg_duration = seg_cfg.get("duration_sec", 3.0 if mode == "heart" else 4.0)
        self.seg_hop = seg_cfg.get("hop_sec", 1.5 if mode == "heart" else 2.0)

    def process(self, file_source, inference=True):
        """
        Executes full preprocessing chain and retains intermediate states for visualization.

        Returns:
            dict containing:
            - raw_audio: (N,) float32
            - denoised_audio: (N,) float32
            - filtered_audio: (N,) float32
            - normalized_audio: (N,) float32
            - segments: list of segmented arrays with time intervals
            - metadata: signal processing execution details
        """
        # 1. Load, convert to mono, and resample
        raw_audio, orig_sr, loader_meta = load_audio(file_source, target_sr=self.target_sr)

        # 2. Conservative stationary noise reduction
        noise_meta = {}
        if self.nr_enabled:
            denoised_audio, noise_meta = remove_noise(raw_audio, self.target_sr, self.nr_attenuation)
        else:
            denoised_audio = raw_audio.copy()

        # 3. Butterworth SOS zero-phase band-pass filter
        filtered_audio = apply_bandpass_filter(
            denoised_audio,
            low_cutoff=self.low_cutoff,
            high_cutoff=self.high_cutoff,
            fs=self.target_sr,
            order=self.filter_order
        )

        # 4. Amplitude normalization (per-signal, zero-leakage)
        normalized_audio = normalize_audio(
            filtered_audio, method=self.norm_method, target_peak=self.peak_target
        )

        # 5. Overlapping window segmentation
        hop = self.seg_hop if not inference else self.seg_hop
        segments = segment_audio(
            normalized_audio,
            sample_rate=self.target_sr,
            duration_sec=self.seg_duration,
            hop_sec=hop
        )

        result = {
            "mode": self.mode,
            "raw_audio": raw_audio,
            "denoised_audio": denoised_audio,
            "filtered_audio": filtered_audio,
            "normalized_audio": normalized_audio,
            "segments": segments,
            "metadata": {
                "original_sample_rate": orig_sr,
                "target_sample_rate": self.target_sr,
                "duration_sec": loader_meta["duration_sec"],
                "total_samples": loader_meta["total_samples"],
                "bandpass_hz": [self.low_cutoff, self.high_cutoff],
                "filter_order": self.filter_order,
                "filter_type": "Butterworth SOS (Zero-phase)",
                "noise_reduction": noise_meta,
                "normalization": self.norm_method,
                "segment_duration_sec": self.seg_duration,
                "segment_hop_sec": hop,
                "num_segments": len(segments)
            }
        }
        return result


def preprocess_heart_audio(file_source, config=None, inference=True):
    pipeline = PreprocessingPipeline(mode="heart", config=config)
    return pipeline.process(file_source, inference=inference)


def preprocess_lung_audio(file_source, config=None, inference=True):
    pipeline = PreprocessingPipeline(mode="lung", config=config)
    return pipeline.process(file_source, inference=inference)
