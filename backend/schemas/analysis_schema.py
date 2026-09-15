"""
Pydantic Schemas for API Request and Response Data Transfer.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class SegmentPrediction(BaseModel):
    segment_idx: int
    start_sec: float
    end_sec: float
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]


class WaveformVisualization(BaseModel):
    raw: List[float]
    filtered: List[float]
    normalized: List[float]
    duration_sec: float


class SpectrogramVisualization(BaseModel):
    matrix: List[List[float]]
    time_axis: List[float]
    freq_axis: List[float]
    f_min: float
    f_max: float


class VisualizationBundle(BaseModel):
    waveforms: WaveformVisualization
    spectrogram: SpectrogramVisualization


class AnalysisResponse(BaseModel):
    analysis_type: str = Field(..., description="'heart' or 'lung'")
    prediction: str = Field(..., description="Aggregated predicted class label")
    model_confidence_estimate: float = Field(..., description="Calibrated confidence (0.0 - 1.0)")
    confidence_percentage: str = Field(..., description="Formatted confidence string, e.g. '87.4%'")
    probabilities: Dict[str, float] = Field(..., description="Class probability distribution")
    segments_analyzed: int
    segment_predictions: List[SegmentPrediction]
    model_version: str
    preprocessing_metadata: Dict[str, Any]
    visualizations: VisualizationBundle
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    version: str
    backend: str
    compute_device: str
    supported_analyses: List[str]
