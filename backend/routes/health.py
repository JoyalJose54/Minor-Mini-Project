"""
Health Check and System Diagnostics Endpoint.
"""

from fastapi import APIRouter
import torch
from backend.schemas.analysis_schema import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def get_health_status():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {
        "status": "healthy",
        "version": "1.0.0",
        "backend": "FastAPI with PyTorch Digital Signal Processing Engine",
        "compute_device": device,
        "supported_analyses": ["heart", "lung"]
    }
