"""
Audio Auscultation Analysis API Endpoints.

Routes:
- POST /api/analyze/heart: Evaluates PCG heart recording for murmurs.
- POST /api/analyze/lung: Evaluates respiratory recording for crackles and wheezes.
- GET /api/demo-samples: Returns list of verified test-set audio files for instant demonstration.
- GET /api/demo-audio/{domain}/{filename}: Serves demo audio files.
"""

import os
import shutil
import tempfile
import glob
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse
from backend.schemas.analysis_schema import AnalysisResponse
from ml.inference.predict import predict_heart, predict_lung

router = APIRouter()

MAX_FILE_SIZE_BYTES = 30 * 1024 * 1024  # 30 MB
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def validate_and_save_upload(upload_file: UploadFile) -> str:
    """Validates uploaded audio file size and extension, saving to a temp file."""
    ext = os.path.splitext(upload_file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed formats: {', '.join(sorted(list(ALLOWED_EXTENSIONS)))}"
        )

    # Save to temp file
    temp_dir = tempfile.mkdtemp(prefix="auscultation_")
    temp_path = os.path.join(temp_dir, f"input{ext}")

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

    file_size = os.path.getsize(temp_path)
    if file_size > MAX_FILE_SIZE_BYTES:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({file_size / 1024 / 1024:.1f} MB). Maximum size is 30 MB."
        )

    return temp_path


@router.post("/analyze/heart", response_model=AnalysisResponse)
async def analyze_heart_endpoint(
    file: UploadFile = File(...),
    architecture: str = Query("resnet18", pattern="^(resnet18|custom_cnn)$")
):
    temp_path = validate_and_save_upload(file)
    try:
        result = predict_heart(temp_path, architecture=architecture)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Heart analysis failed: {str(e)}")
    finally:
        # Secure cleanup of temporary audio files
        parent_dir = os.path.dirname(temp_path)
        shutil.rmtree(parent_dir, ignore_errors=True)


@router.post("/analyze/lung", response_model=AnalysisResponse)
async def analyze_lung_endpoint(
    file: UploadFile = File(...),
    architecture: str = Query("resnet18", pattern="^(resnet18|custom_cnn)$")
):
    temp_path = validate_and_save_upload(file)
    try:
        result = predict_lung(temp_path, architecture=architecture)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lung analysis failed: {str(e)}")
    finally:
        parent_dir = os.path.dirname(temp_path)
        shutil.rmtree(parent_dir, ignore_errors=True)


@router.get("/demo-samples")
def list_demo_samples():
    """Lists pre-configured demo test samples from test splits for UI evaluation."""
    samples = {
        "heart": [],
        "lung": []
    }

    # Heart samples
    heart_test_csv = "data/splits/heart/test.csv"
    if os.path.exists(heart_test_csv):
        import pandas as pd
        df_h = pd.read_csv(heart_test_csv)
        # Select up to 4 diverse samples
        for _, row in df_h.drop_duplicates(subset=["label"]).head(4).iterrows():
            samples["heart"].append({
                "id": str(row["recording_id"]),
                "label": str(row["label"]),
                "site": str(row.get("auscultation_site", "General")),
                "duration": float(row.get("duration_sec", 15.0)),
                "filename": os.path.basename(row["original_path"])
            })

    # Lung samples
    lung_test_csv = "data/splits/lung/test.csv"
    if os.path.exists(lung_test_csv):
        import pandas as pd
        df_l = pd.read_csv(lung_test_csv)
        for _, row in df_l.drop_duplicates(subset=["label"]).head(4).iterrows():
            samples["lung"].append({
                "id": str(row.get("recording_id", row.get("cycle_id", "rec"))),
                "label": str(row["label"]),
                "equipment": str(row.get("equipment", "Standard")),
                "duration": float(row.get("duration_sec", 20.0)),
                "filename": os.path.basename(row["audio_path"])
            })

    return samples


@router.get("/demo-audio/{domain}/{filename}")
def serve_demo_audio(domain: str, filename: str):
    """Serves raw audio of test-set demo samples for web audio player."""
    if domain not in ["heart", "lung"]:
        raise HTTPException(status_code=400, detail="Invalid domain")

    # Look in data/raw/{domain}/{filename} or recursively in data/raw/{domain}/test/
    target_path = os.path.join("data", "raw", domain, filename)
    if not os.path.exists(target_path):
        test_dir = os.path.join("data", "raw", domain, "test")
        found = False
        if os.path.exists(test_dir):
            for root, _, files in os.walk(test_dir):
                if filename in files:
                    target_path = os.path.join(root, filename)
                    found = True
                    break
        if not found:
            raise HTTPException(status_code=404, detail="Demo audio file not found")

    return FileResponse(target_path, media_type="audio/wav", filename=filename)
