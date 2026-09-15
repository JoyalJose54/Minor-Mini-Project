"""
FastAPI Backend Application Entrypoint for Digital Stethoscope Analysis.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routes.health import router as health_router
from backend.routes.analysis import router as analysis_router

app = FastAPI(
    title="Digital Stethoscope Audio Analysis API",
    description="Biomedical Digital Signal Processing & Pattern Recognition for Heart and Lung Auscultation.",
    version="1.0.0"
)

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routes
app.include_router(health_router, prefix="/api", tags=["Health & Diagnostics"])
app.include_router(analysis_router, prefix="/api", tags=["Auscultation Analysis"])


@app.get("/")
def root_endpoint():
    return {
        "project": "Software-Based Digital Stethoscope with Heart and Lung Sound Analysis",
        "status": "online",
        "docs_url": "/docs",
        "disclaimer": "Educational/research prototype only. Not for medical diagnosis."
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
