"""FastAPI production API for PixelVow Document Forgery & Tampering Localization."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from pixelvow.inference import PixelVowEngine

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".pdf"}
SAMPLES_DIR = Path(os.getenv("PIXELVOW_SAMPLES_DIR", "assets/samples"))


class ConsistencyMetrics(BaseModel):
    sharpness_ratio: float
    intensity_std: float


class TamperedRegion(BaseModel):
    region_id: int
    bbox: List[int] = Field(..., description="[x1, y1, x2, y2] in original image pixels")
    confidence: float
    area_ratio: float
    ocr_engine: str
    extracted_text: str
    consistency_metrics: ConsistencyMetrics
    risk_flags: List[str]


class LatencyBreakdown(BaseModel):
    preprocessing_ms: float
    model_inference_ms: float
    total_ms: float


class ImageSize(BaseModel):
    width: int
    height: int


class Visualizations(BaseModel):
    original_b64: str
    ela_b64: str
    srm_b64: str
    heatmap_overlay_b64: str


class RiskReport(BaseModel):
    filename: str
    verdict: str
    is_tampered: bool
    confidence_score: float
    tamper_probability: float
    tampered_area_pct: float
    num_flagged_regions: int
    flagged_regions: List[TamperedRegion]
    latency_ms: LatencyBreakdown
    model_backend: str
    image_size: ImageSize
    visualizations: Optional[Visualizations] = None


class HealthResponse(BaseModel):
    status: str
    model_backend: str
    input_size: int


class SampleInfo(BaseModel):
    id: str
    filename: str
    label: str
    ground_truth: str
    tamper_type: str


@lru_cache(maxsize=1)
def get_engine() -> PixelVowEngine:
    return PixelVowEngine(
        onnx_path=os.getenv("PIXELVOW_ONNX_PATH", "artifacts/pixelvow_int8.onnx"),
        fallback_onnx=os.getenv("PIXELVOW_FALLBACK_ONNX", "artifacts/pixelvow_fp32.onnx"),
    )


app = FastAPI(
    title="PixelVow API",
    description="Real-Time Document Forgery & Tampering Localization Engine (Dual-Stream ELA+SRM + ONNX INT8)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    engine = get_engine()
    return HealthResponse(status="ok", model_backend=engine.model_backend, input_size=engine.input_size)


@app.get("/samples", response_model=List[SampleInfo])
async def list_samples() -> List[SampleInfo]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        return []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [SampleInfo(**item) for item in data]


@app.post("/samples/{sample_id}/analyze", response_model=RiskReport)
async def analyze_sample(
    sample_id: str,
    threshold: float = Query(0.45, ge=0.1, le=0.95),
    include_images: bool = Query(True),
) -> RiskReport:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Demo samples not initialized.")
    manifest: List[Dict[str, str]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    match = next((m for m in manifest if m["id"] == sample_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    img_path = SAMPLES_DIR / match["filename"]
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample file '{match['filename']}' missing.")

    engine = get_engine()
    report = engine.analyze_bytes(
        img_path.read_bytes(),
        filename=match["filename"],
        pixel_threshold=threshold,
        include_images=include_images,
    )
    return RiskReport(**report)


@app.post("/analyze", response_model=RiskReport)
async def analyze_document(
    file: UploadFile = File(...),
    threshold: float = Query(0.45, ge=0.1, le=0.95, description="Pixel probability threshold"),
    include_images: bool = Query(True, description="Include base64 ELA/SRM/heatmap visualizations"),
) -> RiskReport:
    filename = file.filename or "upload.jpg"
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.")

    try:
        engine = get_engine()
        report = engine.analyze_bytes(
            content,
            filename=filename,
            pixel_threshold=threshold,
            include_images=include_images,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return RiskReport(**report)
