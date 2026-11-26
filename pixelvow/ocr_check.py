"""Lightweight OCR & visual consistency check on flagged tampered regions."""

from __future__ import annotations

import re
import shutil
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract

    _HAS_TESSERACT = shutil.which("tesseract") is not None
except ImportError:
    pytesseract = None  # type: ignore[assignment]
    _HAS_TESSERACT = False


def _analyze_stroke_consistency(crop_rgb: np.ndarray, context_rgb: np.ndarray) -> Dict[str, float]:
    """Compare edge sharpness and local noise variance between flagged crop and surrounding document."""
    crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ctx_gray = cv2.cvtColor(context_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    crop_lap = float(cv2.Laplacian(crop_gray, cv2.CV_32F).var())
    ctx_lap = float(cv2.Laplacian(ctx_gray, cv2.CV_32F).var()) + 1e-5
    sharpness_ratio = round(crop_lap / ctx_lap, 3)

    crop_std = float(np.std(crop_gray))
    return {
        "sharpness_ratio": sharpness_ratio,
        "intensity_std": round(crop_std, 2),
    }


def run_region_ocr_check(
    rgb: np.ndarray,
    boxes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Run lightweight OCR + consistency checks on each flagged bounding box."""
    h, w, _ = rgb.shape
    results: List[Dict[str, Any]] = []

    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box["bbox"]
        pad = 8
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = rgb[cy1:cy2, cx1:cx2]

        extracted_text = ""
        ocr_engine = "contour-fallback"

        if _HAS_TESSERACT and pytesseract is not None and crop.size > 0:
            try:
                pil_crop = Image.fromarray(crop)
                extracted_text = pytesseract.image_to_string(pil_crop, config="--psm 6").strip()
                ocr_engine = "tesseract"
            except Exception:
                extracted_text = ""

        # Heuristic field classification & consistency flags
        has_digits = bool(re.search(r"\d", extracted_text))
        has_currency = bool(re.search(r"(rs\.?|inr|₹|\$|total|amount)", extracted_text, re.IGNORECASE))
        consistency = _analyze_stroke_consistency(crop, rgb) if crop.size > 0 else {"sharpness_ratio": 1.0, "intensity_std": 0.0}

        flags: List[str] = []
        if has_currency or has_digits:
            flags.append("numeric_or_amount_region")
        if consistency["sharpness_ratio"] > 1.45 or consistency["sharpness_ratio"] < 0.55:
            flags.append("edge_sharpness_mismatch")
        if box.get("mean_score", 0.0) > 0.65:
            flags.append("high_forensic_anomaly")

        if not extracted_text:
            # Estimate text-like density via adaptive threshold contours
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.size > 0 else np.zeros((10, 10), dtype=np.uint8)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.mean(edges > 0))
            region_hint = "text_or_signature_patch" if edge_density > 0.04 else "uniform_patch"
        else:
            region_hint = "amount_field" if has_currency else ("numeric_field" if has_digits else "text_field")

        results.append(
            {
                "region_id": idx + 1,
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": round(float(box.get("max_score", 0.0)), 4),
                "area_ratio": round(float(box.get("area_ratio", 0.0)), 4),
                "ocr_engine": ocr_engine,
                "extracted_text": extracted_text if extracted_text else f"[{region_hint}]",
                "consistency_metrics": consistency,
                "risk_flags": flags if flags else ["compression_artifact_anomaly"],
            }
        )

    return results
