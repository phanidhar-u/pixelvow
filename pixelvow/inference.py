"""Production inference engine for PixelVow using ONNX Runtime INT8 (with PyTorch fallback)."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from pixelvow.forensics import load_document_image, prepare_model_inputs
from pixelvow.ocr_check import run_region_ocr_check


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _encode_png_base64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_tampered_boxes(
    prob_map_full: np.ndarray,
    threshold: float = 0.45,
    min_area_ratio: float = 0.0015,
) -> List[Dict[str, Any]]:
    """Extract connected tampered regions from the full-resolution probability map."""
    h, w = prob_map_full.shape
    total_area = float(h * w)
    binary = (prob_map_full >= threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Dict[str, Any]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area_ratio = (bw * bh) / total_area
        if area_ratio < min_area_ratio:
            continue
        region_probs = prob_map_full[y : y + bh, x : x + bw]
        boxes.append(
            {
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "area_ratio": float(area_ratio),
                "mean_score": float(np.mean(region_probs)),
                "max_score": float(np.max(region_probs)),
            }
        )
    boxes.sort(key=lambda b: b["max_score"], reverse=True)
    return boxes[:10]


def _render_heatmap_overlay(
    rgb: np.ndarray,
    prob_map_full: np.ndarray,
    boxes: List[Dict[str, Any]],
) -> np.ndarray:
    """Blend a JET tampering heatmap onto the original document and draw bounding boxes."""
    heat_u8 = np.clip(prob_map_full * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Weight heatmap by probability so clean regions remain crisp and readable
    alpha = np.clip(prob_map_full * 0.65, 0.0, 0.65)[..., None]
    blended = (rgb.astype(np.float32) * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha)
    overlay = np.clip(blended, 0, 255).astype(np.uint8)

    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box["bbox"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 45, 45), 2)
        cv2.putText(
            overlay,
            f"#{idx + 1} ({box['max_score']:.0%})",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 45, 45),
            2,
            cv2.LINE_AA,
        )
    return overlay


class PixelVowEngine:
    """High-speed CPU inference engine for document tampering detection & localization."""

    def __init__(
        self,
        onnx_path: str | Path = "artifacts/pixelvow_int8.onnx",
        fallback_onnx: str | Path = "artifacts/pixelvow_fp32.onnx",
        input_size: int = 384,
    ) -> None:
        self.input_size = input_size
        self.model_backend = "uninitialized"
        self.session: Optional[ort.InferenceSession] = None

        chosen = Path(onnx_path) if Path(onnx_path).exists() else Path(fallback_onnx)
        if not chosen.exists():
            raise FileNotFoundError(
                f"No ONNX model found at '{onnx_path}' or '{fallback_onnx}'. "
                "Run `python -m pixelvow.train` and `python -m pixelvow.export_onnx` first."
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(chosen), sess_options=opts, providers=["CPUExecutionProvider"])
        self.model_backend = f"onnxruntime:{chosen.name}"

    def analyze_bytes(
        self,
        file_bytes: bytes,
        filename: str = "document.jpg",
        pixel_threshold: float = 0.45,
        include_images: bool = True,
    ) -> Dict[str, Any]:
        """Analyze raw document bytes and return structured risk report + optional visual overlays."""
        t_start = time.perf_counter()
        rgb = load_document_image(file_bytes, filename=filename)
        orig_h, orig_w, _ = rgb.shape

        t_pre = time.perf_counter()
        rgb_tensor, for_tensor, ela_rgb, srm_rgb = prepare_model_inputs(rgb, input_size=self.input_size)
        pre_ms = (time.perf_counter() - t_pre) * 1000.0

        t_inf = time.perf_counter()
        assert self.session is not None
        mask_logits, cls_logit = self.session.run(None, {"rgb": rgb_tensor, "forensic": for_tensor})
        inf_ms = (time.perf_counter() - t_inf) * 1000.0

        prob_small = _sigmoid(mask_logits[0, 0])
        prob_full = cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        cls_prob = float(_sigmoid(cls_logit[0, 0]))
        top_pixel_prob = float(np.percentile(prob_full, 99.5))
        boxes = _extract_tampered_boxes(prob_full, threshold=pixel_threshold)

        # Combine global classification head with localized segmentation evidence
        tamper_confidence = round(0.55 * cls_prob + 0.45 * top_pixel_prob, 4)
        is_tampered = bool(len(boxes) > 0 or tamper_confidence >= 0.5)
        verdict = "Tampered" if is_tampered else "Authentic"
        confidence_score = tamper_confidence if is_tampered else round(1.0 - tamper_confidence, 4)

        flagged_regions = run_region_ocr_check(rgb, boxes) if boxes else []
        total_ms = (time.perf_counter() - t_start) * 1000.0

        report: Dict[str, Any] = {
            "filename": filename,
            "verdict": verdict,
            "is_tampered": is_tampered,
            "confidence_score": confidence_score,
            "tamper_probability": tamper_confidence,
            "tampered_area_pct": round(float(np.mean(prob_full >= pixel_threshold) * 100.0), 3),
            "num_flagged_regions": len(flagged_regions),
            "flagged_regions": flagged_regions,
            "latency_ms": {
                "preprocessing_ms": round(pre_ms, 2),
                "model_inference_ms": round(inf_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "model_backend": self.model_backend,
            "image_size": {"width": orig_w, "height": orig_h},
        }

        if include_images:
            overlay = _render_heatmap_overlay(rgb, prob_full, boxes)
            report["visualizations"] = {
                "original_b64": _encode_png_base64(rgb),
                "ela_b64": _encode_png_base64(ela_rgb),
                "srm_b64": _encode_png_base64(srm_rgb),
                "heatmap_overlay_b64": _encode_png_base64(overlay),
            }

        return report
