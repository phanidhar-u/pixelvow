"""Forensic input engineering: PDF rendering, Error Level Analysis (ELA), and SRM noise residuals."""

from __future__ import annotations

import io
from typing import Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Three classic Steganalysis Rich Model (SRM) high-pass residual kernels
_SRM_FILTER_1 = np.array(
    [
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, -1, 2, -1, 0],
        [0, 0, 0, 0, 0],
    ],
    dtype=np.float32,
) / 4.0

_SRM_FILTER_2 = np.array(
    [
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ],
    dtype=np.float32,
) / 12.0

_SRM_FILTER_3 = np.array(
    [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, -2, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ],
    dtype=np.float32,
) / 2.0


def load_document_image(file_bytes: bytes, filename: str = "") -> np.ndarray:
    """Load an uploaded image or PDF (first page) into an RGB uint8 numpy array."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    lower_name = filename.lower()
    is_pdf = lower_name.endswith(".pdf") or file_bytes[:4] == b"%PDF"

    if is_pdf:
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            if len(doc) == 0:
                raise ValueError("PDF contains no pages.")
            page = doc[0]
            pix = page.get_pixmap(dpi=150, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            return img.copy()
        except Exception as exc:
            raise ValueError(f"Failed to render PDF: {exc}") from exc

    try:
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        return np.array(pil_img, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc


def compute_ela(rgb: np.ndarray, quality: int = 90, scale: float = 15.0) -> np.ndarray:
    """Compute Error Level Analysis (ELA) map exposing JPEG re-compression inconsistencies."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, encode_param)
    if not ok:
        raise RuntimeError("Failed to JPEG-encode image for ELA.")
    recompressed_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    recompressed_rgb = cv2.cvtColor(recompressed_bgr, cv2.COLOR_BGR2RGB)
    diff = np.abs(rgb.astype(np.float32) - recompressed_rgb.astype(np.float32)) * scale
    return np.clip(diff, 0, 255).astype(np.uint8)


def compute_srm_noise(rgb: np.ndarray, clamp: float = 3.0) -> np.ndarray:
    """Compute 3-channel SRM noise residual map highlighting high-frequency tampering artifacts."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    channels = []
    for kernel in (_SRM_FILTER_1, _SRM_FILTER_2, _SRM_FILTER_3):
        res = cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=kernel)
        res = np.clip(res, -clamp, clamp)
        norm = ((res + clamp) / (2.0 * clamp)) * 255.0
        channels.append(norm.astype(np.uint8))
    return np.stack(channels, axis=-1)


def compute_forensic_stream(rgb: np.ndarray, ela_quality: int = 90) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (forensic_3ch, ela_rgb, srm_rgb) uint8 images.

    forensic_3ch combines:
      - Ch 0: ELA luminance (JPEG compression artifact energy)
      - Ch 1: SRM 2nd-order edge residual
      - Ch 2: SRM 5x5 KV-like noise residual
    """
    ela_rgb = compute_ela(rgb, quality=ela_quality, scale=15.0)
    srm_rgb = compute_srm_noise(rgb)
    ela_gray = cv2.cvtColor(ela_rgb, cv2.COLOR_RGB2GRAY)
    forensic_3ch = np.stack([ela_gray, srm_rgb[:, :, 0], srm_rgb[:, :, 1]], axis=-1)
    return forensic_3ch, ela_rgb, srm_rgb


def prepare_model_inputs(
    rgb: np.ndarray,
    input_size: int = 384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resize and normalize RGB and forensic streams into NCHW float32 tensors.

    Returns:
        rgb_tensor: (1, 3, input_size, input_size) float32
        forensic_tensor: (1, 3, input_size, input_size) float32
        ela_rgb: full-res ELA visualization
        srm_rgb: full-res SRM visualization
    """
    forensic_3ch, ela_rgb, srm_rgb = compute_forensic_stream(rgb)

    rgb_resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
    for_resized = cv2.resize(forensic_3ch, (input_size, input_size), interpolation=cv2.INTER_AREA)

    rgb_norm = (rgb_resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    for_norm = (for_resized.astype(np.float32) / 255.0 - 0.5) / 0.5

    rgb_tensor = np.transpose(rgb_norm, (2, 0, 1))[None, ...].astype(np.float32)
    forensic_tensor = np.transpose(for_norm, (2, 0, 1))[None, ...].astype(np.float32)
    return rgb_tensor, forensic_tensor, ela_rgb, srm_rgb
