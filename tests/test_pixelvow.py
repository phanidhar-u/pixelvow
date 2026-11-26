"""End-to-end test suite for PixelVow forensics, model, ONNX INT8 inference, and FastAPI."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from api.main import HealthResponse, RiskReport, SampleInfo, app
from pixelvow.forensics import compute_ela, compute_srm_noise, load_document_image, prepare_model_inputs
from pixelvow.inference import PixelVowEngine
from pixelvow.model import DualStreamUNet, FocalDiceLoss
from pixelvow.synthetic_data import apply_tampering, _render_invoice_base


def test_forensic_ela_and_srm_shapes() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    ela = compute_ela(rgb)
    srm = compute_srm_noise(rgb)
    assert ela.shape == (256, 256, 3) and ela.dtype == np.uint8
    assert srm.shape == (256, 256, 3) and srm.dtype == np.uint8

    rgb_t, for_t, _, _ = prepare_model_inputs(rgb, input_size=384)
    assert rgb_t.shape == (1, 3, 384, 384)
    assert for_t.shape == (1, 3, 384, 384)


def test_synthetic_tampering_generates_valid_mask() -> None:
    import random

    rng = random.Random(123)
    base, boxes = _render_invoice_base(rng, doc_kind="invoice")
    tampered, mask, mode = apply_tampering(base, boxes, rng, tamper_mode="amount_splice")
    assert tampered.shape == base.shape
    assert mask.shape == base.shape[:2]
    assert mode == "amount_splice"
    assert mask.sum() > 0


def test_dual_stream_model_and_focal_dice_loss() -> None:
    model = DualStreamUNet(pretrained_rgb=False)
    rgb = torch.randn(2, 3, 384, 384)
    forensic = torch.randn(2, 3, 384, 384)
    targets = torch.zeros(2, 1, 384, 384)
    targets[0, 0, 50:100, 50:120] = 1.0

    mask_logits, cls_logit = model(rgb, forensic)
    assert mask_logits.shape == (2, 1, 384, 384)
    assert cls_logit.shape == (2, 1)

    loss = FocalDiceLoss()(mask_logits, cls_logit, targets)
    assert torch.isfinite(loss) and loss.item() > 0


def test_onnx_engine_and_fastapi_schemas() -> None:
    if not Path("artifacts/pixelvow_int8.onnx").exists():
        pytest.skip("ONNX INT8 model not exported yet.")

    engine = PixelVowEngine()
    buf = io.BytesIO()
    from PIL import Image

    Image.new("RGB", (320, 400), (245, 245, 245)).save(buf, format="JPEG")
    report = engine.analyze_bytes(buf.getvalue(), filename="test.jpg", include_images=True)
    validated = RiskReport(**report)
    assert validated.verdict in {"Authentic", "Tampered"}
    assert 0.0 <= validated.confidence_score <= 1.0
    assert validated.latency_ms.total_ms > 0
    assert validated.visualizations is not None

    # Verify FastAPI routes are registered and demo samples pass inference
    route_paths = {route.path for route in app.routes}
    assert {"/health", "/samples", "/analyze", "/samples/{sample_id}/analyze"}.issubset(route_paths)

    health = HealthResponse(status="ok", model_backend=engine.model_backend, input_size=engine.input_size)
    assert health.status == "ok"

    sample_path = Path("assets/samples/tampered_invoice.jpg")
    if sample_path.exists():
        sample_report = RiskReport(**engine.analyze_bytes(sample_path.read_bytes(), filename="tampered_invoice.jpg"))
        assert sample_report.latency_ms.model_inference_ms < 250.0
