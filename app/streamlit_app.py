"""Streamlit interactive demo for PixelVow: Real-Time Document Forgery & Tampering Localization."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from PIL import Image

from pixelvow.inference import PixelVowEngine
from pixelvow.synthetic_data import create_demo_samples

SAMPLES_DIR = Path("assets/samples")

st.set_page_config(
    page_title="PixelVow | Document Forgery Localization",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def load_engine() -> PixelVowEngine:
    return PixelVowEngine()


def ensure_samples() -> List[Dict[str, str]]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        return create_demo_samples(SAMPLES_DIR)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def b64_to_pil(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def main() -> None:
    st.title("🔍 PixelVow — Real-Time Document Forgery & Tampering Localization")
    st.caption(
        "Dual-Stream Deep Learning Forensics (RGB MobileNetV3 + Error Level Analysis & SRM Noise Residuals) "
        "quantized to INT8 ONNX for sub-200ms CPU inference."
    )

    samples = ensure_samples()
    engine = load_engine()

    with st.sidebar:
        st.header("⚙️ Controls")
        threshold = st.slider("Pixel Sensitivity Threshold", min_value=0.15, max_value=0.85, value=0.45, step=0.05)
        st.info(f"**Active Backend:** `{engine.model_backend}`\n\n**Input Resolution:** `{engine.input_size}x{engine.input_size}`")
        st.markdown("---")
        st.markdown(
            "**How it works:**\n"
            "1. Computes **ELA** (JPEG compression deltas) + **SRM** (high-pass noise residuals).\n"
            "2. Runs **Dual-Stream U-Net** (INT8 ONNX) to localize tampered pixels.\n"
            "3. Extracts bounding boxes & runs **OCR/sharpness consistency checks**."
        )

    st.subheader("⚡ One-Click Sample Documents (No Upload Needed)")
    cols = st.columns(len(samples))
    selected_bytes: bytes | None = None
    selected_name: str = ""

    for col, sample in zip(cols, samples):
        with col:
            btn_label = f"{'🚨' if sample['ground_truth'] == 'Tampered' else '✅'} {sample['label']}"
            if st.button(btn_label, key=f"btn_{sample['id']}", use_container_width=True):
                st.session_state["active_sample"] = sample

    st.markdown("---")
    uploaded = st.file_uploader(
        "Or upload an Invoice, Receipt, Salary Slip, ID Card, or PDF",
        type=["jpg", "jpeg", "png", "webp", "pdf"],
    )

    if uploaded is not None:
        selected_bytes = uploaded.getvalue()
        selected_name = uploaded.name
    elif "active_sample" in st.session_state:
        sample = st.session_state["active_sample"]
        sample_path = SAMPLES_DIR / sample["filename"]
        if sample_path.exists():
            selected_bytes = sample_path.read_bytes()
            selected_name = sample["filename"]

    if selected_bytes is None:
        st.info("👆 Click any sample document above or upload your own image/PDF to run forensic analysis.")
        return

    report = engine.analyze_bytes(selected_bytes, filename=selected_name, pixel_threshold=threshold, include_images=True)

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    verdict_color = "🔴" if report["is_tampered"] else "🟢"
    k1.metric("Verdict", f"{verdict_color} {report['verdict']}")
    k2.metric("Confidence", f"{report['confidence_score'] * 100:.1f}%")
    k3.metric("Flagged Regions", str(report["num_flagged_regions"]))
    k4.metric("Total Latency", f"{report['latency_ms']['total_ms']:.1f} ms", delta=f"Model: {report['latency_ms']['model_inference_ms']:.1f} ms")

    # 4-panel forensic visualization
    viz = report["visualizations"]
    v1, v2, v3, v4 = st.columns(4)
    with v1:
        st.image(b64_to_pil(viz["original_b64"]), caption="Original Document", use_container_width=True)
    with v2:
        st.image(b64_to_pil(viz["ela_b64"]), caption="Error Level Analysis (ELA)", use_container_width=True)
    with v3:
        st.image(b64_to_pil(viz["srm_b64"]), caption="SRM Noise Residuals", use_container_width=True)
    with v4:
        st.image(b64_to_pil(viz["heatmap_overlay_b64"]), caption="Tampering Heatmap Overlay", use_container_width=True)

    # Structured Risk Report
    st.subheader("📋 Structured JSON Risk Report & OCR Consistency Check")
    json_report = {k: v for k, v in report.items() if k != "visualizations"}
    if report["flagged_regions"]:
        st.dataframe(report["flagged_regions"], use_container_width=True)
    with st.expander("View Raw API JSON Response", expanded=True):
        st.json(json_report)


if __name__ == "__main__":
    main()
