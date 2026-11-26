"""Export DualStreamUNet to ONNX, apply INT8 Dynamic Quantization, and benchmark CPU latency & accuracy."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from pixelvow.model import DualStreamUNet
from pixelvow.synthetic_data import generate_synthetic_split
from pixelvow.train import TamperDataset


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _eval_predictions(preds: List[np.ndarray], targets: List[np.ndarray], threshold: float = 0.5) -> Dict[str, float]:
    tp = fp = fn = 0.0
    for pred_logits, tgt in zip(preds, targets):
        p = (_sigmoid(pred_logits) > threshold).astype(np.float32)
        tp += float((p * tgt).sum())
        fp += float((p * (1.0 - tgt)).sum())
        fn += float(((1.0 - p) * tgt).sum())
    iou = tp / (tp + fp + fn + 1e-6)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-6)
    return {"iou": round(iou, 4), "f1": round(f1, 4)}


def export_and_benchmark(
    ckpt_path: str = "artifacts/best_model.pt",
    output_dir: str = "artifacts",
    val_dir: str = "data/synthetic/val_bench",
    input_size: int = 384,
    num_bench_samples: int = 16,
) -> Dict[str, object]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = DualStreamUNet(pretrained_rgb=False)
    ckpt_file = Path(ckpt_path)
    if ckpt_file.exists():
        state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        input_size = int(state.get("input_size", input_size))
    model.eval()

    fp32_onnx = out_path / "pixelvow_fp32.onnx"
    int8_onnx = out_path / "pixelvow_int8.onnx"

    dummy_rgb = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    dummy_for = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_rgb, dummy_for),
        str(fp32_onnx),
        input_names=["rgb", "forensic"],
        output_names=["mask_logits", "cls_logit"],
        dynamic_axes={
            "rgb": {0: "batch"},
            "forensic": {0: "batch"},
            "mask_logits": {0: "batch"},
            "cls_logit": {0: "batch"},
        },
        opset_version=18,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QUInt8,
    )

    # Prepare validation samples for latency & accuracy benchmarking
    records = generate_synthetic_split(val_dir, num_samples=num_bench_samples, seed=777)
    ds = TamperDataset(records, input_size=input_size)
    samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(len(ds)):
        r, f, m = ds[i]
        samples.append((r.numpy()[None, ...], f.numpy()[None, ...], m.numpy()[None, ...]))

    # 1) PyTorch FP32 benchmark
    pt_preds, targets, pt_times = [], [], []
    with torch.no_grad():
        # Warmup
        _ = model(dummy_rgb, dummy_for)
        for r, f, m in samples:
            t0 = time.perf_counter()
            ml, _ = model(torch.from_numpy(r), torch.from_numpy(f))
            pt_times.append((time.perf_counter() - t0) * 1000.0)
            pt_preds.append(ml.numpy())
            targets.append(m)
    pt_metrics = _eval_predictions(pt_preds, targets)

    # 2) ONNX FP32 benchmark
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    fp32_preds, fp32_times = [], []
    _ = sess_fp32.run(None, {"rgb": samples[0][0], "forensic": samples[0][1]})
    for r, f, _ in samples:
        t0 = time.perf_counter()
        ml, _ = sess_fp32.run(None, {"rgb": r, "forensic": f})
        fp32_times.append((time.perf_counter() - t0) * 1000.0)
        fp32_preds.append(ml)
    fp32_metrics = _eval_predictions(fp32_preds, targets)

    # 3) ONNX INT8 benchmark
    sess_int8 = ort.InferenceSession(str(int8_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    int8_preds, int8_times = [], []
    _ = sess_int8.run(None, {"rgb": samples[0][0], "forensic": samples[0][1]})
    for r, f, _ in samples:
        t0 = time.perf_counter()
        ml, _ = sess_int8.run(None, {"rgb": r, "forensic": f})
        int8_times.append((time.perf_counter() - t0) * 1000.0)
        int8_preds.append(ml)
    int8_metrics = _eval_predictions(int8_preds, targets)

    pt_size_mb = round(ckpt_file.stat().st_size / (1024 * 1024), 2) if ckpt_file.exists() else 0.0
    fp32_size_mb = round(fp32_onnx.stat().st_size / (1024 * 1024), 2)
    int8_size_mb = round(int8_onnx.stat().st_size / (1024 * 1024), 2)

    report = {
        "input_size": input_size,
        "num_samples": len(samples),
        "pytorch_fp32": {
            "size_mb": pt_size_mb,
            "mean_latency_ms": round(float(np.mean(pt_times)), 2),
            "p95_latency_ms": round(float(np.percentile(pt_times, 95)), 2),
            **pt_metrics,
        },
        "onnx_fp32": {
            "size_mb": fp32_size_mb,
            "mean_latency_ms": round(float(np.mean(fp32_times)), 2),
            "p95_latency_ms": round(float(np.percentile(fp32_times, 95)), 2),
            **fp32_metrics,
        },
        "onnx_int8": {
            "size_mb": int8_size_mb,
            "mean_latency_ms": round(float(np.mean(int8_times)), 2),
            "p95_latency_ms": round(float(np.percentile(int8_times, 95)), 2),
            **int8_metrics,
        },
    }

    (out_path / "benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PixelVow ONNX FP32/INT8 and benchmark CPU inference")
    parser.add_argument("--ckpt", type=str, default="artifacts/best_model.pt")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument("--input-size", type=int, default=384)
    args = parser.parse_args()
    export_and_benchmark(ckpt_path=args.ckpt, output_dir=args.output_dir, input_size=args.input_size)


if __name__ == "__main__":
    main()
