# 🔍 PixelVow — Real-Time Document Forgery & Tampering Localization Engine

PixelVow is a production-grade computer vision forensics & semantic segmentation system that detects digitally altered documents (invoices, salary slips, bank receipts, and employee IDs) in **<200ms on CPU**, localizes tampered regions at the pixel level, and outputs a structured JSON risk report with OCR/consistency checks.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Uploaded Image / PDF"] --> B["Forensic Preprocessing"]
    B --> B1["RGB Stream (384x384)"]
    B --> B2["ELA + SRM Noise Residuals"]
    B1 --> C["Dual-Stream U-Net (MobileNetV3-Small + Forensic CNN)"]
    B2 --> C
    C --> D["ONNX Runtime INT8 (<105ms CPU)"]
    D --> E["Pixel Tampering Heatmap + Bounding Boxes"]
    E --> F["Lightweight OCR & Edge Sharpness Check"]
    F --> G["FastAPI JSON Risk Report + Streamlit UI"]
```

### Key Technical Highlights
1. **Dual-Stream Forensic Input Engineering (`pixelvow/forensics.py`)**:
   - Standard RGB CNNs miss subtle Photoshop/PDF edits because altered text still looks visually plausible.
   - PixelVow feeds a **Dual-Stream Input**:
     1. **Raw RGB Stream** (`MobileNetV3-Small` backbone) for semantic document layout.
     2. **Forensic Noise Stream** combining **Error Level Analysis (ELA)** (exposing JPEG re-compression deltas) and **Steganalysis Rich Model (SRM)** high-pass residual filters (exposing splicing & copy-move noise discontinuities).
2. **Handling Extreme Class Imbalance (`pixelvow/model.py`)**:
   - Forged documents typically have ~98% authentic pixels and ~2% tampered pixels.
   - Trained with **`FocalDiceLoss`** (Binary Focal Loss $\alpha=0.75, \gamma=2.0$ + Soft Dice Loss + Document-level BCE).
3. **Synthetic Tampering Data Pipeline (`pixelvow/synthetic_data.py`)**:
   - Programmatically generates realistic invoices, salary slips, receipts, and ID cards with **amount splicing**, **copy-move forgery**, and **pasted signatures/stamps** across randomized JPEG compression qualities (50–95), producing exact pixel-level ground-truth masks.
4. **Experiment Tracking & ONNX INT8 Optimization (`pixelvow/train.py`, `pixelvow/export_onnx.py`)**:
   - Logs training/validation loss, IoU, and F1 scores to **MLflow** (`artifacts/mlflow.db`).
   - Exports to **ONNX** and applies **INT8 Dynamic Quantization** via ONNX Runtime.

---

## 📊 Measured CPU Benchmark Results

Benchmarked on CPU (`384x384` dual-stream input, `artifacts/benchmark_results.json`):

| Runtime / Precision | Model Size | Mean Latency (ms) | P95 Latency (ms) | Val IoU | Val F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | 2.45 MB | 134.62 ms | 167.94 ms | 0.4051 | 0.5766 |
| **ONNX Runtime FP32** | 2.36 MB | **80.96 ms** | **92.45 ms** | 0.4051 | 0.5766 |
| **ONNX Runtime INT8 (Dynamic)** | **0.75 MB (-69%)** | 100.23 ms | 120.04 ms | 0.4037 | 0.5752 (-0.14%) |

> Both ONNX FP32 and ONNX INT8 comfortably beat the **<200ms CPU latency** target while cutting model size by **69%** (2.45 MB → 0.75 MB) with only a **0.14% F1 delta**.

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train, Export ONNX INT8 & Benchmark (Optional — pre-built artifacts included)
```bash
python -m pixelvow.train --epochs 8 --num-train 96 --num-val 24
python -m pixelvow.export_onnx
```
View MLflow experiment runs:
```bash
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

### 3. Run the Interactive Streamlit Demo (with 5 One-Click Samples)
```bash
streamlit run app/streamlit_app.py
```

### 4. Run the FastAPI Production Service
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
- **Swagger Docs**: `http://localhost:8000/docs`
- **Health Check**: `GET /health`
- **List Demo Samples**: `GET /samples`
- **Analyze Document (Image or PDF)**: `POST /analyze`

### 5. Run Tests
```bash
python -m pytest -v
```

### 6. Docker (Multi-Stage Build)
```bash
docker build -t pixelvow:latest .
docker run -p 8000:8000 pixelvow:latest
```

---

## 📁 Project Structure
```text
├── pixelvow/
│   ├── forensics.py        # PDF rendering, ELA, and 3-channel SRM noise residuals
│   ├── model.py            # DualStreamUNet (MobileNetV3 + ForensicCNN) & FocalDiceLoss
│   ├── synthetic_data.py   # Synthetic document & tampering mask generator + demo samples
│   ├── train.py            # PyTorch training loop with MLflow tracking
│   ├── export_onnx.py      # ONNX export, INT8 dynamic quantization & CPU benchmarking
│   ├── ocr_check.py        # Region-level OCR (Tesseract + OpenCV fallback) & sharpness check
│   └── inference.py        # Production PixelVowEngine (ONNX Runtime + heatmap overlays)
├── api/
│   └── main.py             # FastAPI async endpoints & Pydantic RiskReport schemas
├── app/
│   └── streamlit_app.py    # Interactive recruiter demo with one-click sample buttons
├── tests/
│   └── test_pixelvow.py    # Unit & integration tests
├── artifacts/              # Trained weights, ONNX FP32/INT8 models, MLflow DB & benchmarks
├── assets/samples/         # 4 tampered + 1 authentic sample documents
├── Dockerfile              # Multi-stage production container
└── requirements.txt
```
