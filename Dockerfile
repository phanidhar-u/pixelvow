# Multi-stage Docker build for PixelVow (FastAPI + Streamlit + ONNX Runtime INT8)
FROM python:3.10-slim AS builder

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

FROM python:3.10-slim AS runtime

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /root/.local /root/.local
ENV PATH="/root/.local/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY pixelvow/ ./pixelvow/
COPY api/ ./api/
COPY app/ ./app/
COPY assets/ ./assets/
COPY artifacts/ ./artifacts/

EXPOSE 8000 8501

# Default: FastAPI production inference server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
