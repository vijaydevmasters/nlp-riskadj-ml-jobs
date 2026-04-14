"""
Vertex AI Custom Container — ModernBERT Embedding Server

Serves the fine-tuned BioClinical-ModernBERT-large embedding model behind a
standard Vertex AI predict interface.

Request format  (Vertex AI sends this):
    {"instances": [{"text": "span 1"}, {"text": "span 2"}, ...]}

Response format (Vertex AI expects this):
    {"predictions": [[0.021, -0.043, ...], [0.018, 0.091, ...]]}

Environment variables set by Vertex AI at runtime:
    AIP_HTTP_PORT       Port to listen on (default 8080)
    AIP_PREDICT_ROUTE   Path for prediction requests
    AIP_HEALTH_ROUTE    Path for health checks
    AIP_STORAGE_URI     GCS-backed local path with model artifacts

See: https://cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements
"""

import logging
import os
import subprocess
import time

# Block all HuggingFace Hub network calls — model must come from GCS only.
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
import torch.nn.functional as F
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoModel, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("embedding-server")

# Spans are typically ≤50 words (~70 tokens).  MAX_LENGTH=128 covers up to
# ~90 words safely.  With short sequences the L4's 24 GB VRAM can handle
# 512 samples per forward pass at ~3 GB total (model weights + activations).
GPU_BATCH_SIZE = 512
MAX_LENGTH = 128

model = None
tokenizer = None
device = None


app = FastAPI(title="ModernBERT Embedding Server")


@app.on_event("startup")
def load_model():
    global model, tokenizer, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    gcs_uri = os.environ.get("AIP_STORAGE_URI") or os.environ.get("MODEL_GCS_PATH")

    if not gcs_uri or not gcs_uri.startswith("gs://"):
        raise RuntimeError(
            "AIP_STORAGE_URI (or MODEL_GCS_PATH) must be set to a valid GCS path "
            f"(gs://...). Got: {gcs_uri!r}"
        )

    local_model_dir = "/tmp/model"
    logger.info(f"Downloading model from GCS: {gcs_uri}")
    os.makedirs(local_model_dir, exist_ok=True)
    result = subprocess.run(
        ["gsutil", "-m", "cp", "-r", gcs_uri.rstrip("/") + "/*", local_model_dir],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        logger.error(f"gsutil error: {result.stderr}")
        raise RuntimeError(f"Failed to download model from GCS: {result.stderr}")
    logger.info("Model downloaded successfully.")
    model_dir = local_model_dir

    logger.info(f"Loading tokenizer from {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    logger.info(f"Loading model from {model_dir}")
    model = AutoModel.from_pretrained(
        model_dir,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()

    logger.info(
        f"Model loaded — hidden_size={model.config.hidden_size}, "
        f"dtype={next(model.parameters()).dtype}, device={device}"
    )
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")


@app.get("/health")
@app.get("/ping")
def health():
    """Vertex AI health check (also mapped to AIP_HEALTH_ROUTE)."""
    if model is None:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return {"status": "healthy"}


@app.post("/predict")
async def predict(request: Request):
    """
    Vertex AI prediction endpoint (also mapped to AIP_PREDICT_ROUTE).

    Accepts {"instances": [{"text": "..."}, ...]}
    Returns  {"predictions": [[float, ...], ...]}

    Internally sub-batches to avoid GPU OOM on large requests.
    """
    body = await request.json()
    instances = body.get("instances", [])

    if not instances:
        return {"predictions": []}

    texts = [inst["text"] for inst in instances]
    total = len(texts)
    start = time.perf_counter()

    all_embeddings = []

    for i in range(0, total, GPU_BATCH_SIZE):
        chunk = texts[i: i + GPU_BATCH_SIZE]

        encoded = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            outputs = model(**encoded)

        token_emb = outputs.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        normalized = F.normalize(pooled, p=2, dim=1)

        all_embeddings.append(normalized.cpu())

    result = torch.cat(all_embeddings, dim=0)
    elapsed = time.perf_counter() - start
    logger.info(f"Embedded {total} texts in {elapsed:.3f}s ({total / elapsed:.0f} texts/s)")

    return {"predictions": result.tolist()}
