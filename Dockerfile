# Dockerfile for Medical Coding FastAPI Service
# Uses PDM for dependency management

FROM repo3.ibx.com:5001/python:3.10-slim

WORKDIR /app

# Copy Pip conf
COPY pip.conf /etc/pip.conf

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN bash -c 'ulimit -u 10000'
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1

RUN pip config --user set global.progress_bar off

# Install PDM
RUN pip install --no-cache-dir pdm --progress-bar off
#RUN pdm config pypi.url "https://repo.ibx.com/repository/pypi-group/simple"

# Copy PDM files
COPY pyproject.toml pdm.lock* ./

# Install dependencies using PDM
# --prod: only production dependencies
# --no-lock: skip lock file check if missing
# --no-self: don't install the project itself
#RUN pdm install --prod --no-lock --no-self
RUN pdm install --prod --no-lock --no-self

# Copy application code
COPY main.py .
COPY dxcode_rulebook/ ./dxcode_rulebook/

# Copy all pipeline modules
COPY hcc_inference_langgraph.py .
COPY hcc_pipeline_shared.py .
COPY hcc_code_mapper.py .
COPY hocr_parser.py .
COPY config.py .
COPY shared_utilities.py .
COPY cloudsql_connector.py .

# Copy fine-tuned LoRA model (ModernBERT)
COPY lora_trained_modeel_50k_charts_100min_100max/best ./lora_model

# Environment variables (override at runtime)
ENV VECTOR_DB_PATH=""
ENV LORA_CHECKPOINT_PATH="/app/lora_model"
ENV PORT=8080

# Use PDM to run the application
ENV PYTHONPATH=/app

# Expose port (Cloud Run will override this)
EXPOSE 8080

# Health check - CRITICAL for Cloud Run startup detection
# start-period must be LONG ENOUGH for CloudSQL initialization + model loading
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
   CMD python -c "import os, requests; requests.get(f'http://localhost:{os.getenv(\"PORT\", \"8080\")}/health', timeout=5)" || exit 1

# Run service using PDM
CMD ["pdm", "run", "python", "main.py"]

# Usage:
# docker build -t medical-coding-api .
# docker run -p 8000:8000 \
#   -e VECTOR_DB_PATH=/data/vector_db \
#   -e LORA_CHECKPOINT_PATH=/data/lora/best \
#   -v /path/to/vector_db:/data/vector_db \
#   -v /path/to/lora:/data/lora \
#   -v ~/.config/gcloud:/root/.config/gcloud \
#   medical-coding-api
