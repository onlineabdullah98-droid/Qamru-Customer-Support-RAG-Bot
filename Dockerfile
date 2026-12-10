# Qamru Support Agent: FastAPI + LangGraph + local embeddings, in one container.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only PyTorch first: the default Linux wheel also bundles GPU (CUDA) libraries
# that we don't need and that make the image several GB bigger.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
COPY requirements.txt .
RUN pip install -r requirements.txt

# Run as a normal user instead of root.
RUN useradd --create-home appuser && chown appuser /app
USER appuser

COPY --chown=appuser app ./app
COPY --chown=appuser data ./data
COPY --chown=appuser web ./web

# Download the embedding model and build the knowledge base while building the image,
# so the container starts quickly and doesn't download 470 MB on every start.
RUN python -c "from app.embeddings import get_model; get_model()" && python -m app.ingest

# Render tells the app which port to use through $PORT (10000 by default).
EXPOSE 10000
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips '*'"]
