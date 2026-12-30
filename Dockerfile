# The web app only. Case data and models are not baked in: they are mounted or served separately.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed NUMBA_CACHE_DIR=/tmp/numba HF_HUB_DISABLE_PROGRESS_BARS=1
WORKDIR /app

# Exact versions first, so this layer is reused until they change.
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

# The keyword (BM25) model is small; keeping it in the image means no download at start.
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding('Qdrant/bm25')"

COPY pyproject.toml README.md ./
COPY src src
COPY scripts scripts
COPY results/train_cv.json results/train_cv.json
# The app runs as a normal user: these are the only places it writes to.
RUN pip install --no-cache-dir --no-deps -e . && mkdir -p data && chown -R 1000:1000 data results /opt/fastembed

USER 1000:1000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=20s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.getenv(\"CASECITE_PORT\",\"8000\")}/api/health', timeout=15)"

CMD ["sh", "-c", "python scripts/build.py && exec uvicorn --factory casecite.api:create_app --host ${CASECITE_HOST:-0.0.0.0} --port ${CASECITE_PORT:-8000}"]
