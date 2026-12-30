#!/usr/bin/env bash
# Start Qdrant, the explanation model and the web app on this machine. Ollama must already be running.
set -euo pipefail
cd "$(dirname "$0")/.."
# Optional settings and keys, never committed. See .env.example.
if [ -f .env ]; then set -a; . ./.env; set +a; fi
docker compose up -d qdrant
# With CASECITE_LLM_URL set, the explanation model is already served elsewhere. Otherwise serve it here:
# it gets the GPU and the embedding model stays on CPU (CASECITE_OLLAMA_NUM_GPU=0).
if [ -z "${CASECITE_LLM_URL:-}" ]; then
  model=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/*/Qwen3.5-0.8B-Q4_K_M.gguf | head -1)
  llama serve -m "$model" --host 127.0.0.1 --port 8090 -c 16384 --reasoning off --no-mmproj -ngl all > data/llama.log 2>&1 &
  trap 'kill %1' EXIT
fi
.venv/bin/python scripts/build.py
.venv/bin/uvicorn --factory casecite.api:create_app --host 127.0.0.1 --port 8000
