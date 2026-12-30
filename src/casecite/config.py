import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("CASECITE_DATA_DIR", ROOT.parent / "split_rag_v5"))
# The folder the app indexes: uploads and structured cases. DATA_DIR only fills it on the first start.
LIBRARY_DIR = Path(os.getenv("CASECITE_LIBRARY", ROOT / "data" / "library"))
# The app has its own index, so uploads never reach the evaluation index ("cases-qwen").
COLLECTION = "library-qwen"
QDRANT_URL = os.getenv("CASECITE_QDRANT_URL", "http://127.0.0.1:6333")

# Dense encoder, served by Ollama. The query instruction follows the Qwen3-Embedding model card.
DENSE_MODELS = {
    "qwen": {"name": "qwen3-embedding:0.6b", "size": 1024, "doc_prefix": "",
             "query_prefix": "Instruct: Given a patient record, retrieve records of patients "
                             "with the same disease\nQuery: "},
}
OLLAMA_URL = os.getenv("CASECITE_OLLAMA_URL", "http://127.0.0.1:11434")
# OpenAI-compatible server that writes explanations (llama serve). It never chooses diseases.
LLM_URL = os.getenv("CASECITE_LLM_URL", "http://127.0.0.1:8090")
# Only for a hosted OpenAI-compatible service: its model name and key. Not needed for llama serve.
LLM_MODEL = os.getenv("CASECITE_LLM_MODEL", "")
LLM_API_KEY = os.getenv("CASECITE_LLM_API_KEY", "")
# Licences whose case text may be shown, e.g. "CC BY,CC0" for a public site. Empty = show every case.
# The search still ranks diseases on all cases; this only limits whose text leaves the search.
SHOW_LICENSES = frozenset(x.strip() for x in os.getenv("CASECITE_SHOW_LICENSES", "").split(",") if x.strip())
# GPU layers for the embedding model. 0 keeps it on CPU, leaving the GPU to the explanation model.
OLLAMA_NUM_GPU = int(os.getenv("CASECITE_OLLAMA_NUM_GPU", "0"))
# Context length for the embedding model; a smaller one needs less GPU memory. 0 = the server's default.
OLLAMA_NUM_CTX = int(os.getenv("CASECITE_OLLAMA_NUM_CTX", "4096"))
SPARSE_MODEL = "Qdrant/bm25"
# How many specialist agents run at once. All requests share the model server's context, so keep it small.
PARALLEL = int(os.getenv("CASECITE_PARALLEL", "2"))
