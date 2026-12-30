"""Dense vectors come from an Ollama server; BM25 runs in-process (see store.py)."""
import hashlib
import json
import sqlite3
import urllib.request

import numpy as np

from .config import OLLAMA_NUM_CTX, OLLAMA_NUM_GPU, OLLAMA_URL


class OllamaEmbedding:
    def __init__(self, model: str, url: str = OLLAMA_URL):
        self.model, self.url = model, url

    def embed(self, texts: list[str], batch_size: int = 16):
        for start in range(0, len(texts), batch_size):
            body = json.dumps({"model": self.model, "input": texts[start:start + batch_size],
                               "options": {"num_gpu": OLLAMA_NUM_GPU, **({"num_ctx": OLLAMA_NUM_CTX} if OLLAMA_NUM_CTX else {})}}).encode()
            request = urllib.request.Request(f"{self.url}/api/embed", body,
                                             {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=600) as response:
                yield from (np.array(v) for v in json.load(response)["embeddings"])


def dense_encoder(spec: dict):
    return OllamaEmbedding(spec["name"])


class CachedEncoder:
    """Keeps vectors on disk so a restarted evaluation does not embed anything twice."""

    def __init__(self, encoder, name: str, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.encoder, self.name, self.db, self.computed = encoder, name, sqlite3.connect(path), 0
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")

    def embed(self, texts: list[str], batch_size: int = 16):
        keys = [hashlib.sha256(f"{self.name}\0{text}".encode()).hexdigest() for text in texts]
        for start in range(0, len(texts), batch_size):
            chunk = keys[start:start + batch_size]
            stored = {k: self.db.execute("SELECT vector FROM vectors WHERE key = ?", (k,)).fetchone() for k in chunk}
            missing = {k: texts[start + i] for i, k in enumerate(chunk) if not stored[k]}
            new = {}
            if missing:  # only texts never seen before reach the model
                vectors = self.encoder.embed(list(missing.values()), batch_size=batch_size)
                new = {k: np.asarray(v, dtype=np.float32) for k, v in zip(missing, vectors)}
                with self.db:
                    self.db.executemany("INSERT INTO vectors VALUES (?, ?)", [(k, v.tobytes()) for k, v in new.items()])
                before, self.computed = self.computed, self.computed + len(new)
                if self.computed // 250 > before // 250:
                    print(f"{self.name}: {self.computed} texts embedded", flush=True)
            for k in chunk:
                yield new[k] if k in new else np.frombuffer(stored[k][0], dtype=np.float32)
