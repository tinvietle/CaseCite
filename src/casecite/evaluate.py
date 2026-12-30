"""Tune on train only: every train case is a query, with its own paper removed from the index."""
import json
import statistics
import time
from itertools import product

from .config import DENSE_MODELS, ROOT
from .data import load_split
from .embed import CachedEncoder
from .retrieval import Params, fuse, rank_diseases
from .store import CaseStore

DEPTH = 100
KS = (1, 3, 5, 10)
GRID = [Params(w, k, n, m) for w, k, n, m in product(
    (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0), (2, 10, 60), (10, 20, 50, 100), (1, 2, 3, 5))]


def score(queries, hits, p: Params) -> dict:
    out = {f"{level}@{k}": 0 for level in ("specific", "broad") for k in KS}
    for case, h in zip(queries, hits):
        fused = fuse(h["dense"], h["bm25"], p)
        for level, key, gold in (("specific", "class_key", case.class_key), ("broad", "group", case.group)):
            labels = [r["label"] for r in rank_diseases(fused, p, key)[: max(KS)]]
            for k in KS:
                out[f"{level}@{k}"] += gold in labels[:k]
    return {name: round(100 * n / len(queries), 1) for name, n in out.items()}


def main() -> None:
    train = load_split("train")
    avg_len = statistics.mean(len(c.text.split()) for c in train)
    report = {"queries": len(train), "avg_len": round(avg_len, 1), "models": {}}
    for dense in DENSE_MODELS:
        store = CaseStore(dense, avg_len)
        store.dense = CachedEncoder(store.dense, DENSE_MODELS[dense]["name"], ROOT / "data" / "vectors.sqlite")
        started = time.time()
        store.index(train)
        index_s = time.time() - started
        started = time.time()
        hits = [store.search(c.text, DEPTH, exclude_pmcid=c.pmcid) for c in train]
        query_ms = 1000 * (time.time() - started) / len(train)
        scored = [(score(train, hits, p), p) for p in GRID]
        best = {}
        for method, keep in (("bm25", lambda w: w == 0), ("dense", lambda w: w == 1),
                             ("hybrid", lambda w: 0 < w < 1)):
            # selection rule, fixed in advance: highest specific@5, then specific@1
            metrics, p = max((x for x in scored if keep(x[1].dense_weight)),
                             key=lambda x: (x[0]["specific@5"], x[0]["specific@1"]))
            best[method] = {"metrics": metrics, "params": vars(p)}
            print(dense, method, metrics, vars(p), flush=True)
        report["models"][dense] = {"index_seconds": round(index_s, 1), "query_ms": round(query_ms, 1),
                                   "best": best}
        print(dense, f"index {index_s:.0f}s, query {query_ms:.0f}ms", flush=True)
    (ROOT / "results" / "train_cv.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
