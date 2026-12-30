"""Online phase: retrieve, fuse and rank with the settings frozen from train."""
import json
from functools import lru_cache
from itertools import islice

from .config import COLLECTION, ROOT, SHOW_LICENSES
from .data import record_text
from .evaluate import DEPTH
from .retrieval import Params, fuse, rank_diseases
from .store import CaseStore

TOP = 5


def candidates(hits: dict, params: Params, licenses: frozenset = frozenset(), top: int = TOP) -> list[dict]:
    """The top diseases with their supporting cases, from the two ranked lists.

    With `licenses`, diseases are ranked on all cases, but only cases under those licences are returned.
    """
    fused = fuse(hits["dense"], hits["bm25"], params)
    position = {case["case_id"]: i for i, (case, _) in enumerate(fused, start=1)}
    keys = ("case_id", "title", "link", "license", "text")
    def shown(ranked: dict) -> list[dict]:
        if not licenses:
            return ranked["evidence"]
        mine = (c for c, _ in fused if c["class_key"] == ranked["label"] and c["license"] in licenses)
        return list(islice(mine, params.per_disease))

    return [{
        "class_key": r["label"], "disease": r["evidence"][0]["disease"], "group": r["evidence"][0]["group"],
        "retrieved": len(fused),
        # "rank" is the case's place among all retrieved cases. No score is shown: it is not a probability.
        "cases": [{**{k: c[k] for k in keys}, "rank": position[c["case_id"]]} for c in shown(r)],
    } for r in rank_diseases(fused, params)[:top]]


class Predictor:
    def __init__(self, store: CaseStore | None = None):
        tuned = json.loads((ROOT / "results" / "train_cv.json").read_text())
        self.params = Params(**tuned["models"]["qwen"]["best"]["hybrid"]["params"])
        self.store = store or CaseStore("qwen", tuned["avg_len"], collection=COLLECTION)
        # Embedding on CPU takes seconds, so "explain" reuses the search. Kept in memory only.
        self._search = lru_cache(maxsize=32)(lambda text: self.store.search(text, DEPTH))

    def add(self, case) -> None:
        self.store.add(case)
        self._search.cache_clear()

    def remove(self, case_id: str) -> None:
        self.store.remove(case_id)
        self._search.cache_clear()

    def cases_of(self, class_key: str) -> list[dict]:
        return self.store.cases_of(class_key)

    def nearest(self, fields: dict) -> list[str]:
        """Case ids closest to this record by the embedding alone (no BM25)."""
        return [c["case_id"] for c in self._search(record_text(fields))["dense"][:10]]

    def predict(self, fields: dict) -> list[dict]:
        hits = self._search(record_text(fields))
        return candidates(hits, self.params, SHOW_LICENSES)
