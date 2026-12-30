"""Weighted reciprocal rank fusion, then case ranking to disease ranking."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    dense_weight: float  # 0 = BM25 only, 1 = dense only
    rrf_k: int           # larger = flatter rank discount
    n_cases: int         # fused cases that vote
    per_disease: int     # best cases counted per disease


def fuse(dense: list[dict], bm25: list[dict], p: Params) -> list[tuple[dict, float]]:
    scores, cases = {}, {}
    for weight, hits in ((p.dense_weight, dense), (1 - p.dense_weight, bm25)):
        if weight <= 0:
            continue
        for rank, case in enumerate(hits, start=1):
            key = case["case_id"]
            cases[key] = case
            scores[key] = scores.get(key, 0.0) + weight / (p.rrf_k + rank)
    ordered = sorted(scores, key=lambda k: (-scores[k], k))
    return [(cases[k], scores[k]) for k in ordered[: p.n_cases]]


def rank_diseases(fused: list[tuple[dict, float]], p: Params, level: str = "class_key") -> list[dict]:
    """A disease scores the sum of its best `per_disease` cases; those cases are its evidence."""
    by_label: dict[str, list[tuple[dict, float]]] = {}
    for case, score in fused:  # already sorted best first
        by_label.setdefault(case[level], []).append((case, score))
    ranked = [
        {"label": label, "score": sum(s for _, s in items[: p.per_disease]),
         "evidence": [c for c, _ in items[: p.per_disease]]}
        for label, items in by_label.items()
    ]
    return sorted(ranked, key=lambda r: (-r["score"], r["label"]))
