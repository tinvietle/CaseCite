"""Does a second search over only the cause clues improve disease retrieval? Train only.

Current hybrid list + one extra list, merged by weighted reciprocal rank fusion. The extra list's weight is
chosen on one half of the papers and scored on the other, then the halves swap. The same is done for a
presentation-only list as a control. Pass rule (fixed before running): the clue arm beats the current
search on held-out specific Hit@5 with McNemar p < 0.05.
"""
import hashlib
import json
import statistics
from dataclasses import asdict
from math import comb

from qdrant_client import models

from casecite.config import DENSE_MODELS, ROOT
from casecite.data import load_split, record_text
from casecite.embed import CachedEncoder
from casecite.retrieval import Params, rank_diseases
from casecite.store import CaseStore

VIEWS = {
    "clues": ("exposures_risk_factors", "past_medical_history", "medication_history", "lab_findings",
              "other_investigations"),
    "presentation": ("demographics", "chief_complaint", "history_of_present_illness", "physical_exam_findings",
                     "imaging_findings"),
}
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
DEPTH = 100


def p_value(a: int, b: int) -> float:
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def main() -> None:
    tuned = json.loads((ROOT / "results" / "train_cv.json").read_text())
    base = Params(**tuned["models"]["qwen"]["best"]["hybrid"]["params"])
    train = load_split("train")
    store = CaseStore("qwen", tuned["avg_len"])
    store.dense = CachedEncoder(store.dense, DENSE_MODELS["qwen"]["name"], ROOT / "data" / "vectors.sqlite")
    main_hits = [store.search(c.text, DEPTH, exclude_pmcid=c.pmcid) for c in train]

    raw = {p.stem: json.loads(p.read_text())["structured_fields"]
           for p in (ROOT.parent / "split_rag_v5" / "train").glob("*/*.json")}
    lists: dict[str, list[dict]] = {}

    def collection(view: str, kind: str):
        """Index one view of every case and search it with every case, leaving its own paper out."""
        texts = [record_text({k: raw[c.case_id].get(k) for k in VIEWS[view]}) for c in train]
        name = f"exp-{view}-{kind}"
        if store.client.collection_exists(name):
            store.client.delete_collection(name)
        if kind == "dense":
            store.client.create_collection(name, vectors_config={"v": models.VectorParams(
                size=store.spec["size"], distance=models.Distance.COSINE)})
            docs = [(i, v.tolist()) for i, v in zip((i for i, t in enumerate(texts) if t),
                                                    store.dense.embed([t for t in texts if t]))]
        else:
            store.client.create_collection(name, sparse_vectors_config={
                "v": models.SparseVectorParams(modifier=models.Modifier.IDF)})
            docs = [(i, models.SparseVector(**v.as_object())) for i, v in enumerate(store.sparse.embed(texts))]
        store.client.upload_points(name, [models.PointStruct(id=i, payload=asdict(train[i]), vector={"v": v})
                                          for i, v in docs], batch_size=128, wait=True)
        out = []
        asked = iter(store.dense.embed([store.spec["query_prefix"] + t for t in texts if t])) if kind == "dense" else None
        for case, text in zip(train, texts):
            if not text:
                out.append([])
                continue
            if kind == "dense":
                query = next(asked).tolist()
            else:
                query = models.SparseVector(**next(iter(store.sparse.query_embed(text))).as_object())
            skip = models.Filter(must_not=[models.FieldCondition(key="pmcid", match=models.MatchValue(value=case.pmcid))])
            out.append([h.payload for h in store.client.query_points(
                name, query=query, using="v", limit=DEPTH, query_filter=skip, with_payload=True).points])
        store.client.delete_collection(name)
        lists[f"{view}/{kind}"] = out
        print(f"searched {view} {kind}", flush=True)

    def hits_at_5(extra: list[str], weight: float) -> list[tuple[bool, bool]]:
        """(specific@5, specific@1) per case. Extra lists share `weight` in the dense:bm25 ratio of the main search."""
        shares = {name: (base.dense_weight if name.endswith("dense") else 1 - base.dense_weight) for name in extra}
        total = sum(shares.values()) or 1
        results = []
        for i, case in enumerate(train):
            sources = [((1 - weight) * base.dense_weight, main_hits[i]["dense"]),
                       ((1 - weight) * (1 - base.dense_weight), main_hits[i]["bm25"])]
            sources += [(weight * shares[name] / total, lists[name][i]) for name in extra]
            scores, found = {}, {}
            for w, hits in sources:
                if w <= 0:
                    continue
                for rank, hit in enumerate(hits, 1):
                    found[hit["case_id"]] = hit
                    scores[hit["case_id"]] = scores.get(hit["case_id"], 0.0) + w / (base.rrf_k + rank)
            top = sorted(scores, key=lambda k: (-scores[k], k))[: base.n_cases]
            labels = [r["label"] for r in rank_diseases([(found[k], scores[k]) for k in top], base)[:5]]
            results.append((case.class_key in labels, case.class_key in labels[:1]))
        return results

    half = [int(hashlib.sha256(c.pmcid.encode()).hexdigest(), 16) % 2 for c in train]
    percent = lambda flags: round(100 * statistics.mean(flags), 1)
    current = hits_at_5([], 0.0)
    report = {"queries": len(train), "current": {"specific@5": percent(r[0] for r in current),
                                                 "specific@1": percent(r[1] for r in current)}, "arms": {}}
    print("current", report["current"], flush=True)

    def evaluate(arm: str, extra: list[str]):
        table = {w: hits_at_5(extra, w) for w in WEIGHTS}
        held, chosen = [None] * len(train), []
        for side in (0, 1):
            tune = [i for i in range(len(train)) if half[i] != side]
            w = max(WEIGHTS, key=lambda w: (sum(table[w][i][0] for i in tune), sum(table[w][i][1] for i in tune), -w))
            chosen.append(w)
            for i in range(len(train)):
                if half[i] == side:
                    held[i] = table[w][i]
        won = sum(h[0] and not c[0] for h, c in zip(held, current))
        lost = sum(c[0] and not h[0] for h, c in zip(held, current))
        alone = hits_at_5(extra, 1.0)
        report["arms"][arm] = {"specific@5": percent(r[0] for r in held), "specific@1": percent(r[1] for r in held),
                               "alone_specific@5": percent(r[0] for r in alone), "weights": chosen,
                               "cases_gained": won, "cases_lost": lost, "p_value": round(p_value(won, lost), 4)}
        print(arm, report["arms"][arm], flush=True)
        (ROOT / "results" / "two_search_train.json").write_text(json.dumps(report, indent=2))

    for view in VIEWS:  # BM25 first: no embedding needed, so a first answer arrives early
        collection(view, "bm25")
    for view in VIEWS:
        evaluate(f"{view}: words only", [f"{view}/bm25"])
    for view in VIEWS:
        collection(view, "dense")
        evaluate(f"{view}: meaning only", [f"{view}/dense"])
        evaluate(f"{view}: meaning + words", [f"{view}/dense", f"{view}/bm25"])


if __name__ == "__main__":
    main()
