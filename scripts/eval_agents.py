"""Does the verifier's set of 3 hold the right disease more often than retrieval's first 3?

Train cases only, each with its own paper hidden. Resumable: finished cases are kept in data/.
Needs Qdrant and the explanation model running (scripts/run_local.sh).
"""
import json
import random
import statistics
import time
from math import comb

from casecite.config import DENSE_MODELS, ROOT
from casecite.data import load_split
from casecite.embed import CachedEncoder
from casecite.evaluate import DEPTH
from casecite.explain import explain
from casecite.retrieval import Params
from casecite.service import candidates
from casecite.store import CaseStore
from casecite.verify import verify

N, SEED = 10, 0  # one case from each of N disease groups; small because each case needs six model calls
LOG = ROOT / "data" / "agents_train_10.jsonl"


def p_value(a: int, b: int) -> float:
    """Exact McNemar test on the cases where only one of the two was right."""
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def main() -> None:
    tuned = json.loads((ROOT / "results" / "train_cv.json").read_text())
    params = Params(**tuned["models"]["qwen"]["best"]["hybrid"]["params"])
    train = load_split("train")
    store = CaseStore("qwen", tuned["avg_len"])
    store.dense = CachedEncoder(store.dense, DENSE_MODELS["qwen"]["name"], ROOT / "data" / "vectors.sqlite")
    done = {r["id"]: r for r in map(json.loads, LOG.read_text().splitlines())} if LOG.exists() else {}
    rng = random.Random(SEED)
    sample = [rng.choice([c for c in train if c.group == g]) for g in rng.sample(sorted({c.group for c in train}), N)]
    for i, case in enumerate(sample, 1):
        if case.case_id not in done:
            started = time.time()
            top = candidates(store.search(case.text, DEPTH, exclude_pmcid=case.pmcid), params)
            names = {r["disease"]: r["class_key"] for r in top}
            notes = [(r["disease"], explain(case.text, r["disease"], [c["text"] for c in r["cases"]])) for r in top]
            keep = [names[n] for n in verify(case.text, notes)["keep"]]
            keys = [r["class_key"] for r in top]
            done[case.case_id] = {"id": case.case_id, "disease": case.disease, "kept": [k.split("||")[1] for k in keep],
                                  "retrieved": [r["disease"] for r in top],
                                  "retrieval3": case.class_key in keys[:3],
                                  "verifier3": case.class_key in keep, "top5": case.class_key in keys,
                                  "readable": bool(keep), "seconds": round(time.time() - started, 1)}
            with LOG.open("a") as log:
                log.write(json.dumps(done[case.case_id]) + "\n")
        if i % 10 == 0 or i == N:
            rows = list(done.values())
            only_v = sum(r["verifier3"] and not r["retrieval3"] for r in rows)
            only_r = sum(r["retrieval3"] and not r["verifier3"] for r in rows)
            summary = {"cases": len(rows), **{k: round(100 * statistics.mean(r[k] for r in rows), 1)
                       for k in ("retrieval3", "verifier3", "top5", "readable")},
                       "only_verifier_right": only_v, "only_retrieval_right": only_r,
                       "p_value": round(p_value(only_v, only_r), 4),
                       "seconds_per_case": round(statistics.median(r["seconds"] for r in rows), 1)}
            (ROOT / "results" / "agents_train.json").write_text(json.dumps(summary, indent=2))
            print(summary, flush=True)


if __name__ == "__main__":
    main()
