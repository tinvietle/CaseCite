"""Retrieval's first three vs the single agent vs the agent team, on the same random train cases (own paper hidden).

    python scripts/eval_compare.py qwen4b 100     # label for the served model, number of cases
Safe to rerun: finished cases are kept in data/compare_<label>.jsonl.
"""
import json
import math
import random
import sys
import time

from casecite import agent, multi
from casecite.config import ROOT
from casecite.data import load_split
from casecite.evaluate import DEPTH
from casecite.service import Predictor, candidates

SEED = 1  # not the seed of the 10-case checks
ARMS = ("retrieval3", "single", "team")


class HidePaper(Predictor):
    pmcid = ""

    def __init__(self):
        super().__init__()
        self._search = lambda text: self.store.search(text, DEPTH, exclude_pmcid=self.pmcid)


def mcnemar(rows: list[dict], a: str, b: str) -> dict:
    """Exact paired test: only the cases where one method is right and the other wrong carry information."""
    won, lost = sum(r[a] and not r[b] for r in rows), sum(r[b] and not r[a] for r in rows)
    n = won + lost
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(won, lost) + 1)) / 2 ** n) if n else 1.0
    return {"only_" + a: won, "only_" + b: lost, "p": round(p, 4)}


def main() -> None:
    label, count = sys.argv[1], int(sys.argv[2])
    train = load_split("train")
    sample = random.Random(SEED).sample(train, count)
    raw = {p.stem: json.loads(p.read_text())["structured_fields"]
           for p in (ROOT.parent / "split_rag_v5" / "train").glob("*/*.json")}
    log = ROOT / "data" / f"compare_{label}.jsonl"
    done = {r["case_id"]: r for r in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    predictor = HidePaper()
    single, team = agent.build(predictor), multi.build(predictor)
    for i, case in enumerate(sample, 1):
        if case.case_id in done:
            continue
        predictor.pmcid, started = case.pmcid, time.time()
        fields = {k: v if isinstance(v, str) else "; ".join(v) for k, v in raw[case.case_id].items() if v}
        top = candidates(predictor._search(case.text), predictor.params)
        gold = next((r["disease"] for r in top if r["class_key"] == case.class_key), None)
        one = list(agent.events(single, fields))[-1]
        many = list(multi.events(team, fields))[-1]
        row = {"case_id": case.case_id, "disease": case.disease, "in5": gold is not None,
               "retrieval3": case.class_key in [r["class_key"] for r in top[:3]],
               "single": gold in one["diseases"], "team": case.class_key in many["class_keys"],
               "single_picks": one["diseases"], "team_picks": many["diseases"], "seconds": round(time.time() - started, 1)}
        with log.open("a") as out:
            out.write(json.dumps(row) + "\n")
        done[case.case_id] = row
        if i % 10 == 0:
            print(i, {a: sum(r[a] for r in done.values()) for a in ARMS}, f"of {len(done)}", flush=True)
    rows = [done[c.case_id] for c in sample]
    summary = {
        "model": label, "cases": count, "seed": SEED, "in_top5": sum(r["in5"] for r in rows),
        **{a: sum(r[a] for r in rows) for a in ARMS},
        "compared_with_retrieval": {a: mcnemar(rows, a, "retrieval3") for a in ("single", "team")},
        "team_vs_single": mcnemar(rows, "team", "single"),
    }
    (ROOT / "results" / f"compare_{label}.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
