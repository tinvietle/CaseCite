"""The agent team with N candidates, on the same random train cases as eval_compare.py (own paper hidden).

    CASECITE_PARALLEL=10 python scripts/eval_multi_top.py vllm_top10 10
Safe to rerun: finished cases are kept in data/multi_<label>.jsonl.
"""
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from casecite import multi
from casecite.config import ROOT
from casecite.data import load_split
from casecite.service import candidates

from eval_compare import SEED, HidePaper, mcnemar


class TopN(HidePaper):
    top = 5

    def predict(self, fields):
        from casecite.data import record_text
        return candidates(self._search(record_text(fields)), self.params, top=self.top)


# Cases run at the same time, so the model server has many requests to batch.
WORKERS = 8


def main() -> None:
    label, top, count = sys.argv[1], int(sys.argv[2]), 100
    train = load_split("train")
    sample = random.Random(SEED).sample(train, count)
    raw = {p.stem: json.loads(p.read_text())["structured_fields"]
           for p in (ROOT.parent / "split_rag_v5" / "train").glob("*/*.json")}
    log = ROOT / "data" / f"multi_{label}.jsonl"
    done = {r["case_id"]: r for r in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    local = threading.local()  # each worker hides a different paper, so it needs its own predictor

    def run(case):
        if not hasattr(local, "team"):
            local.predictor = TopN()
            local.predictor.top = top
            local.team = multi.build(local.predictor)
        predictor, started = local.predictor, time.time()
        predictor.pmcid = case.pmcid
        fields = {k: v if isinstance(v, str) else "; ".join(v) for k, v in raw[case.case_id].items() if v}
        events = list(multi.events(local.team, fields))
        answer, reports = events[-1], [e for e in events if e.get("phase") == "report"]
        return {"case_id": case.case_id, "listed": case.class_key in [r["class_key"] for r in predictor.predict(fields)],
                "team": case.class_key in answer["class_keys"], "picks": answer["diseases"],
                "reports": sum(r["finished"] for r in reports), "quotes_kept": sum(len(r["fits"]) for r in reports),
                "quotes_removed": sum(r["quotes_dropped"] for r in reports), "seconds": round(time.time() - started, 1)}

    started, failed = time.time(), []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(run, c) for c in sample if c.case_id not in done]
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                row = job.result()
            except Exception as error:  # keep the other cases; a rerun does the missing ones
                failed.append(f"{type(error).__name__}: {error}")
                continue
            with log.open("a") as out:
                out.write(json.dumps(row) + "\n")
            done[row["case_id"]] = row
            if n % 10 == 0:
                print(f"{len(done)} done, right {sum(r['team'] for r in done.values())}, "
                      f"{(time.time() - started) / n:.1f} s per case", flush=True)
    if failed:
        sys.exit(f"{len(failed)} cases failed, first: {failed[0]}")
    print(f"ran {len(jobs)} cases in {time.time() - started:.0f} s")
    rows = [done[c.case_id] for c in sample]
    before = {r["case_id"]: r for r in map(json.loads, (ROOT / "data" / "compare_qwen4b.jsonl").read_text().splitlines())}
    joined = [{"new": r["team"], "llama_team": before[r["case_id"]]["team"],
               "retrieval3": before[r["case_id"]]["retrieval3"]} for r in rows]
    summary = {
        "label": label, "candidates": top, "cases": count, "listed": sum(r["listed"] for r in rows),
        "right": sum(r["team"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("reports", "quotes_kept", "quotes_removed")},
        "median_seconds": statistics.median(r["seconds"] for r in rows),
        "vs_retrieval3": mcnemar(joined, "new", "retrieval3"), "vs_llama_team5": mcnemar(joined, "new", "llama_team"),
    }
    (ROOT / "results" / f"multi_{label}.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
