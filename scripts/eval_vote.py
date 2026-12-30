"""One reporter (A) against a majority vote of several reporter runs (B), on the same specialist reports.

    CASECITE_PARALLEL=10 python scripts/eval_vote.py vllm_vote5
A is the reporter run the app makes. B adds runs on the same five reports in other shuffled orders and keeps the
three diseases picked most often. Safe to rerun: finished cases, with their reports, are in data/vote_<label>.jsonl.
"""
import collections
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from casecite import multi
from casecite.config import ROOT
from casecite.data import load_split, record_text
from casecite.explain import complete, parse

from eval_compare import SEED, HidePaper, mcnemar

RUNS, WORKERS = 5, 8


def majority(picks: list[list[str]], seed: str) -> tuple[list[str], bool]:
    """The three picked most often; a tie for the last place is broken at random (seeded). Also says if it tied."""
    votes = collections.Counter(k for trio in picks for k in trio)
    keys = sorted(votes)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda k: -votes[k])
    return keys[:3], len(keys) > 3 and votes[keys[2]] == votes[keys[3]]


def main() -> None:
    label = sys.argv[1]
    train = load_split("train")
    sample = random.Random(SEED).sample(train, 100)
    raw = {p.stem: json.loads(p.read_text())["structured_fields"]
           for p in (ROOT.parent / "split_rag_v5" / "train").glob("*/*.json")}
    log = ROOT / "data" / f"vote_{label}.jsonl"
    done = {r["case_id"]: r for r in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    local = threading.local()

    def run(case):
        if not hasattr(local, "team"):
            local.predictor = HidePaper()
            local.team = multi.build(local.predictor)
        local.predictor.pmcid = case.pmcid
        fields = {k: v if isinstance(v, str) else "; ".join(v) for k, v in raw[case.case_id].items() if v}
        events = list(multi.events(local.team, fields))
        reports = sorted((e for e in events if e.get("phase") == "report"), key=lambda e: e["agent"])
        record, picks = record_text(fields), [events[-1]["class_keys"]]
        for n in range(1, RUNS):
            prompt, schema, lettered = multi.reporter_inputs(record, reports, salt=f"vote{n}")
            call = parse(complete(prompt, schema, system=multi.REPORTER))
            keep = call.get("keep") if call.get("keep") in schema["properties"]["keep"]["enum"] else ""
            picks.append([lettered[x]["class_key"] for x in keep])
        voted, tied = majority(picks, case.case_id)
        return {"case_id": case.case_id, "listed": case.class_key in [r["class_key"] for r in reports],
                "A": case.class_key in picks[0], "B": case.class_key in voted, "tied": tied,
                "different_trios": len({tuple(sorted(t)) for t in picks}), "picks": picks, "voted": voted,
                "reports": [{k: r[k] for k in ("disease", "class_key", "fits", "against", "summary", "read")}
                            for r in reports]}

    failed = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(run, c) for c in sample if c.case_id not in done]
        for job in as_completed(jobs):
            try:
                row = job.result()
            except Exception as error:  # keep the other cases; a rerun does the missing ones
                failed.append(f"{type(error).__name__}: {error}")
                continue
            with log.open("a") as out:
                out.write(json.dumps(row) + "\n")
            done[row["case_id"]] = row
    if failed:
        sys.exit(f"{len(failed)} cases failed, first: {failed[0]}")
    rows = [done[c.case_id] for c in sample]
    summary = {
        "label": label, "cases": len(rows), "runs": RUNS, "listed": sum(r["listed"] for r in rows),
        "A_one_reporter": sum(r["A"] for r in rows), "B_majority": sum(r["B"] for r in rows),
        "B_vs_A": mcnemar(rows, "B", "A"),
        "cases_where_all_runs_agree": sum(r["different_trios"] == 1 for r in rows),
        "cases_with_a_tie": sum(r["tied"] for r in rows),
        "right_per_single_run": [sum(gold in r["picks"][n] for r, gold in
                                     zip(rows, (c.class_key for c in sample))) for n in range(RUNS)],
    }
    (ROOT / "results" / f"vote_{label}.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
