"""Run the multi-agent team on 10 train cases (own paper hidden): what the specialists do and what the reporter picks."""
import json
import random
import statistics
import time

from casecite import multi
from casecite.config import ROOT
from casecite.data import load_split
from casecite.evaluate import DEPTH
from casecite.service import Predictor, candidates


class HidePaper(Predictor):
    pmcid = ""

    def __init__(self):
        super().__init__()
        self._search = lambda text: self.store.search(text, DEPTH, exclude_pmcid=self.pmcid)


def main() -> None:
    train, predictor = load_split("train"), HidePaper()
    graph = multi.build(predictor)
    rng = random.Random(0)  # the same 10 cases as the single-agent checks
    sample = [rng.choice([c for c in train if c.group == g]) for g in rng.sample(sorted({c.group for c in train}), 10)]
    raw = {p.stem: json.loads(p.read_text())["structured_fields"]
           for p in (ROOT.parent / "split_rag_v5" / "train").glob("*/*.json")}
    rows = []
    for case in sample:
        predictor.pmcid, started = case.pmcid, time.time()
        fields = {k: v if isinstance(v, str) else "; ".join(v) for k, v in raw[case.case_id].items() if v}
        events = list(multi.events(graph, fields))
        top = candidates(predictor._search(case.text), predictor.params)
        reports = [e for e in events if e.get("phase") == "report"]
        answer = events[-1]
        rows.append({
            "disease": case.disease, "in5": case.class_key in [r["class_key"] for r in top],
            "retrieval3": case.class_key in [r["class_key"] for r in top[:3]],
            "team": case.class_key in answer["class_keys"], "picked": answer["diseases"],
            "reports": sum(r["finished"] for r in reports), "cases_read": sum(len(r["read"]) for r in reports),
            "quotes_kept": sum(len(r["fits"]) for r in reports), "quotes_removed": sum(r["quotes_dropped"] for r in reports),
            "rejected": sum(e.get("phase") == "rejected" for e in events), "seconds": round(time.time() - started, 1),
        })
        print(rows[-1], flush=True)
    summary = {"cases": len(rows), **{k: sum(r[k] for r in rows) for k in
               ("in5", "retrieval3", "team", "reports", "cases_read", "quotes_kept", "quotes_removed", "rejected")},
               "median_seconds": statistics.median(r["seconds"] for r in rows)}
    (ROOT / "results" / "multi_train10.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
