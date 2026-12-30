"""Run the investigating agent on 10 train cases (own paper hidden): how it behaves and what it picks."""
import json
import random
import statistics
import sys
import time
from collections import Counter

from casecite import agent
from casecite.config import ROOT
from casecite.data import load_split, record_text
from casecite.evaluate import DEPTH
from casecite.explain import complete, complete_ollama
from casecite.service import Predictor, candidates

N, SEED = 10, 0
# No argument: the app's llama serve model. An Ollama model name (e.g. gemma4:e2b): that model instead.
MODEL = sys.argv[1] if len(sys.argv) > 1 else ""
TAG = "_" + MODEL.replace(":", "-") if MODEL else ""
CALLS: list[float] = []


def generate(prompt: str, schema: dict, system: str = "") -> str:
    started = time.time()
    out = (complete_ollama(prompt, schema, model=MODEL, system=system) if MODEL
           else complete(prompt, schema, system=system))
    CALLS.append(time.time() - started)
    print(f"call {len(CALLS)}: {CALLS[-1]:.1f}s", flush=True)
    return out


class HidePaper(Predictor):
    """The app's predictor, but never returning cases from the query's own paper."""
    pmcid = ""

    def __init__(self):
        super().__init__()
        self._search = lambda text: self.store.search(text, DEPTH, exclude_pmcid=self.pmcid)

    def cases_of(self, key):
        return [c for c in super().cases_of(key) if c["pmcid"] != self.pmcid]


def main() -> None:
    train, predictor = load_split("train"), HidePaper()
    graph = agent.build(predictor, generate)
    rng = random.Random(SEED)  # the same 10 cases as the verifier check
    sample = [rng.choice([c for c in train if c.group == g]) for g in rng.sample(sorted({c.group for c in train}), N)]
    raw = {p.stem: json.loads(p.read_text())["structured_fields"]
           for p in (ROOT.parent / "split_rag_v5" / "train").glob("*/*.json")}
    rows = []
    for case in sample:
        predictor.pmcid = case.pmcid
        fields = {k: v if isinstance(v, str) else "; ".join(v) for k, v in raw[case.case_id].items() if v}
        assert record_text(fields) == case.text
        top = candidates(predictor._search(case.text), predictor.params)
        started = time.time()
        events = list(agent.events(graph, fields))
        steps, answer = events[:-1], events[-1]
        gold = next((r["disease"] for r in top if r["class_key"] == case.class_key), None)
        rows.append({
            "disease": case.disease, "in5": gold is not None,
            "retrieval3": case.class_key in [r["class_key"] for r in top[:3]],
            "agent": gold in answer["diseases"], "stopped": answer["stopped"], "picked": answer["diseases"], "finished": answer["finished"],
            "tools": [s["tool"] for s in steps if s["ok"]], "rejected": sum(not s["ok"] for s in steps),
            "removed": answer["removed"], "seconds": round(time.time() - started, 1),
            "steps": steps, "summary": answer["summary"],
        })
        print({k: v for k, v in rows[-1].items() if k not in ("steps", "summary")}, flush=True)
    summary = {
        "cases": N, **{k: sum(r[k] for r in rows) for k in ("in5", "retrieval3", "agent", "finished")},
        "stopped": dict(Counter(r["stopped"] for r in rows)),
        "tool_calls": sum(len(r["steps"]) for r in rows),
        "picks_per_case": round(statistics.mean(len(r["picked"]) for r in rows), 1),
        "accepted_tool_calls": dict(Counter(t for r in rows for t in r["tools"])),
        "rejected_calls": sum(r["rejected"] for r in rows),
        "quotes_removed": sum(r["removed"]["quotes"] for r in rows),
        "sentences_removed": sum(r["removed"]["sentences"] for r in rows),
        "median_seconds": statistics.median(r["seconds"] for r in rows),
        "model": MODEL or "llama serve default", "model_calls": len(CALLS),
        "median_call_seconds": round(statistics.median(CALLS), 1), "slowest_call_seconds": round(max(CALLS), 1),
    }
    (ROOT / "results" / f"agent_loop_train10{TAG}.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "data" / f"agent_loop_train10_runs{TAG}.json").write_text(json.dumps(rows, indent=1))
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
