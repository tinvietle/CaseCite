"""The reporter with every candidate in every position once (majority of the turns), old and new prompt wording.

    python scripts/eval_rotate.py vllm
Uses the specialist reports saved by eval_vote.py, so only the reporter is called again.
The saved results used the reporter prompt of 2026-12-30; it has been rewritten since, so a rerun is a new experiment.
"""
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from casecite import multi
from casecite.config import ROOT
from casecite.data import load_split, record_text
from casecite.explain import complete, parse

from eval_compare import mcnemar
from eval_vote import majority

# The wording before "the candidates are not ranked" was added.
NOT_RANKED = multi.REPORTER[multi.REPORTER.index("The candidates are not ranked."):multi.REPORTER.index("Reply with")]
PROMPTS = {"old": (multi.REPORTER.replace(NOT_RANKED, ""), ("are not ranked; they are listed", "are listed")),
           "new": (multi.REPORTER, ("", ""))}


def main() -> None:
    label = sys.argv[1]
    saved = [json.loads(line) for line in (ROOT / "data" / "vote_vllm_vote5.jsonl").read_text().splitlines()]
    gold = {c.case_id: c.class_key for c in load_split("train")}
    raw = {p.stem: json.loads(p.read_text())["structured_fields"]
           for p in (ROOT.parent / "split_rag_v5" / "train").glob("*/*.json")}

    def ask(job):
        row, prompt_name, shift = job
        system, (find, put) = PROMPTS[prompt_name]
        record = record_text({k: v if isinstance(v, str) else "; ".join(v) for k, v in raw[row["case_id"]].items() if v})
        prompt, schema, lettered = multi.reporter_inputs(record, row["reports"], shift=shift)
        call = parse(complete(prompt.replace(find, put) if find else prompt, schema, system=system))
        keep = call.get("keep") if call.get("keep") in schema["properties"]["keep"]["enum"] else ""
        return [lettered[x]["class_key"] for x in keep], {x: x in keep for x in lettered}

    jobs = [(row, name, shift) for row in saved for name in PROMPTS for shift in range(len(row["reports"]))]
    with ThreadPoolExecutor(32) as pool:
        replies = dict(zip([(r["case_id"], n, s) for r, n, s in jobs], pool.map(ask, jobs)))

    rows, letters = [], {name: collections.Counter() for name in PROMPTS}
    for row in saved:
        case, out = row["case_id"], {"case_id": row["case_id"]}
        for name in PROMPTS:
            turns = [replies[case, name, s] for s in range(len(row["reports"]))]
            voted, tied = majority([picks for picks, _ in turns], case)
            for _, by_letter in turns:
                letters[name].update(by_letter)  # counts True as 1
            out |= {f"{name}_single": gold[case] in turns[0][0], f"{name}_rotated": gold[case] in voted,
                    f"{name}_tied": tied, f"{name}_turns": [gold[case] in picks for picks, _ in turns]}
        rows.append(out)
    total = lambda key: sum(r[key] for r in rows)
    summary = {"label": label, "cases": len(rows), "calls": len(jobs)}
    for name in PROMPTS:
        summary[name] = {
            "one_call": total(f"{name}_single"), "rotated_majority": total(f"{name}_rotated"),
            "each_turn": [sum(t) for t in zip(*(r[f"{name}_turns"] for r in rows))],
            "cases_with_a_tie": total(f"{name}_tied"),
            "picked_by_letter": {x: round(n / (len(jobs) / len(PROMPTS)), 2) for x, n in sorted(letters[name].items())},
            "rotated_vs_one_call": mcnemar(rows, f"{name}_rotated", f"{name}_single"),
        }
    summary["rotated_new_vs_old"] = mcnemar(rows, "new_rotated", "old_rotated")
    (ROOT / "results" / f"rotate_{label}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
