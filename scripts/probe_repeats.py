"""Why does the 0.8B agent repeat calls and never finish? Record token use, then replay the failing prompts."""
import copy
import json
import random
import urllib.request

from casecite import agent
from casecite.config import LLM_URL, ROOT
from casecite.data import load_split
from casecite.evaluate import DEPTH
from casecite.explain import messages, parse
from casecite.service import Predictor

LOG: list[dict] = []


def ask(prompt: str, schema: dict, max_tokens: int = 500, temperature: float = 0.1, system: str = "") -> dict:
    body = json.dumps({
        "messages": messages(prompt, system), "temperature": temperature, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
    }).encode()
    request = urllib.request.Request(f"{LLM_URL}/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        out = json.load(response)
    return {"text": out["choices"][0]["message"]["content"], "stop": out["choices"][0]["finish_reason"],
            **{k: out["usage"][k] for k in ("prompt_tokens", "completion_tokens")}}


def generate(prompt: str, schema: dict, system: str = "") -> str:
    out = ask(prompt, schema, system=system)
    LOG.append({"prompt": prompt, "schema": schema, **out})
    return out["text"]


class HidePaper(Predictor):
    pmcid = ""

    def __init__(self):
        super().__init__()
        self._search = lambda text: self.store.search(text, DEPTH, exclude_pmcid=self.pmcid)

    def cases_of(self, key):
        return [c for c in super().cases_of(key) if c["pmcid"] != self.pmcid]


def signature(call: dict) -> tuple:
    return call.get("tool"), json.dumps({k: v for k, v in call.items() if k not in ("tool", "thought")}, sort_keys=True)


def main() -> None:
    train, predictor = load_split("train"), HidePaper()
    graph = agent.build(predictor, generate)
    rng = random.Random(0)  # the same 10 cases as before
    sample = [rng.choice([c for c in train if c.group == g]) for g in rng.sample(sorted({c.group for c in train}), 10)]
    raw = {p.stem: json.loads(p.read_text())["structured_fields"]
           for p in (ROOT.parent / "split_rag_v5" / "train").glob("*/*.json")}
    repeats = []  # (prompt, schema, calls already accepted) at each decision where the model repeated itself
    for case in sample:
        predictor.pmcid, start = case.pmcid, len(LOG)
        list(agent.events(graph, {k: v if isinstance(v, str) else "; ".join(v) for k, v in raw[case.case_id].items() if v}))
        seen = []
        for entry in LOG[start:]:
            call = parse(entry["text"])
            if signature(call) in seen:
                repeats.append((entry["prompt"], entry["schema"], list(seen)))
            else:
                seen.append(signature(call))
    print(f"calls: {len(LOG)}; stopped by the output limit: {sum(e['stop'] != 'stop' for e in LOG)}; "
          f"most output tokens: {max(e['completion_tokens'] for e in LOG)} of 500; "
          f"largest prompt: {max(e['prompt_tokens'] for e in LOG)} of 4096; repeats: {len(repeats)}")

    def finish_first(schema, seen):
        if "anyOf" not in schema:
            return schema
        return {"anyOf": schema["anyOf"][::-1]}

    def without_repeated(schema, seen):
        if "anyOf" not in schema:
            return schema
        used = {tool for tool, _ in seen}
        keep = [s for s in schema["anyOf"] if s["properties"]["tool"]["enum"][0] not in used - {"finish"}]
        return {"anyOf": keep}

    same = lambda prompt: prompt
    hint = lambda prompt: prompt + "\nIf you already have enough evidence, or cannot think of a new call, choose finish now."
    variants = {
        "unchanged": (same, None, {}),
        "output limit 2000": (same, None, {"max_tokens": 2000}),
        "temperature 0.8": (same, None, {"temperature": 0.8}),
        "prompt says to finish": (hint, None, {}),
        "finish listed first": (same, finish_first, {}),
        "used tools removed": (same, without_repeated, {}),
        "unchanged, again": (same, None, {}),
        "output limit 2000, again": (same, None, {"max_tokens": 2000}),
    }
    table = {}
    for name, (edit, change, options) in variants.items():
        counts = {"repeat": 0, "new tool call": 0, "finish": 0, "unreadable": 0}
        for prompt, schema, seen in repeats:
            call = parse(ask(edit(prompt), change(copy.deepcopy(schema), seen) if change else schema,
                             system=agent.SYSTEM, **options)["text"])
            kind = ("unreadable" if not call.get("tool") else "finish" if call["tool"] == "finish"
                    else "repeat" if signature(call) in seen else "new tool call")
            counts[kind] += 1
        table[name] = counts
        print(name, counts, flush=True)
    (ROOT / "results" / "agent_repeats_probe.json").write_text(json.dumps(
        {"calls": len(LOG), "repeats": len(repeats), "max_completion": max(e["completion_tokens"] for e in LOG),
         "max_prompt": max(e["prompt_tokens"] for e in LOG), "variants": table}, indent=1))
    (ROOT / "data" / "agent_probe_calls.json").write_text(json.dumps(LOG, indent=1))


if __name__ == "__main__":
    main()
