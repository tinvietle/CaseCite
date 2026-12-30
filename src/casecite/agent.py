"""An investigating agent: the model chooses which similar cases to read, then concludes.

The harness, not the model, guarantees the limits: at most MAX_STEPS decisions, only unread listed cases
can be opened, a final answer drawn from retrieval's five, and only real quotes.
"""
import hashlib
import json
import random
import re
import time
from itertools import combinations
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langsmith import traceable

from .data import record_text
from .explain import complete, parse, verified_findings

MAX_STEPS = 6
PREVIEW_CHARS = 110
# Sentences that state a diagnosis as fact are not allowed: this shows evidence, it does not diagnose.
CLAIMS = re.compile(r"\b(patient (has|is suffering|was diagnosed)|diagnosis is|confirm(s|ed)?|definitely|certainly)\b", re.I)

SYSTEM = """You gather evidence for a case-search tool. You do not diagnose. For one patient record you read \\
published case reports to see which candidate diseases they support.

On every turn, reply with one JSON object that calls one tool:
- read_case(case_id): read one listed case. It is about a different person.
- finish(diseases, quotes, summary): end with the 3 best-supported candidates, written as their three letters. \\
The order of the letters means nothing.

Rules:
1. Read the cases that will best tell the candidates apart. Each case can be read once.
2. Facts about the patient come only from the PATIENT RECORD, never from the cases.
3. Quotes are copied word for word from the PATIENT RECORD.
4. Never state that the patient has a disease.
5. Call finish as soon as you have read enough.
"thought" is one short sentence saying why you chose this tool."""


class State(TypedDict):
    fields: dict
    record: str
    shortlist: list
    steps: list
    call: dict
    error: str
    answer: dict


def preview(text: str) -> str:
    """The case's main complaint (or first line), so the model can choose what to open."""
    lines = dict(line.split(": ", 1) for line in text.split("\n") if ": " in line)
    short = lines.get("Chief complaint") or lines.get("History of present illness") or text
    who = lines.get("Demographics", "")
    return f"{who + ', ' if who else ''}{short}"[:PREVIEW_CHARS].replace("\n", " ")


def unread(state: State) -> list[str]:
    done = [s["args"].get("case_id") for s in state["steps"] if s["ok"]]
    return [c["case_id"] for r in state["shortlist"] for c in r["cases"] if c["case_id"] not in done]


def letters(state: State) -> dict[str, str]:
    """Letter -> disease, shuffled so the model cannot lean on retrieval's order (same record, same letters)."""
    names = [r["disease"] for r in state["shortlist"]]
    random.Random(hashlib.sha256(state["record"].encode()).digest()).shuffle(names)
    return dict(zip("ABCDE", names))


def trios(state: State) -> list[str]:
    """One value per possible set: exactly three, no repeats, nothing outside the candidates."""
    keys = list(letters(state))
    return ["".join(t) for t in combinations(keys, min(3, len(keys)))]


def schema(state: State, final: bool) -> dict:
    ids = unread(state)

    def ref(name):
        return {"$ref": f"#/$defs/{name}"}

    defs = {"thought": {"type": "string", "maxLength": 200}}

    def call(tool, **props):
        props = {"thought": ref("thought"), "tool": {"enum": [tool]}, **props}
        return {"type": "object", "properties": props, "required": list(props)}

    finish = call("finish", diseases={"enum": trios(state)},
                  quotes={"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 150}},
                  summary={"type": "string", "maxLength": 400})
    if final or not ids:
        return {**finish, "$defs": defs}
    return {"anyOf": [call("read_case", case_id={"enum": ids}), finish], "$defs": defs}


def prompt(state: State) -> str:
    cases = {r["disease"]: r["cases"] for r in state["shortlist"]}
    listed = "\n".join(f"{letter}. {name}:\n" + "\n".join(f"   {c['case_id']}: {preview(c['text'])}" for c in cases[name])
                       for letter, name in letters(state).items())
    history = "\n".join(f"{i}. {s['tool']} {s['args']} -> {s['result']}"
                        for i, s in enumerate(state["steps"], 1)) or "none yet"
    return f"""PATIENT RECORD:
{state['record']}

CANDIDATE DISEASES from a case search, in random order, each with its similar published cases:
{listed}

STEPS SO FAR:
{history}

{('LAST CALL REJECTED: ' + state['error']) if state['error'] else ''}
Choose the next tool."""


def build(predictor, generate=complete):
    decide_model = traceable(run_type="llm", name="choose_tool")(generate)

    def note(node: str, **info):
        """Report what is happening inside a node; only listeners that ask for it receive it."""
        get_stream_writer()({"type": "trace", "node": node, **info})

    def start(state: State):
        record, started = record_text(state["fields"]), time.time()
        note("start", phase="call", call="predictor.predict(record)")
        shortlist = predictor.predict(state["fields"])
        note("start", phase="return", seconds=round(time.time() - started, 2), shortlist=[
            {"disease": r["disease"], "cases": [{"id": c["case_id"], "rank": c["rank"]} for c in r["cases"]]}
            for r in shortlist])
        return {"record": record, "shortlist": shortlist, "steps": [], "error": ""}

    def decide(state: State):
        final = len(state["steps"]) >= MAX_STEPS - 1 or not unread(state)
        text, allowed, turn = prompt(state), schema(state, final), len(state["steps"]) + 1
        offered = [o["properties"]["tool"]["enum"][0] for o in allowed.get("anyOf", [allowed])]
        note("decide", phase="call", turn=turn, system=SYSTEM, letters=letters(state), prompt=text, schema=allowed, offered=offered,
             why="only finish is allowed: step limit or nothing left to read" if final else "")
        started = time.time()
        raw = decide_model(text, allowed, system=SYSTEM)
        note("decide", phase="return", turn=turn, reply=str(raw), seconds=round(time.time() - started, 2),
             tokens=getattr(raw, "usage", {}))
        return {"call": parse(raw)}

    def check(state: State):
        call, names = state["call"], [r["disease"] for r in state["shortlist"]]
        tool, error = call.get("tool"), ""
        if tool == "read_case":
            if call.get("case_id") not in unread(state):
                error = "read_case needs a listed case that has not been read"
        elif tool != "finish":
            error = "unknown tool"
        note("check", turn=len(state["steps"]) + 1, ok=not error, error=error, tool=str(tool), args=arguments(call))
        if not error:
            return {"error": ""}
        step = {"tool": str(tool), "args": arguments(call), "result": f"rejected: {error}", "ok": False,
                "thought": str(call.get("thought", ""))}
        return {"error": error, "steps": state["steps"] + [step]}

    def arguments(call: dict) -> dict:
        return {k: v for k, v in call.items() if k not in ("tool", "thought")}

    @traceable(run_type="tool", name="read_case")
    def read_case(call, state):
        for r in state["shortlist"]:
            for case in r["cases"]:
                if case["case_id"] == call["case_id"]:
                    return f"a {r['disease']} case (a different person): {case['text']}"

    def act(state: State):
        call, started = state["call"], time.time()
        note("act", phase="call", turn=len(state["steps"]) + 1, tool=call["tool"], args=arguments(call),
             call="look up that case in the shortlist and return its whole text")
        result = read_case(call, state)
        step = {"tool": call["tool"], "args": arguments(call), "result": result, "ok": True,
                "thought": str(call.get("thought", "")), "seconds": round(time.time() - started, 2)}
        note("act", phase="return", turn=len(state["steps"]) + 1, tool=call["tool"], result=result,
             seconds=step["seconds"])
        return {"steps": state["steps"] + [step]}

    def guard(state: State):
        call = state["call"] if state["call"].get("tool") == "finish" else {}
        names = [r["disease"] for r in state["shortlist"]]
        chosen = call.get("diseases")
        picked = {letters(state)[x] for x in chosen} if chosen in trios(state) else set()
        quotes, dropped = verified_findings([{"quote": q} for q in call.get("quotes", [])], state["record"])
        summary = str(call.get("summary", "")).strip()
        sentences = re.split(r"(?<=[.!?])\s+", summary)
        safe = [s for s in sentences if s and not CLAIMS.search(s)]
        note("guard", asked={**{k: call.get(k) for k in ("quotes", "summary")}, "diseases": sorted(picked)} if call else {},
             quotes_dropped=[q for q in call.get("quotes", []) if q not in [k["quote"] for k in quotes]],
             sentences_dropped=[s for s in sentences if s and CLAIMS.search(s)])
        return {"answer": {
            "diseases": [n for n in names if n in picked],  # retrieval's order: the three are not ranked
            "quotes": [q["quote"] for q in quotes], "summary": " ".join(safe),
            "removed": {"quotes": dropped, "sentences": len([s for s in sentences if s]) - len(safe)},
            "finished": bool(picked),
            "stopped": ("step limit" if len(state["steps"]) >= MAX_STEPS - 1
                        else "nothing left to read" if not unread(state) else "model chose")}}

    def after_check(state: State):
        if state["error"]:
            return "guard" if len(state["steps"]) >= MAX_STEPS else "decide"
        return "guard" if state["call"]["tool"] == "finish" else "act"

    graph = StateGraph(State)
    for name, node in (("start", start), ("decide", decide), ("check", check), ("act", act), ("guard", guard)):
        graph.add_node(name, node)
    graph.add_edge(START, "start")
    graph.add_edge("start", "decide")
    graph.add_edge("decide", "check")
    graph.add_conditional_edges("check", after_check, ["decide", "act", "guard"])
    graph.add_conditional_edges("act", lambda s: "guard" if len(s["steps"]) >= MAX_STEPS else "decide",
                                ["decide", "guard"])
    graph.add_edge("guard", END)
    return graph.compile()


def events(graph, fields: dict, trace: bool = False):
    """Yield what a viewer needs, as it happens: each step, then the answer; with trace, every exchange too."""
    shown = 0
    for mode, update in graph.stream({"fields": fields}, {"recursion_limit": 4 * MAX_STEPS + 4},
                                     stream_mode=["updates", "custom"]):
        if mode == "custom":
            if trace:
                yield update
            continue
        for change in update.values():
            steps = (change or {}).get("steps") or []
            for step in steps[shown:]:
                yield {"type": "step", **step}
            shown = max(shown, len(steps))
            if change and "answer" in change:
                yield {"type": "answer", **change["answer"]}
