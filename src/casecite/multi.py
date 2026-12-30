"""Several agents: one specialist per candidate disease reads its cases and reports; a reporter picks three.

Each specialist sees only the patient record and its own disease's cases. The reporter sees the record and
the five reports, not the cases. Code, not the models, limits the turns, checks quotes and forces exactly three.
"""
import hashlib
import operator
import random
import re
import string
import time
from itertools import combinations
from typing import Annotated, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from langsmith import traceable

from .agent import CLAIMS, preview
from .config import PARALLEL
from .data import record_text
from .explain import complete, parse, verified_findings

MAX_TURNS = 4  # up to three reads, then finish

SPECIALIST = """You gather evidence for a case-search tool. You do not diagnose. You are given one patient record and \
one candidate disease. Read published case(s) of that disease to understand its typical features, then report how well \
it fits the patient so a reporter can compare it with other candidates.

On every turn, reply with one JSON object that calls one tool:
- read_case(case_id): read one published case of your disease. It is about a different person.
- finish(fits, against, summary): report on your candidate.

Rules:
1. Call read_case(case_id) at least once before calling finish(). Use the published case(s) only to learn what findings typically define your disease.
2. Facts about the patient come ONLY from the PATIENT RECORD, never from the published cases.
3. "fits": up to 3 short quotes copied word for word from the PATIENT RECORD that best support your disease (prefer specific, distinguishing findings over common ones like fever).
4. "against": up to 3 concise points on what in the PATIENT RECORD contradicts your disease or what key expected finding (from the published case) is missing.
5. "summary": two sentences on how well the disease fits—one on the strongest match, one on the main gap or contradiction.
6. Never state that the patient has a disease.
"thought" is one short sentence saying why you chose this tool."""

REPORTER = """You compare reports for a case-search tool. You do not diagnose. Several assistants each studied one \
candidate disease for the same patient. Their reports may be wrong or padded, so check them against the PATIENT RECORD.

The candidates are not ranked. Their letters and the order they appear in say nothing about which is more likely, \
so judge each one only by how well it fits the PATIENT RECORD.

Do NOT count the number of items in "fits" or "against". One specific, distinguishing match outweighs several generic \
symptoms (like fever, pain, or fatigue), and one clear contradiction can rule a candidate out.

Reply with one JSON object:
- "reason": two short sentences naming the specific patient findings that separate the best matches from the rest
- "keep": the letters of the three candidates that fit the patient record best. The order of the letters means nothing."""


class State(TypedDict):
    fields: dict
    record: str
    shortlist: list
    reports: Annotated[list, operator.add]
    answer: dict


def safe(text) -> str:
    """Drop sentences that state a diagnosis as fact."""
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", str(text or "").strip()) if s and not CLAIMS.search(s))


def specialist_schema(unread: list[str], must_read: bool = False) -> dict:
    def call(tool, **props):
        props = {"thought": {"type": "string", "maxLength": 200}, "tool": {"enum": [tool]}, **props}
        return {"type": "object", "properties": props, "required": list(props)}

    finish = call("finish", fits={"type": "array", "maxItems": 3, "items": {"type": "string", "maxLength": 150}},
                  against={"type": "string", "maxLength": 900}, summary={"type": "string", "maxLength": 700})
    if not unread:
        return finish
    read_case = call("read_case", case_id={"enum": unread})
    return read_case if must_read else {"anyOf": [read_case, finish]}


def specialist_prompt(record: str, disease: str, cases: list[dict], read: list[dict]) -> str:
    listed = "\n".join(f"  {c['case_id']}: {preview(c['text'])}" for c in cases)
    opened = "\n\n".join(f"CASE {c['case_id']} (a different person):\n{c['text']}" for c in read) or "none yet"
    return f"""PATIENT RECORD:
{record}

YOUR CANDIDATE DISEASE: {disease}
Published cases of it:
{listed}

CASES YOU HAVE READ:
{opened}

Choose the next tool."""


def reporter_prompt(record: str, lettered: dict[str, dict]) -> str:
    blocks = "\n\n".join(
        f"CANDIDATE {letter}: {r['disease']}\nFits: {'; '.join(r['fits']) or 'nothing quoted'}\n"
        f"Does not fit: {r['against'] or 'nothing noted'}\nSummary: {r['summary'] or 'none'}"
        for letter, r in lettered.items())
    return f"PATIENT RECORD:\n{record}\n\n{blocks}\n\nThe candidates are not ranked; they are listed in random order."


def reporter_inputs(record: str, reports: list[dict], salt: str = "", shift: int = 0) -> tuple[str, dict, dict]:
    """The reporter's prompt, its schema, and which report each letter stands for.

    Reports are shuffled so the reporter cannot lean on retrieval's order. The same record and salt give the
    same letters; another salt gives another order. "shift" rotates that order, so that over one full turn every
    candidate has each letter once.
    """
    order = list(reports)
    random.Random(hashlib.sha256((salt + record).encode()).digest()).shuffle(order)
    order = order[shift:] + order[:shift]
    lettered = dict(zip(string.ascii_uppercase, order))
    trios = ["".join(t) for t in combinations(lettered, min(3, len(lettered)))]
    schema = {"type": "object", "required": ["reason", "keep"],
              "properties": {"reason": {"type": "string", "maxLength": 600}, "keep": {"enum": trios}}}
    return reporter_prompt(record, lettered), schema, lettered


def build(predictor, generate=complete):
    ask = traceable(run_type="llm", name="ask_model")(generate)

    def note(agent, **info):
        get_stream_writer()({"type": "multi", "agent": agent, **info})

    def exchange(agent, turn: int, system: str, prompt: str, schema: dict) -> dict:
        note(agent, phase="call", turn=turn, system=system, prompt=prompt)
        started = time.time()
        raw = ask(prompt, schema, system=system)
        note(agent, phase="reply", turn=turn, reply=str(raw), seconds=round(time.time() - started, 2),
             tokens=getattr(raw, "usage", {}))
        return parse(raw)

    def search(state: State):
        record = record_text(state["fields"])
        shortlist = predictor.predict(state["fields"])
        note("search", candidates=[{"disease": r["disease"], "cases": [c["case_id"] for c in r["cases"]]}
                                   for r in shortlist])
        return {"record": record, "shortlist": shortlist}

    def fan_out(state: State):
        return [Send("specialist", {"index": i, "record": state["record"], "candidate": r})
                for i, r in enumerate(state["shortlist"])]

    def specialist(task: dict):
        i, record, candidate = task["index"], task["record"], task["candidate"]
        cases, read, call = candidate["cases"], [], {}
        for turn in range(1, MAX_TURNS + 1):
            unread = [c["case_id"] for c in cases if c not in read] if turn < MAX_TURNS else []
            call = exchange(i, turn, SPECIALIST, specialist_prompt(record, candidate["disease"], cases, read),
                            specialist_schema(unread, must_read=not read))
            if call.get("tool") == "read_case" and call.get("case_id") in unread:
                case = next(c for c in cases if c["case_id"] == call["case_id"])
                read.append(case)
                note(i, phase="read", turn=turn, case_id=case["case_id"], text=case["text"])
            elif call.get("tool") == "finish" and (read or not cases):
                break
            else:
                note(i, phase="rejected", turn=turn, error="not an unread case, or a finish before reading one")
        finished = call.get("tool") == "finish" and bool(read or not cases)
        quotes, dropped = verified_findings([{"quote": q} for q in call.get("fits", [])] if finished else [], record)
        report = {"index": i, "disease": candidate["disease"], "class_key": candidate["class_key"],
                  "fits": [q["quote"] for q in quotes], "quotes_dropped": dropped,
                  "against": safe(call.get("against")) if finished else "",
                  "summary": safe(call.get("summary")) if finished else "",
                  "read": [c["case_id"] for c in read], "finished": finished}
        note(i, phase="report", **{k: v for k, v in report.items() if k != "index"})
        return {"reports": [report]}

    def reporter(state: State):
        reports = sorted(state["reports"], key=lambda r: r["index"])
        prompt, schema, lettered = reporter_inputs(state["record"], reports)
        call = exchange("reporter", 1, REPORTER, prompt, schema)
        trios = schema["properties"]["keep"]["enum"]
        keep = [lettered[x]["index"] for x in call["keep"]] if call.get("keep") in trios else []
        return {"answer": {"diseases": [r["disease"] for r in reports if r["index"] in keep],  # not ranked
                           "class_keys": [r["class_key"] for r in reports if r["index"] in keep],
                           "reason": safe(call.get("reason")) if keep else ""}}

    graph = StateGraph(State)
    graph.add_node("search", search)
    graph.add_node("specialist", specialist)
    graph.add_node("reporter", reporter)
    graph.add_edge(START, "search")
    graph.add_conditional_edges("search", fan_out, ["specialist"])
    graph.add_edge("specialist", "reporter")
    graph.add_edge("reporter", END)
    return graph.compile()


def events(graph, fields: dict):
    """Yield every exchange as it happens, then the reporter's answer."""
    for mode, update in graph.stream({"fields": fields, "reports": []}, {"max_concurrency": PARALLEL},
                                     stream_mode=["updates", "custom"]):
        if mode == "custom":
            yield update
        elif "reporter" in update:
            yield {"type": "answer", **update["reporter"]["answer"]}
