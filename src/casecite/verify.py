"""A second agent picks 3 of retrieval's 5 diseases. The three are a set: none is ranked above another."""
import hashlib
import random
from itertools import combinations

from .explain import complete, parse

PROMPT = """PATIENT RECORD:
{record}

{candidates}The candidates are listed in random order. Another assistant wrote the notes; they may be wrong, so check them against the PATIENT RECORD.
"reason": two short sentences on which findings decide it.
"keep": the letters of the 3 diseases most likely for this patient. The order of the letters means nothing."""


def note(explanation: dict) -> str:
    fits = "; ".join(f["quote"] for f in explanation["findings"]) or "nothing quoted"
    return f"Fits: {fits}\\nDoes not fit: {explanation['against'] or 'nothing noted'}"


def verify(record: str, candidates: list[tuple[str, dict]], generate=complete) -> dict:
    """candidates: (disease, explanation) pairs. Returns the kept names in the order they were given."""
    if len(candidates) <= 3:
        return {"keep": [name for name, _ in candidates], "reason": ""}
    # Shuffle so the model cannot lean on retrieval's order; seeded so a record always gets the same answer.
    order = list(range(len(candidates)))
    random.Random(hashlib.sha256(record.encode()).digest()).shuffle(order)
    letters = "ABCDE"[: len(order)]
    listed = "".join(f"CANDIDATE {letter}: {candidates[i][0]}\\n{note(candidates[i][1])}\\n\\n"
                     for letter, i in zip(letters, order))
    # One value per possible trio: exactly three, no repeats, nothing outside the list.
    trios = ["".join(t) for t in combinations(letters, 3)]
    schema = {"type": "object", "required": ["reason", "keep"],
              "properties": {"reason": {"type": "string", "maxLength": 500}, "keep": {"enum": trios}}}
    answer = parse(generate(PROMPT.format(record=record, candidates=listed), schema))
    if answer.get("keep") not in trios:
        return {"keep": [], "reason": ""}  # unreadable: say so rather than fill in retrieval's picks
    chosen = sorted(order[letters.index(letter)] for letter in answer["keep"])
    return {"keep": [candidates[i][0] for i in chosen], "reason": str(answer.get("reason", "")).strip()}
