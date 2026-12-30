"""Ask a small model why the record fits a disease that retrieval already chose.

The model cannot add or reorder diseases. A finding is kept only if its quote really is in the record.
"""
import json
import re
import time
import urllib.request

from .config import LLM_API_KEY, LLM_MODEL, LLM_URL, OLLAMA_URL

SCHEMA = {
    "type": "object", "required": ["findings", "against"],
    "properties": {"findings": {"type": "array", "maxItems": 3, "items": {
        "type": "object", "required": ["quote", "reason"],
        "properties": {"quote": {"type": "string", "maxLength": 200},
                       "reason": {"type": "string", "maxLength": 200}}}},
        "against": {"type": "string", "maxLength": 250}},
}
CASE_CHARS = 1200  # per retrieved case, so the prompt fits a 4096-token context

PROMPT = """{cases}=== THE PATIENT (the only person you are assessing) ===
{record}
=== END OF THE PATIENT ===

A search system suggested this disease for THE PATIENT: {disease}
Any SIMILAR CASE above is a different, published person. Never state their history or findings as THE PATIENT's.
"findings": up to 3 findings of THE PATIENT that fit this disease. "quote" is copied exactly from THE PATIENT's record (a short phrase, without the field name), "reason" is one short sentence.
"against": one short sentence on what in THE PATIENT's record does not fit or is missing."""


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verified_findings(findings: list[dict], record: str) -> tuple[list[dict], int]:
    """Return findings whose quote occurs in the record, and how many were dropped."""
    haystack, seen, kept = normalise(record), set(), []
    for finding in findings:
        quote = str(finding.get("quote", "")).strip().strip("\"'“”").rstrip(".;, ")
        key = normalise(quote)
        if len(key) >= 6 and key in haystack and key not in seen:
            seen.add(key)
            kept.append({"quote": quote, "reason": str(finding.get("reason", "")).strip()})
    return kept, len(findings) - len(kept)


class Reply(str):
    """The model's text, carrying its token counts for the agent's trace."""
    usage: dict = {}


def messages(prompt: str, system: str) -> list[dict]:
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]


def send(request: urllib.request.Request, attempts: int = 3) -> dict:
    """One model call. A dropped connection is tried again; errors and timeouts are not."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.load(response)
        except ConnectionError as error:  # includes "remote end closed connection without response"
            if attempt == attempts - 1:
                raise
            print(f"model connection dropped ({type(error).__name__}), trying again", flush=True)
            time.sleep(1 + attempt)


def complete(prompt: str, schema: dict = SCHEMA, url: str = LLM_URL, system: str = "",
             max_tokens: int = 1000) -> str:
    payload = {
        "messages": messages(prompt, system), "temperature": 0.1, "max_tokens": max_tokens,
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
    }
    headers = {"Content-Type": "application/json"}
    if LLM_MODEL:
        payload["model"] = LLM_MODEL
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}  # a llama serve extension
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(payload).encode(), headers)
    answer = send(request)
    reply = Reply(answer["choices"][0]["message"]["content"])
    reply.usage = {k: v for k, v in answer.get("usage", {}).items() if k in ("prompt_tokens", "completion_tokens")}
    return reply


def complete_ollama(prompt: str, schema: dict = SCHEMA, model: str = "gemma4:e2b", url: str = OLLAMA_URL,
                    system: str = "") -> str:
    """The same call through Ollama's own API, which lets us turn thinking off and keep the context small."""
    body = json.dumps({
        "model": model, "messages": messages(prompt, system), "stream": False, "think": False,
        "format": schema, "options": {"temperature": 0.1, "num_predict": 500, "num_ctx": 4096},
    }).encode()
    request = urllib.request.Request(f"{url}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["message"]["content"]


def parse(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def explain(record: str, disease: str, cases: list[str], generate=complete) -> dict:
    shown = "".join(f"SIMILAR CASE {i}:\n{text[:CASE_CHARS]}\n\n" for i, text in enumerate(cases, 1))
    answer = parse(generate(PROMPT.format(record=record, disease=disease, cases=shown), SCHEMA))
    findings = answer.get("findings")
    findings = [f for f in findings if isinstance(f, dict)] if isinstance(findings, list) else []
    kept, dropped = verified_findings(findings, record)  # quotes must come from the patient, not a case
    return {"findings": kept, "dropped": dropped, "against": str(answer.get("against", "")).strip()}
