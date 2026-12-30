"""HTTP API and web page.

Records are not stored, except that each agent run saves its steps under data/traces/. A run is sent to
LangSmith only when tracing is switched on AND the record is one of the published examples.
"""
import json
import queue
import threading
import time
import uuid
import urllib.error
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langsmith import tracing_context
from pydantic import BaseModel, Field, model_validator

from . import agent, multi
from . import explain as explainer
from . import health
from .verify import verify
from .config import ROOT
from .data import FIELDS, record_text
from .service import Predictor

STATIC = Path(__file__).parent / "static"
EXAMPLES = ROOT / "data" / "examples.json"
TRACES = ROOT / "data" / "traces"
MAP = ROOT / "data" / "map.json"


def is_published_example(fields: dict) -> bool:
    examples = json.loads(EXAMPLES.read_text()) if EXAMPLES.exists() else []
    return any(record_text(e["fields"]) == record_text(fields) for e in examples)


class Record(BaseModel):
    fields: dict[str, str]

    @model_validator(mode="after")
    def check(self):
        self.fields = {k: v.strip() for k, v in self.fields.items() if k in FIELDS and v.strip()}
        size = sum(map(len, self.fields.values()))
        if not 20 <= size <= 8000:
            raise ValueError("the record must hold between 20 and 8000 characters")
        return self


class ExplainRequest(Record):
    class_key: str = Field(max_length=300)


def create_app(predictor=None, generate=explainer.complete, checks=None) -> FastAPI:
    app = FastAPI(title="CaseCite", description="Supporting case evidence. Not a medical diagnosis tool.")
    predictor = predictor or Predictor()

    checks = checks or {"database": lambda: health.database(predictor.store),
                        "embedding_model": health.embedder, "language_model": health.llm}

    @app.get("/api/health")
    def check_health():
        result = health.report(checks)
        return JSONResponse(result, status_code=503 if result["status"] == "down" else 200)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/examples")
    def examples():
        return json.loads(EXAMPLES.read_text()) if EXAMPLES.exists() else []

    def search(fields: dict) -> list[dict]:
        try:
            return predictor.predict(fields)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            raise HTTPException(503, "the embedding model is not available")

    @app.get("/api/map")
    def embedding_map():
        if not MAP.exists():
            raise HTTPException(404, "run scripts/make_map.py first")
        return FileResponse(MAP, media_type="application/json")

    @app.post("/api/locate")
    def locate(record: Record):
        try:
            return {"nearest": predictor.nearest(record.fields)}
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            raise HTTPException(503, "the embedding model is not available")

    @app.post("/api/predict")
    def predict(record: Record):
        return {"results": search(record.fields)}

    done: dict[tuple[str, str], dict] = {}  # explanations, in memory only, so the verifier reuses them

    def explanation(record: str, result: dict) -> dict:
        key = (record, result["class_key"])
        if key not in done:
            answer = explainer.explain(record, result["disease"], [c["text"] for c in result["cases"]], generate)
            if not answer["findings"]:
                return answer  # not kept, so asking again retries
            if len(done) >= 160:
                done.pop(next(iter(done)))
            done[key] = answer
        return done[key]

    def model(call):
        try:
            return call()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            raise HTTPException(503, "the explanation model is not running")

    @app.post("/api/explain")
    def explain(request: ExplainRequest):
        # The disease and its cases come from our own ranking, never from the client.
        match = next((r for r in search(request.fields) if r["class_key"] == request.class_key), None)
        if match is None:
            raise HTTPException(404, "that disease is not in the top 5 for this record")
        return model(lambda: explanation(record_text(request.fields), match))

    @app.post("/api/verify")
    def second_opinion(request: Record):
        results, text = search(request.fields), record_text(request.fields)
        names = {r["disease"]: r["class_key"] for r in results}
        answer = model(lambda: verify(text, [(r["disease"], explanation(text, r)) for r in results], generate))
        return {"keep": [names[n] for n in answer["keep"]], "reason": answer["reason"]}

    investigator = agent.build(predictor, generate)

    team = multi.build(predictor, generate)

    def run_agent(source, fields: dict, out: queue.Queue):
        run = {"id": uuid.uuid4().hex[:12], "record": record_text(fields), "events": [], "started": time.time()}
        try:
            # tracing_context(enabled=False) keeps a typed record off LangSmith even when tracing is on.
            with tracing_context(enabled=None if is_published_example(fields) else False):
                for event in source(fields):
                    run["events"].append(event)
                    out.put(event)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            out.put({"type": "error", "detail": "a model is not running"})
        except Exception:
            out.put({"type": "error", "detail": "the agent run failed"})
            raise
        finally:
            run["seconds"] = round(time.time() - run.pop("started"), 1)
            TRACES.mkdir(parents=True, exist_ok=True)
            (TRACES / f"{run['id']}.json").write_text(json.dumps(run, indent=1))
            out.put(None)

    def stream(source, fields: dict):
        out: queue.Queue = queue.Queue()
        threading.Thread(target=run_agent, args=(source, fields, out), daemon=True).start()
        return StreamingResponse((json.dumps(e) + "\n" for e in iter(out.get, None)),
                                 media_type="application/x-ndjson")

    @app.post("/api/investigate")
    def investigate(record: Record):
        return stream(lambda fields: agent.events(investigator, fields, trace=True), record.fields)

    @app.post("/api/multi")
    def multi_agent(record: Record):
        return stream(lambda fields: multi.events(team, fields), record.fields)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
