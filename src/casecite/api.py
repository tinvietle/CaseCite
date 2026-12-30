"""HTTP API and web page.

Records typed for search are not stored, except that each agent run saves its steps under data/traces/.
Files uploaded on the Library tab are stored in the case folder. A run is sent to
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
from . import structure
from .verify import verify
from .config import LIBRARY_DIR, ROOT
from .data import FIELDS, record_text, to_case
from .library import MAX_CHARS, Library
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


class Upload(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=MAX_CHARS)


def create_app(predictor=None, generate=explainer.complete, checks=None, library=None) -> FastAPI:
    app = FastAPI(title="CaseCite", description="Supporting case evidence. Not a medical diagnosis tool.")
    predictor = predictor or Predictor()

    library = library or Library(LIBRARY_DIR)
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

    def entry(case_id: str) -> dict:
        try:
            return library.read(case_id)
        except KeyError:
            raise HTTPException(404, "no such file")

    @app.get("/api/library")
    def library_list(q: str = "", limit: int = 200):
        return library.listing(q, max(1, min(limit, 500)))

    @app.get("/api/library/{case_id}")
    def library_entry(case_id: str):
        return entry(case_id)

    @app.post("/api/library")
    def upload(file: Upload):
        try:
            return {"id": library.add(file.name, file.text)}
        except ValueError as error:
            raise HTTPException(422, str(error))

    @app.post("/api/library/{case_id}/convert")
    def convert(case_id: str):
        found = entry(case_id)
        if not found["uploaded"]:
            raise HTTPException(409, "only uploaded files can be converted")
        try:
            case = model(lambda: structure.convert(case_id, found["text"], library.labels(), generate))
        except ValueError as error:
            raise HTTPException(502, str(error))
        try:  # index first, so a case is never saved as ready while search cannot see it
            if case["predicted_disease"].get("class_key"):
                predictor.add(to_case(case))
            else:
                predictor.remove(case_id)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            raise HTTPException(503, "the embedding model is not available")
        library.save(case)
        done.clear()
        return entry(case_id)

    @app.delete("/api/library/{case_id}")
    def library_delete(case_id: str):
        entry(case_id)
        predictor.remove(case_id)
        library.delete(case_id)
        done.clear()
        return {"deleted": case_id}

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
