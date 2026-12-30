import io

from fastapi.testclient import TestClient

from casecite import health
from casecite.api import create_app


def broken():
    raise ConnectionError


def get(**failing):
    names = ("database", "embedding_model", "language_model")
    checks = {n: broken if n in failing else (lambda: None) for n in names}
    return TestClient(create_app(predictor=object(), checks=checks)).get("/api/health")


def test_all_services_up():
    assert get().status_code == 200 and get().json()["status"] == "ok"


def test_model_down_leaves_search_working():
    response = get(language_model=True)
    assert response.status_code == 200 and response.json()["status"] == "degraded"


def test_search_services_down():
    response = get(database=True)
    assert response.status_code == 503 and response.json()["services"]["database"] == "unavailable (ConnectionError)"


def test_empty_health_reply_from_the_model_server_is_fine(monkeypatch):
    monkeypatch.setattr(health, "LLM_API_KEY", "")
    monkeypatch.setattr(health.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b""))
    health.llm()
