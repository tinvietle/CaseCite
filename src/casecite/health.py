"""Whether each service the app needs is answering. Search needs the first two; explanations need the third."""
import json
import urllib.request

from .config import DENSE_MODELS, LLM_API_KEY, LLM_URL, OLLAMA_URL


def fetch(url: str, headers: dict | None = None) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=5) as response:
        return json.load(response)


def database(store) -> None:
    if not store.client.count(store.collection).count:
        raise RuntimeError("the index is empty")


def embedder() -> None:
    wanted = DENSE_MODELS["qwen"]["name"]
    if wanted not in [m["name"] for m in fetch(f"{OLLAMA_URL}/api/tags")["models"]]:
        raise RuntimeError("the model is not pulled")


def llm() -> None:
    if LLM_API_KEY:  # hosted services have no /health
        fetch(f"{LLM_URL}/v1/models", {"Authorization": f"Bearer {LLM_API_KEY}"})
    else:
        with urllib.request.urlopen(f"{LLM_URL}/health", timeout=5):  # llama serve sends JSON, vLLM nothing
            pass


def report(checks: dict) -> dict:
    """Run each check. "down" means search cannot work; "degraded" means only the model features cannot."""
    services = {}
    for name, check in checks.items():
        try:
            check()
            services[name] = "ok"
        except Exception as error:  # any failure is the answer here; only its type is reported
            services[name] = f"unavailable ({type(error).__name__})"
    failed = {name for name, state in services.items() if state != "ok"}
    status = "down" if failed & {"database", "embedding_model"} else "degraded" if failed else "ok"
    return {"status": status, "services": services}
