"""Start the real image with a real database, made-up cases and stand-in models, then use it.

    docker build -t casecite-app . && python tests/e2e/e2e.py     # Linux; needs ports 6399, 8001, 8002
"""
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
APP, MODELS, QDRANT = "http://127.0.0.1:8001", "http://127.0.0.1:8002", 6399
NAMES = ["casecite-e2e-app", "casecite-e2e-qdrant"]
DISEASES = {"Dengue": "fever retro-orbital pain petechiae thrombocytopenia",
            "Malaria": "fever rigors splenomegaly anaemia travel",
            "Tuberculosis": "cough night sweats weight loss cavity",
            "Leptospirosis": "fever jaundice calf pain flood water",
            "Scrub typhus": "fever eschar rash lymphadenopathy farmer"}


def write_cases(root: Path) -> None:
    """Invented records only: nothing from the real data goes into this test."""
    for split, count in (("train", 8), ("test", 1)):
        for group, words in DISEASES.items():
            folder = root / split / group
            folder.mkdir(parents=True)
            for i in range(count):
                name = f"{split}-{group.replace(' ', '')}-{i}"
                (folder / f"{name}.json").write_text(json.dumps({
                    "case_id": name, "pmcid": name, "title": f"Invented {group} case {i}",
                    "article": {"link": "https://example.org", "license": "CC BY"},
                    "predicted_disease": {"class_key": f"{group}||{group}", "specific_label_for_encoder": group,
                                          "group_disease": group},
                    "structured_fields": {"demographics": f"{20 + i}-year-old",
                                          "chief_complaint": f"{words} day {i}"},
                }))


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout


def call(path: str, body: dict | None = None) -> str:
    data = json.dumps(body).encode() if body else None
    request = urllib.request.Request(APP + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode()


def check() -> None:
    for _ in range(90):
        try:
            call("/api/examples")
            break
        except OSError:
            # stop waiting as soon as the app has given up, so its log is shown
            assert docker("inspect", "-f", "{{.State.Running}}", NAMES[0]).strip() == "true", "the app exited"
            time.sleep(2)
    health = json.loads(call("/api/health"))
    assert health["status"] == "ok", health
    assert len(json.loads(call("/api/examples"))) >= 3, "examples were not built"
    assert len(json.loads(call("/api/map"))["nodes"]) == 40, "the map was not built"
    record = {"fields": {"chief_complaint": DISEASES["Dengue"]}}
    results = json.loads(call("/api/predict", record))["results"]
    assert len(results) == 5 and results[0]["disease"] == "Dengue", [r["disease"] for r in results]
    assert "findings" in json.loads(call("/api/explain", {**record, "class_key": results[0]["class_key"]}))
    for path in ("/api/investigate", "/api/multi"):
        last = json.loads(call(path, record).strip().splitlines()[-1])
        assert last["type"] == "answer" and len(last["diseases"]) == 3, (path, last)
    logs = subprocess.run(["docker", "logs", NAMES[0]], capture_output=True, text=True)
    bad = [line for line in (logs.stdout + logs.stderr).splitlines() if "Traceback" in line or "Permission" in line]
    assert not bad, bad


def main() -> None:
    subprocess.run(["docker", "rm", "-f", *NAMES], capture_output=True)
    fake = subprocess.Popen([sys.executable, str(HERE / "fake_models.py"), "8002"])
    try:
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases"
            write_cases(cases)
            Path(folder).chmod(0o755)  # the container runs as another user
            docker("run", "-d", "--name", NAMES[1], "-p", f"127.0.0.1:{QDRANT}:6333", "qdrant/qdrant:v1.21.0")
            env = {"CASECITE_DATA_DIR": "/cases", "CASECITE_QDRANT_URL": f"http://127.0.0.1:{QDRANT}",
                   "CASECITE_OLLAMA_URL": MODELS, "CASECITE_LLM_URL": MODELS,
                   "CASECITE_HOST": "127.0.0.1", "CASECITE_PORT": "8001"}
            # no volume for /app/data: the image itself must allow the app to write there
            docker("run", "-d", "--name", NAMES[0], "--network", "host", "-v", f"{cases}:/cases:ro",
                   *[x for k, v in env.items() for x in ("-e", f"{k}={v}")], "casecite-app")
            try:
                check()
            except BaseException:
                print("--- app container log ---", flush=True)
                subprocess.run(["docker", "logs", "--tail", "40", NAMES[0]])
                raise
        print("end-to-end: passed")
    finally:
        subprocess.run(["docker", "rm", "-f", "-v", *NAMES], capture_output=True)
        fake.terminate()


if __name__ == "__main__":
    main()
