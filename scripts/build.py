"""Build everything the app needs from the case files. Safe to run again: finished parts are skipped.

    python scripts/build.py            # --force rebuilds all
"""
import json
import subprocess
import sys
import time
import urllib.request

from casecite.config import COLLECTION, DATA_DIR, DENSE_MODELS, LIBRARY_DIR, OLLAMA_URL, ROOT
from casecite.embed import CachedEncoder
from casecite.library import Library
from casecite.store import CaseStore


def wait_for(check, seconds: int = 60):
    for attempt in range(seconds):
        try:
            return check()
        except Exception:
            if attempt == seconds - 1:
                raise
            time.sleep(1)


def pull_embedding_model() -> None:
    """A new Ollama has no models yet: ask it for ours. Search cannot work without it."""
    name = DENSE_MODELS["qwen"]["name"]

    def installed():
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as response:
            return [m["name"] for m in json.load(response)["models"]]

    if name not in wait_for(installed):
        print(f"model: pulling {name}...", flush=True)
        body = json.dumps({"model": name, "stream": False}).encode()
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/pull", body, timeout=3600) as response:
            if json.load(response).get("status") != "success":
                sys.exit("model: pull failed")


def main() -> None:
    force = "--force" in sys.argv
    avg_len = json.loads((ROOT / "results" / "train_cv.json").read_text())["avg_len"]  # as tuned
    library = Library(LIBRARY_DIR)
    if seeded := library.seed(DATA_DIR):
        print(f"library: filled with {seeded} train cases from {DATA_DIR}")
    cases = library.indexable()
    store = CaseStore("qwen", avg_len, collection=COLLECTION)
    store.dense = CachedEncoder(store.dense, DENSE_MODELS["qwen"]["name"], ROOT / "data" / "vectors.sqlite")
    wait_for(store.client.get_collections)
    pull_embedding_model()
    have = store.client.count(store.collection).count if store.client.collection_exists(store.collection) else 0
    if have == len(cases) and store.client.collection_exists(store.collection) and not force:
        print(f"index: up to date ({have} cases)")
    else:
        print(f"index: building {len(cases)} cases...", flush=True)
        store.index(cases)
        print("index: done")
    for name, script in (("examples", "make_examples.py"), ("map", "make_map.py")):
        if (ROOT / "data" / f"{name}.json").exists() and not force:
            print(f"{name}: up to date")
            continue
        failed = subprocess.run([sys.executable, str(ROOT / "scripts" / script)]).returncode
        if failed and name != "map":
            sys.exit(f"{name}: failed")
        print(f"{name}: {'failed, the map tab will be empty (see above)' if failed else 'done'}")


if __name__ == "__main__":
    main()
