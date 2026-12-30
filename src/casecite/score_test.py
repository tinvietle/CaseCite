"""Score the test set once, with the settings already chosen on train (results/train_cv.json)."""
import json
import statistics
import sys
from collections import defaultdict

from .config import DENSE_MODELS, ROOT
from .data import load_split
from .embed import CachedEncoder
from .evaluate import DEPTH, score
from .retrieval import Params
from .store import CaseStore

OUT = ROOT / "results" / "test.json"


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} already exists: the test set has been scored. Nothing was run.")
    frozen = json.loads((ROOT / "results" / "train_cv.json").read_text())["models"]["qwen"]["best"]
    train, test = load_split("train"), load_split("test")
    assert not {c.pmcid for c in train} & {c.pmcid for c in test}, "a paper is in both splits"
    store = CaseStore("qwen", statistics.mean(len(c.text.split()) for c in train))
    assert store.client.count(store.collection).count == len(train), "index does not match train"
    store.dense = CachedEncoder(store.dense, DENSE_MODELS["qwen"]["name"], ROOT / "data" / "vectors.sqlite")
    hits = [store.search(c.text, DEPTH) for c in test]

    by_class = defaultdict(list)
    for case, hit in zip(test, hits):
        by_class[case.class_key].append((case, hit))
    report = {"queries": len(test), "classes": len(by_class), "methods": {}}
    for method, chosen in frozen.items():
        p = Params(**chosen["params"])
        macro = statistics.mean(score(*map(list, zip(*pairs)), p)["specific@5"] for pairs in by_class.values())
        report["methods"][method] = {"metrics": score(test, hits, p), "macro_specific@5": round(macro, 1),
                                     "params": chosen["params"]}
        print(method, report["methods"][method]["metrics"], "macro", round(macro, 1), flush=True)
    OUT.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
