"""Are cases far from any dense area harder to retrieve for? Train only, own paper hidden."""
import json
import statistics
from collections import Counter

from casecite.config import DENSE_MODELS, ROOT
from casecite.data import load_split
from casecite.embed import CachedEncoder
from casecite.evaluate import DEPTH
from casecite.service import Predictor, candidates
from casecite.store import CaseStore

data = json.loads((ROOT / "data" / "map.json").read_text())
nodes = data["nodes"]
by_id = {n["id"]: n for n in nodes}
train, predictor = load_split("train"), Predictor(CaseStore("qwen", json.loads((ROOT / "results" / "train_cv.json").read_text())["avg_len"]))
store = predictor.store
store.dense = CachedEncoder(store.dense, DENSE_MODELS["qwen"]["name"], ROOT / "data" / "vectors.sqlite")
size = Counter(c.class_key for c in train)

rows = []
for case in train:
    node = by_id[case.case_id]
    near = [nodes[i] for i, _ in node["near"]]
    top = [r["class_key"] for r in candidates(store.search(case.text, DEPTH, exclude_pmcid=case.pmcid), predictor.params)]
    rows.append({
        "isolation": 1 - statistics.mean(s for _, s in node["near"]),
        "hit5": case.class_key in top, "hit1": case.class_key in top[:1],
        "groups": len({n["group"] for n in near}), "sites": len({n["site"] for n in near}),
        "same_site": statistics.mean(n["site"] == node["site"] for n in near), "size": size[case.class_key],
    })

rows.sort(key=lambda r: r["isolation"])
fifth = len(rows) // 5
table = []
for q in range(5):
    part = rows[q * fifth: (q + 1) * fifth if q < 4 else len(rows)]
    mean = lambda k: statistics.mean(r[k] for r in part)
    row = {"fifth": q + 1, "cases": len(part), "isolation": round(mean("isolation"), 3),
           "hit1": round(100 * mean("hit1"), 1), "hit5": round(100 * mean("hit5"), 1),
           "groups_in_10": round(mean("groups"), 1), "sites_in_10": round(mean("sites"), 1),
           "same_site": round(100 * mean("same_site")), "median_disease_size": statistics.median(r["size"] for r in part)}
    # same comparison among diseases of similar size, since rare diseases are harder anyway
    for name, keep in (("hit5_small", lambda n: n <= 10), ("hit5_large", lambda n: n > 10)):
        sub = [r["hit5"] for r in part if keep(r["size"])]
        row[name] = round(100 * statistics.mean(sub), 1)
    table.append(row)
    print(row)
(ROOT / "results" / "isolation_train.json").write_text(json.dumps(table, indent=1))
