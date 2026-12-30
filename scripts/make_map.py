"""Project the train cases' dense vectors to 2D for the map tab, and measure how well diseases cluster.

The 2D picture is only for looking. Neighbours and purity are computed in the full 1024 dimensions,
with cases from the same paper excluded.
"""
import json
from collections import defaultdict

import numpy as np
import umap
from qdrant_client import QdrantClient

from casecite.config import COLLECTION, QDRANT_URL, ROOT
from casecite.site import body_site

K = 10

client, points, offset = QdrantClient(url=QDRANT_URL), [], None
while True:
    batch, offset = client.scroll(COLLECTION, limit=500, offset=offset, with_payload=True, with_vectors=["dense"])
    points += batch
    if offset is None:
        break
points.sort(key=lambda p: p.payload["case_id"])
cases = [{**p.payload, "site": body_site(p.payload["text"])} for p in points]
vectors = np.array([p.vector["dense"] for p in points], dtype=np.float32)
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

similarity = vectors @ vectors.T
paper = np.array([c["pmcid"] for c in cases])
similarity[paper[:, None] == paper[None, :]] = -2
near = np.argsort(-similarity, axis=1)[:, :K]

xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit_transform(vectors)
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
xyz = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit_transform(vectors)
xyz = (xyz - (xyz.max(0) + xyz.min(0)) / 2) / (xyz.max(0) - xyz.min(0)).max()  # one scale, so shapes are not stretched


def kept(coords: np.ndarray) -> float:
    """Share of each case's true neighbours that are still among its nearest in the flat or 3D picture."""
    distance = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    distance[paper[:, None] == paper[None, :]] = np.inf
    shown = np.argsort(distance, axis=1)[:, :K]
    return round(float(np.mean([len(set(a) & set(b)) / K for a, b in zip(near, shown)])), 3)


preserved = {"2d": kept(xy), "3d": kept(xyz)}
print("true neighbours kept:", preserved)

share = {level: defaultdict(list) for level in ("group", "class_key")}
for i, case in enumerate(cases):
    for level in share:
        share[level][case[level]].append(float(np.mean([cases[j][level] == case[level] for j in near[i]])))
groups = [{"name": g, "cases": len(v), "purity": round(float(np.mean(v)), 3)} for g, v in share["group"].items()]
overall = {level: round(float(np.mean([x for v in values.values() for x in v])), 3) for level, values in share.items()}

def against_chance(level: str, among=None) -> dict:
    """Share of neighbours with the same label, beside the share random other-paper cases would give.

    `lift` puts labels with many and few classes on one scale: 0 = random, 1 = every neighbour matches.
    `among="wrong"` looks only at neighbours of a different broad group, against random cases of a different group.
    """
    labels = np.array([c[level] for c in cases])
    group = np.array([c["group"] for c in cases])
    found, chance = [], []
    for i in range(len(cases)):
        pool = paper != paper[i]
        picked = near[i]
        if among == "wrong":
            pool &= group != group[i]
            picked = picked[group[picked] != group[i]]
            if not len(picked):
                continue
        found.append(np.mean(labels[picked] == labels[i]))
        chance.append(np.mean(labels[pool] == labels[i]))
    found, chance = float(np.mean(found)), float(np.mean(chance))
    return {"share": round(found, 3), "chance": round(chance, 3), "lift": round((found - chance) / (1 - chance), 3)}


compare = {"Specific disease": against_chance("class_key"), "Broad disease group": against_chance("group"),
           "Body site": against_chance("site"), "Body site, wrong-disease neighbours only": against_chance("site", "wrong")}
for name, row in compare.items():
    print(f"{name}: {row}")
sites = {s: sum(c["site"] == s for c in cases) for s in sorted({c["site"] for c in cases})}
print(sites)

nodes = [{"id": c["case_id"], "x": round(float(x), 4), "y": round(float(y), 4), "group": c["group"],
          "disease": c["disease"], "site": c["site"], "p3": [round(float(v), 4) for v in xyz[i]], "title": c["title"], "link": c["link"],
          "near": [[int(j), round(float(similarity[i, j]), 3)] for j in near[i]]}
         for i, (c, (x, y)) in enumerate(zip(cases, xy))]
(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "map.json").write_text(json.dumps(
    {"k": K, "overall": overall, "compare": compare, "sites": sites, "preserved": preserved,
     "groups": sorted(groups, key=lambda g: -g["purity"]), "nodes": nodes}))
(ROOT / "results" / "embedding_clusters.json").write_text(json.dumps(
    {"k": K, "overall": overall, "compare": compare, "sites": sites,
     "groups": sorted(groups, key=lambda g: -g["purity"])}, indent=1))
print(len(nodes), "cases; neighbour purity", overall)
ordered = sorted(groups, key=lambda g: -g["purity"])
print("tightest:", [(g["name"], g["cases"], g["purity"]) for g in ordered[:6]])
print("most scattered:", [(g["name"], g["cases"], g["purity"]) for g in ordered[-6:]])
