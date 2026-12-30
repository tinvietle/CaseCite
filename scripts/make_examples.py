"""Pick demo patients by a fixed rule, whether or not the system gets them right.

Rule: for each listed broad group, the first test case (by id) with a CC BY licence.
"""
import json

from casecite.config import DATA_DIR, ROOT
from casecite.data import FIELDS

GROUPS = ["Dengue", "Tuberculosis", "Malaria", "Abscess", "Leptospirosis", "Scrub typhus"]

examples = []
for group in GROUPS:
    for path in sorted((DATA_DIR / "test" / group).glob("*.json")):
        raw = json.loads(path.read_text())
        article = raw.get("article") or {}
        if article.get("license") != "CC BY":
            continue
        fields = {k: v if isinstance(v, str) else "; ".join(v)
                  for k, v in raw["structured_fields"].items() if k in FIELDS and v}
        label = raw["predicted_disease"]
        examples.append({
            "id": raw["case_id"], "name": f"{fields.get('demographics', 'Patient')}",
            "hint": fields.get("chief_complaint", ""), "fields": fields,
            "published": {"disease": label["specific_label_for_encoder"], "class_key": label["class_key"],
                          "group": label["group_disease"], "title": raw.get("title", ""),
                          "link": article.get("link", ""), "license": article["license"]},
        })
        break

(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "examples.json").write_text(json.dumps(examples, indent=1))
print(len(examples), "examples:", [e["id"] for e in examples])
