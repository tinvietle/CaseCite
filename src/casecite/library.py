"""The case folder the app indexes: raw uploads and one structured JSON file per case.

    library/inputs/<id>.txt    text as uploaded
    library/cases/<id>.json    structured case, same layout as the research dataset
"""
import hashlib
import json
import re
import shutil
from pathlib import Path

from .data import Case, to_case

MAX_CHARS = 100_000
VALID_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}")


class Library:
    def __init__(self, root: Path):
        self.inputs, self.cases = Path(root) / "inputs", Path(root) / "cases"

    def _path(self, folder: Path, case_id: str) -> Path:
        if not VALID_ID.fullmatch(case_id):
            raise KeyError(case_id)
        return folder / f"{case_id}{'.txt' if folder == self.inputs else '.json'}"

    def seed(self, dataset: Path) -> int:
        """Copy a dataset's train cases in, only if the case folder has never been made."""
        if self.cases.exists():
            return 0
        found = sorted((dataset / "train").glob("*/*.json"))
        self.cases.mkdir(parents=True)
        for path in found:
            shutil.copyfile(path, self.cases / path.name)
        return len(found)

    def add(self, name: str, text: str) -> str:
        """Save an upload and return its id. The same text under the same name is kept once."""
        text = text.strip()
        if not 100 <= len(text) <= MAX_CHARS:
            raise ValueError(f"the file must hold between 100 and {MAX_CHARS} characters")
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem).strip("._-")[:80] or "case"
        case_id, digest = stem, hashlib.sha256(text.encode()).hexdigest()
        path = self._path(self.inputs, case_id)
        if self._path(self.cases, case_id).exists() or (path.exists() and path.read_text() != text):
            case_id = f"{stem}-{digest[:8]}"
            path = self._path(self.inputs, case_id)
        self.inputs.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return case_id

    def read(self, case_id: str) -> dict:
        source, structured = self._path(self.inputs, case_id), self._path(self.cases, case_id)
        case = json.loads(structured.read_text()) if structured.exists() else None
        if case is None and not source.exists():
            raise KeyError(case_id)
        text = source.read_text() if source.exists() else case.get("case_text", "")
        return {"id": case_id, "uploaded": source.exists(), "text": text, "case": case}

    def save(self, case: dict) -> None:
        self.cases.mkdir(parents=True, exist_ok=True)
        self._path(self.cases, case["case_id"]).write_text(json.dumps(case, indent=1, ensure_ascii=False))

    def delete(self, case_id: str) -> None:
        paths = [self._path(self.inputs, case_id), self._path(self.cases, case_id)]
        if not any(p.exists() for p in paths):
            raise KeyError(case_id)
        for path in paths:
            path.unlink(missing_ok=True)

    def listing(self, query: str = "", limit: int = 200) -> dict:
        """Uploads first, newest first, then the other cases by name."""
        uploads = sorted(self.inputs.glob("*.txt"), key=lambda p: -p.stat().st_mtime)
        ids = [p.stem for p in uploads]
        ids += sorted(p.stem for p in self.cases.glob("*.json") if p.stem not in set(ids))
        matching = [i for i in ids if query.lower() in i.lower()]
        waiting = [p.stem for p in uploads if not (self.cases / f"{p.stem}.json").exists()]
        items = []
        for case_id in matching[:limit]:
            entry = self.read(case_id)
            label = (entry["case"] or {}).get("predicted_disease") or {}
            status = "new" if not entry["case"] else "ready" if label.get("class_key") else "no diagnosis"
            items.append({"id": case_id, "status": status, "uploaded": entry["uploaded"],
                          "disease": label.get("specific_label_for_encoder", "")})
        return {"total": len(ids), "matching": len(matching), "waiting": waiting, "items": items}

    def labels(self) -> dict[str, dict]:
        """Every disease already in the folder, by lower-cased name, so uploads can reuse it."""
        known = {}
        for path in self.cases.glob("*.json"):
            label = json.loads(path.read_text()).get("predicted_disease") or {}
            if label.get("class_key"):
                known[label["specific_label_for_encoder"].lower()] = {
                    k: label[k] for k in ("class_key", "specific_label_for_encoder", "group_disease")}
        return known

    def indexable(self) -> list[Case]:
        """Cases with a disease label; the others cannot support a suggestion."""
        raws = (json.loads(p.read_text()) for p in sorted(self.cases.glob("*.json")))
        return [to_case(r) for r in raws if (r.get("predicted_disease") or {}).get("class_key")]
