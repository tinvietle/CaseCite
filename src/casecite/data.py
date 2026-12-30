"""Read cases. Only `structured_fields` (diagnosis-blind) is ever used as searchable text."""
import json
from dataclasses import dataclass

from .config import DATA_DIR

FIELDS = ("demographics", "chief_complaint", "history_of_present_illness", "past_medical_history",
          "medication_history", "exposures_risk_factors", "physical_exam_findings", "lab_findings",
          "imaging_findings", "other_investigations")


@dataclass(frozen=True)
class Case:
    case_id: str
    pmcid: str
    text: str
    class_key: str
    disease: str
    group: str
    title: str
    link: str
    license: str


def record_text(fields: dict) -> str:
    lines = []
    for key in FIELDS:
        value = fields.get(key)
        if value:
            body = value if isinstance(value, str) else "; ".join(value)
            lines.append(f"{key.replace('_', ' ').capitalize()}: {body}")
    return "\n".join(lines)


def to_case(raw: dict) -> Case:
    label = raw["predicted_disease"]
    article = raw.get("article") or {}
    return Case(
        case_id=raw["case_id"], pmcid=raw["pmcid"], text=record_text(raw["structured_fields"]),
        class_key=label["class_key"], disease=label["specific_label_for_encoder"],
        group=label["group_disease"], title=raw.get("title") or "",
        link=article.get("link") or "", license=article.get("license") or "",
    )


def load_split(split: str) -> list[Case]:
    paths = sorted((DATA_DIR / split).glob("*/*.json"))
    if not paths:
        raise FileNotFoundError(f"no cases under {DATA_DIR / split}")
    return [to_case(json.loads(p.read_text())) for p in paths]
