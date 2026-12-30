"""Turn a raw case report into a diagnosis-blind structured case, with two model calls.

1. Read the confirmed diagnosis. It becomes the case's label and is what the record must not reveal.
2. Structure the text with the ten-field prompt (version 2 of the dataset's prompt, inline examples removed).
"""
import json
import re

from .data import FIELDS
from .explain import normalise, parse

TEXT_FIELDS = ("demographics", "chief_complaint", "history_of_present_illness")
CASE_CHARS = 24_000

DIAGNOSIS_SYSTEM = """You read one clinical case report and report what the patient was finally diagnosed with.
- "main_disease": the short standard name of the main disease this case is about, with its subtype or anatomical form if the report establishes one. If the patient's problem is a manifestation of an infection, name it together with that infection.
- "organisms": the causative organism, by every name the report uses for it.
- "abbreviations": every abbreviation or short code the report uses for the main disease or its organism, including numbered types.
- "synonyms": other names for the main disease itself.
- "other_problems": complications, coexisting diseases and abnormal findings that are not the main disease.
- "group": the broad disease group of the main disease, chosen by its cause.
Use only what the report states. If it confirms no diagnosis, use empty strings and empty lists."""

STRUCTURE_SYSTEM = """You are organizing one clinical case report into a structured, pre-diagnostic record for a disease-prediction dataset. You are an information organizer, not an interpreter or summarizer: you move facts from the source into the right field, you do not add, infer or change them. You will be given the case text and a list of CONFIRMED DIAGNOSES that must NOT be revealed anywhere in your output. The record must be something a clinician could read BEFORE knowing the diagnosis.

Fields (exactly these 10 keys):
- demographics: age and sex
- chief_complaint: the presenting reason, in the reporter's framing
- history_of_present_illness: ONLY symptoms, their onset, duration, order and progression up to the point of presentation or diagnosis. No test results, imaging, procedures, treatment, response or outcome (those have their own fields or are excluded).
- past_medical_history: list of conditions the patient had before this illness, with the duration or detail the text gives
- medication_history: list of medicines the patient was already taking before this presentation, with dose and frequency as stated
- exposures_risk_factors: list of travel, occupation, contacts, animals, smoking, immune status, procedures or other risk factors
- physical_exam_findings: list of objective exam findings, including vital signs
- lab_findings: list of raw laboratory values and results, including explicit negative results
- imaging_findings: list of descriptive imaging findings, never the radiologist's impression line
- other_investigations: list of other findings: endoscopy or bronchoscopy appearance, biopsy and histopathology description, special stains, ECG, EEG, EMG, lumbar puncture results and similar

Fidelity rules:
1. Use only facts stated in the source. Do not infer or complete anything the source leaves open.
2. Keep numbers, units, doses, durations, dates and the order of events exactly.
3. Do not add, strengthen, soften or replace words. Keep the source's own terms and spelling.
4. Keep explicit negative findings and stated uncertainty as written.
5. Do not drop a symptom, finding, negative result or risk factor because it seems minor; drop only what rules 8 to 11 require.
6. Put each fact in one field only. Do not repeat results inside the history of present illness.
7. If the source describes more than one patient, use only the first.

Time boundary and leakage rules:
8. Stop at the point where the diagnosis was established. Exclude everything after it: treatment started because of the diagnosis, response to treatment, follow-up tests, hospital course, discharge, outcome, recurrence.
9. Do not state, name, or imply ANY confirmed diagnosis in any field, under any name, synonym or paraphrase. This does not apply to a diagnosis that is itself only a symptom, sign or exam or lab finding.
10. Exclude every result whose job is to identify, confirm or classify the disease or its cause: a positive culture, PCR, antigen, serology or antibody titer, any organism identification, a smear or stain naming the organism class, and any pathology, immunophenotype, genetic or tumor-marker conclusion. Keep descriptive parts that do not classify, routine counts and chemistry, and negative results.
11. Exclude any treatment, procedure or surgery given because of the diagnosis, and any drug that points to one disease or organism class. A drug the patient was already taking for another condition belongs in medication_history.
12. Descriptive findings stay even if highly suggestive, as long as they are the raw observation. Never use "consistent with", "compatible with", "diagnosed with", "known case of".
13. A field with no information is "" for the three text fields or [] for the list fields.

Return only JSON with exactly these 10 keys."""


NAME_KEYS = ("organisms", "abbreviations", "synonyms")  # with main_disease, what the record must not contain


def schema_for_diagnosis(groups: list[str]) -> dict:
    names = {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 100}}
    group = {"type": "string", "enum": [*groups, "Other"]} if groups else {"type": "string", "maxLength": 80}
    properties = {"main_disease": {"type": "string", "maxLength": 120},
                  **{key: names for key in (*NAME_KEYS, "other_problems")}, "group": group}
    return {"type": "object", "required": list(properties), "properties": properties}


RECORD_SCHEMA = {"type": "object", "required": list(FIELDS), "properties": {
    key: {"type": "string", "maxLength": 1500} if key in TEXT_FIELDS
    else {"type": "array", "maxItems": 30, "items": {"type": "string", "maxLength": 300}} for key in FIELDS}}


def abbreviates(short: str, name: str) -> bool:
    """"DENV-1" shortens "dengue virus"; "OS" (left eye) shortens none of the disease names."""
    letters, rest = re.sub(r"[^a-z]", "", short.lower()), iter(name.lower())
    return len(letters) >= 2 and name.lower().startswith(letters[0]) and all(c in rest for c in letters)


def names_to_hide(found: dict, main: str, group: str) -> list[str]:
    """What the record must not say. Small models list unrelated abbreviations, so those are checked."""
    def listed(key: str) -> list[str]:
        return [str(n).strip() for n in found.get(key) or [] if str(n).strip()]
    names = [n for n in [main, *listed("organisms"), *listed("synonyms")] if n]
    names += [a for a in listed("abbreviations") if any(abbreviates(a, n) for n in names)]
    if any(group.lower()[:6] in n.lower() for n in names):  # "Leptospirosis" shares its stem with "Leptospira"
        names.append(group)
    return list(dict.fromkeys(names))


def clean(answer: dict, forbidden: list[str]) -> tuple[dict, list[str]]:
    """Force the ten keys into shape and cut every item or sentence that names a diagnosis."""
    terms = [t for t in map(normalise, forbidden) if len(t) >= 2]
    removed: list[str] = []

    def allowed(text: str) -> bool:
        if any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", normalise(text)) for t in terms):
            removed.append(text)
            return False
        return bool(text)

    fields = {}
    for key in FIELDS:
        value = answer.get(key)
        if key in TEXT_FIELDS:
            sentences = re.split(r"(?<=[.!?])\s+", value.strip()) if isinstance(value, str) else []
            fields[key] = " ".join(s for s in sentences if allowed(s))
        else:
            items = value if isinstance(value, list) else []
            fields[key] = [s for s in (str(i).strip() for i in items) if allowed(s)]
    return fields, removed


def convert(case_id: str, text: str, known: dict[str, dict], generate) -> dict:
    """The structured case for one uploaded text. `known` holds the labels already in the library."""
    report = f"Full case report text:\n{text[:CASE_CHARS]}"
    groups = sorted({label["group_disease"] for label in known.values()})
    found = parse(generate(report, schema_for_diagnosis(groups), system=DIAGNOSIS_SYSTEM, max_tokens=600))
    main = str(found.get("main_disease", "")).strip()
    group = str(found.get("group", "")).strip() or "Other"
    forbidden = names_to_hide(found, main, group)
    prompt = f"Confirmed diagnoses to NEVER reveal: {json.dumps(forbidden)}\n\n{report}"
    answer = parse(generate(prompt, RECORD_SCHEMA, system=STRUCTURE_SYSTEM, max_tokens=4000))
    fields, removed = clean(answer, forbidden)
    if not any(fields.values()):
        raise ValueError("the model returned no readable record")

    label = known.get(main.lower()) or ({"class_key": f"{group}||{main}", "specific_label_for_encoder": main,
                                         "group_disease": group} if main else {})
    title = next((line.strip() for line in text.splitlines() if line.strip()), case_id)[:160]
    return {"case_id": case_id, "pmcid": case_id, "title": title, "article": {"link": "", "license": ""},
            "predicted_disease": {**label, "diagnoses": forbidden}, "structured_fields": fields,
            "case_text": text, "removed_for_leak": removed, "cut_at": CASE_CHARS if len(text) > CASE_CHARS else 0}
