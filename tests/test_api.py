import json

from fastapi.testclient import TestClient

from casecite.api import create_app
from casecite.explain import explain, verified_findings
from casecite.verify import verify

RECORD = "Lab findings: Platelets 67,000/mm3; hematocrit 45%"


class FakePredictor:
    def predict(self, fields):
        return [{"class_key": f"G||{n}", "disease": n, "cases": [{"text": "case text"}]}
                for n in ("Dengue", "Malaria", "Typhus", "Sepsis", "Abscess")]


def client(generate):
    return TestClient(create_app(FakePredictor(), generate))


def reply(*quotes):
    return json.dumps({"findings": [{"quote": q, "reason": "r"} for q in quotes]})


def test_invented_quotes_are_dropped():
    kept, dropped = verified_findings([{"quote": "platelets  67,000/MM3"}, {"quote": "positive NS1"}], RECORD)
    assert [f["quote"] for f in kept] == ["platelets  67,000/MM3"] and dropped == 1


def test_unreadable_model_output_gives_no_findings():
    assert explain(RECORD, "Dengue", [], lambda *_: "not json") == {"findings": [], "dropped": 0, "against": ""}


def test_explain_only_for_a_ranked_disease():
    c = client(lambda *_: reply("hematocrit 45%"))
    fields = {"lab_findings": "Platelets 67,000/mm3; hematocrit 45%"}
    assert c.post("/api/explain", json={"fields": fields, "class_key": "G||Dengue"}).json()["findings"]
    assert c.post("/api/explain", json={"fields": fields, "class_key": "Made up"}).status_code == 404


def test_model_down_is_a_clear_error():
    def down(*_):
        raise ConnectionError
    fields = {"lab_findings": "Platelets 67,000/mm3; hematocrit 45%"}
    response = client(down).post("/api/explain", json={"fields": fields, "class_key": "G||Dengue"})
    assert response.status_code == 503


def test_empty_record_is_rejected():
    assert client(lambda *_: "").post("/api/predict", json={"fields": {"lab_findings": " "}}).status_code == 422


def test_embedding_failure_is_a_clear_error():
    class Broken:
        def predict(self, fields):
            raise ConnectionError
    response = TestClient(create_app(Broken())).post("/api/predict", json={"fields": {"lab_findings": "x" * 30}})
    assert response.status_code == 503


def test_verifier_returns_three_of_the_five_with_one_call_each():
    calls = []

    def generate(prompt, schema):
        calls.append(prompt)
        if "keep" in schema["properties"]:
            return json.dumps({"reason": "r", "keep": schema["properties"]["keep"]["enum"][0]})
        return reply("hematocrit 45%")

    c = client(generate)
    fields = {"lab_findings": "Platelets 67,000/mm3; hematocrit 45%"}
    c.post("/api/explain", json={"fields": fields, "class_key": "G||Dengue"})
    keep = c.post("/api/verify", json={"fields": fields}).json()["keep"]
    assert len(set(keep)) == 3 and len(calls) == 6  # five explanations (one reused) and one verifier


def test_unreadable_verifier_answer_keeps_nothing():
    pairs = [(n, {"findings": [], "against": ""}) for n in "abcde"]
    assert verify("record", pairs, lambda *_: "nonsense")["keep"] == []
