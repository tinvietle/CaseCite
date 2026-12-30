import json

from casecite import multi

FIELDS = {"lab_findings": "Platelets 67,000/mm3; hematocrit 45%; petechiae"}


class FakePredictor:
    def predict(self, fields):
        return [{"class_key": f"G||{n}", "disease": n, "cases": [{"case_id": f"{n}-1", "text": f"case of {n}", "rank": 1}]}
                for n in ("Dengue", "Malaria", "Typhus", "Typhoid", "Plague")]


def run(reporter_reply):
    def generate(prompt, schema, system=""):
        if system == multi.REPORTER:
            return json.dumps(reporter_reply)
        first = schema.get("anyOf", [schema])[0]["properties"]
        if "case_id" in first and "CASES YOU HAVE READ:\nnone yet" in prompt:
            return json.dumps({"tool": "read_case", "case_id": first["case_id"]["enum"][0]})
        return json.dumps({"tool": "finish", "fits": ["hematocrit 45%", "invented quote"], "against": "No rash.",
                           "summary": "Platelets are low. The patient has dengue."})

    return list(multi.events(multi.build(FakePredictor(), generate), FIELDS))


def test_five_specialists_read_report_and_the_reporter_keeps_three():
    events = run({"keep": "ABC", "reason": "Low platelets."})
    reports = [e for e in events if e.get("phase") == "report"]
    assert len(reports) == 5 and all(len(r["read"]) == 1 for r in reports)
    assert reports[0]["fits"] == ["hematocrit 45%"] and reports[0]["quotes_dropped"] == 1
    assert reports[0]["summary"] == "Platelets are low."
    assert len(set(events[-1]["diseases"])) == 3 and events[-1]["type"] == "answer"


def test_specialist_sees_only_its_own_disease():
    prompts = {e["agent"]: e["prompt"] for e in run({}) if e.get("phase") == "call" and e["agent"] != "reporter"}
    assert "case of Dengue" in prompts[0] and "Malaria" not in prompts[0]


def test_unreadable_reporter_gives_no_picks():
    assert run({"keep": "AAA"})[-1]["diseases"] == []


def test_reporter_handles_ten_candidates():
    class Ten(FakePredictor):
        def predict(self, fields):
            return [{"class_key": f"G||D{i}", "disease": f"D{i}", "cases": []} for i in range(10)]

    def generate(prompt, schema, system=""):
        if system == multi.REPORTER:
            assert len(schema["properties"]["keep"]["enum"]) == 120 and "CANDIDATE J:" in prompt
            return json.dumps({"keep": "HIJ", "reason": ""})
        return json.dumps({"tool": "finish", "fits": [], "against": "", "summary": ""})

    events = list(multi.events(multi.build(Ten(), generate), FIELDS))
    assert len([e for e in events if e.get("phase") == "report"]) == 10 and len(events[-1]["diseases"]) == 3


def test_a_specialist_cannot_finish_before_reading():
    assert multi.specialist_schema(["a"], must_read=True)["properties"]["tool"] == {"enum": ["read_case"]}
    assert "anyOf" in multi.specialist_schema(["a"])
