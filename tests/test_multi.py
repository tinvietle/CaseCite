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
        options = schema.get("anyOf", [schema])
        if len(options) == 2:
            return json.dumps({"tool": "read_case", "case_id": options[0]["properties"]["case_id"]["enum"][0]})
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
