import json

from casecite import agent

FIELDS = {"lab_findings": "Platelets 67,000/mm3; hematocrit 45%; petechiae"}


class FakePredictor:
    def predict(self, fields):
        return [{"class_key": f"G||{n}", "disease": n, "cases": [{"case_id": f"{n}-1", "text": "Chief complaint: petechiae", "rank": 1}]}
                for n in ("Dengue", "Malaria", "Typhus", "Typhoid")]


def run(*calls, repeat_last=True):
    replies = list(calls)

    def generate(prompt, schema, system=""):
        return json.dumps(replies.pop(0) if len(replies) > 1 or not repeat_last else replies[0])

    events = list(agent.events(agent.build(FakePredictor(), generate), FIELDS))
    return [e for e in events if e["type"] == "step"], events[-1]


FINISH = {"tool": "finish", "diseases": "ABC", "quotes": ["hematocrit 45%", "invented"],
          "summary": "Platelets are low. The patient has dengue."}


def test_read_then_finish_with_guardrails():
    steps, answer = run({"tool": "read_case", "case_id": "Dengue-1"}, FINISH)
    assert steps[0]["result"].startswith("a Dengue case (a different person)")
    assert len(set(answer["diseases"])) == 3 and answer["quotes"] == ["hematocrit 45%"]
    assert answer["summary"] == "Platelets are low." and answer["removed"] == {"quotes": 1, "sentences": 1}
    assert answer["stopped"] == "model chose"


def test_read_cases_are_not_offered_again_and_finish_follows_when_none_are_left():
    offered = []

    def generate(prompt, schema, system=""):
        options = schema.get("anyOf", [schema])
        if len(options) == 1:
            return json.dumps(FINISH)
        offered.append(options[0]["properties"]["case_id"]["enum"])
        return json.dumps({"tool": "read_case", "case_id": offered[-1][0]})

    events = list(agent.events(agent.build(FakePredictor(), generate), FIELDS))
    assert offered == [["Dengue-1", "Malaria-1", "Typhus-1", "Typhoid-1"], ["Malaria-1", "Typhus-1", "Typhoid-1"], ["Typhus-1", "Typhoid-1"], ["Typhoid-1"]]
    assert events[-1]["stopped"] == "nothing left to read" and events[-1]["finished"]


def test_repeated_call_is_rejected_and_the_loop_still_ends():
    steps, answer = run({"tool": "read_case", "case_id": "Dengue-1"})
    assert len(steps) == agent.MAX_STEPS and [s["ok"] for s in steps].count(True) == 1
    assert answer["type"] == "answer" and not answer["finished"]


def test_unreadable_model_output_cannot_loop_forever():
    steps, answer = run({})
    assert len(steps) == agent.MAX_STEPS and not answer["finished"]


def test_trace_shows_every_exchange_only_when_asked():
    def generate(prompt, schema, system=""):
        return json.dumps(FINISH)

    graph = agent.build(FakePredictor(), generate)
    traced = [e for e in agent.events(graph, FIELDS, trace=True) if e["type"] == "trace"]
    assert [e["node"] for e in traced] == ["start", "start", "decide", "decide", "check", "guard"]
    assert "PATIENT RECORD" in traced[2]["prompt"] and "Dengue-1: petechiae" in traced[2]["prompt"]
    assert traced[5]["quotes_dropped"] == ["invented"]
    assert not [e for e in agent.events(graph, FIELDS) if e["type"] == "trace"]


def test_finish_can_only_name_three_different_candidates():
    state = {"record": "r", "steps": [], "shortlist": FakePredictor().predict({})}
    offered = agent.schema(state, final=True)["properties"]["diseases"]["enum"]
    assert len(offered) == 4 and all(len(set(trio)) == 3 for trio in offered)
    assert sorted(agent.letters(state).values()) == ["Dengue", "Malaria", "Typhoid", "Typhus"]
    steps, answer = run({**FINISH, "diseases": "AAA"})
    assert answer["diseases"] == [] and not answer["finished"]
