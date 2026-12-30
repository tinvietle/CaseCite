import json

from fastapi.testclient import TestClient

from casecite.api import create_app
from casecite.library import Library
from casecite.structure import convert, names_to_hide

TEXT = "A 40-year-old farmer had fever for five days. Serology was positive for leptospirosis. " * 3


def fake(prompt, schema, system="", max_tokens=0):
    if "main_disease" in schema["properties"]:
        return json.dumps({"main_disease": "Weil disease", "organisms": ["Leptospira"], "group": "Leptospirosis"})
    return json.dumps({"demographics": "40-year-old", "chief_complaint": "Fever. Known leptospirosis.",
                       "lab_findings": ["platelets low", "Leptospirosis serology positive"]})


class Index:
    def __init__(self):
        self.ids = set()

    def add(self, case):
        self.ids.add(case.case_id)

    def remove(self, case_id):
        self.ids.discard(case_id)


def test_diagnosis_is_cut_from_the_record_and_kept_as_label():
    case = convert("a", TEXT, {}, fake)
    assert case["structured_fields"]["chief_complaint"] == "Fever."
    assert case["structured_fields"]["lab_findings"] == ["platelets low"]
    assert case["predicted_disease"]["class_key"] == "Leptospirosis||Weil disease"
    assert len(case["removed_for_leak"]) == 2 and len(case["structured_fields"]) == 10


def test_upload_convert_and_delete(tmp_path):
    index = Index()
    client = TestClient(create_app(index, fake, library=Library(tmp_path)))
    case_id = client.post("/api/library", json={"name": "../My case.txt", "text": TEXT}).json()["id"]
    assert case_id == "My_case" and client.get("/api/library").json()["waiting"] == [case_id]
    done = client.post(f"/api/library/{case_id}/convert").json()
    assert done["text"] == TEXT.strip() and done["case"]["case_id"] == case_id and index.ids == {case_id}
    assert client.get("/api/library").json()["items"][0]["status"] == "ready"
    assert client.delete(f"/api/library/{case_id}").status_code == 200
    assert not index.ids and client.get(f"/api/library/{case_id}").status_code == 404
    assert client.get("/api/library/..%2Fsecret").status_code == 404
    assert client.post("/api/library", json={"name": "x.txt", "text": "short"}).status_code == 422


def test_a_dataset_fills_the_folder_only_once(tmp_path):
    folder = tmp_path / "data" / "train" / "G"
    folder.mkdir(parents=True)
    (folder / "c1.json").write_text("{}")
    library = Library(tmp_path / "library")
    assert library.seed(tmp_path / "data") == 1
    library.delete("c1")
    assert library.seed(tmp_path / "data") == 0


def test_only_real_abbreviations_are_hidden():
    found = {"organisms": ["dengue virus"], "abbreviations": ["DENV-1", "OS", "PCR", "MAT"]}
    assert names_to_hide(found, "Dengue maculopathy", "Dengue") == ["Dengue maculopathy", "dengue virus", "DENV-1", "Dengue"]
