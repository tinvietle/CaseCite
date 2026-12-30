from casecite.retrieval import Params
from casecite.service import candidates

PARAMS = Params(dense_weight=0.5, rrf_k=10, n_cases=10, per_disease=2)


def case(i, disease, license):
    return {"case_id": f"c{i}", "pmcid": f"p{i}", "class_key": f"G||{disease}", "disease": disease, "group": "G",
            "title": "t", "link": "", "license": license, "text": f"text {i}"}


def test_only_permitted_text_is_returned_and_ranking_is_unchanged():
    cases = [case(1, "A", ""), case(2, "A", "CC BY-NC"), case(3, "A", "CC BY"), case(4, "A", "CC BY"), case(5, "B", "")]
    hits = {"dense": cases, "bm25": cases}
    everything = candidates(hits, PARAMS)
    public = candidates(hits, PARAMS, frozenset({"CC BY", "CC0"}))
    assert [r["disease"] for r in public] == [r["disease"] for r in everything] == ["A", "B"]
    assert [c["case_id"] for c in public[0]["cases"]] == ["c3", "c4"] and public[1]["cases"] == []
