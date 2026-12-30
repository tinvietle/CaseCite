from casecite.data import record_text, to_case
from casecite.retrieval import Params, fuse, rank_diseases


def case(i, label):
    return {"case_id": i, "class_key": label}


def test_fusion_rewards_agreement():
    p = Params(dense_weight=0.5, rrf_k=10, n_cases=10, per_disease=3)
    fused = fuse([case("a", "x"), case("b", "y")], [case("c", "z"), case("b", "y")], p)
    assert fused[0][0]["case_id"] == "b"


def test_weight_zero_is_bm25_only():
    p = Params(dense_weight=0.0, rrf_k=10, n_cases=10, per_disease=1)
    fused = fuse([case("a", "x")], [case("b", "y")], p)
    assert [c["case_id"] for c, _ in fused] == ["b"]


def test_disease_score_counts_only_best_cases():
    p = Params(dense_weight=1.0, rrf_k=1, n_cases=10, per_disease=1)
    fused = fuse([case("a", "x"), case("b", "y"), case("c", "y")], [], p)
    ranked = rank_diseases(fused, p)
    assert ranked[0]["label"] == "x"
    assert len(ranked[1]["evidence"]) == 1


def test_searchable_text_never_contains_label_or_title():
    raw = {"case_id": "P_1", "pmcid": "P", "title": "SECRET TITLE", "case_text": "SECRET TEXT",
           "article": {}, "structured_fields": {"chief_complaint": "fever", "lab_findings": []},
           "predicted_disease": {"class_key": "A||B", "specific_label_for_encoder": "B", "group_disease": "A"}}
    assert to_case(raw).text == record_text(raw["structured_fields"]) == "Chief complaint: fever"
