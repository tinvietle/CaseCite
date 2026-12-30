from casecite.service import Predictor


class CountingStore:
    calls = 0

    def search(self, text, limit):
        self.calls += 1
        case = {"case_id": "a", "class_key": "A||B", "disease": "B", "group": "A",
                "title": "", "link": "", "license": "", "text": ""}
        return {"dense": [case], "bm25": []}


def test_same_record_is_searched_once():
    store = CountingStore()
    predictor = Predictor(store)
    first = predictor.predict({"lab_findings": "x"})
    assert predictor.predict({"lab_findings": "x"}) == first and store.calls == 1
    assert first[0]["cases"][0]["rank"] == 1 and first[0]["retrieved"] == 1
