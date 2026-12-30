import numpy as np

from casecite.embed import CachedEncoder


class Counting:
    seen = []

    def embed(self, texts, batch_size=1):
        self.seen.append(list(texts))
        return (np.array([len(t), 1.0]) for t in texts)


def test_cache_embeds_each_text_once_and_keeps_order(tmp_path):
    model = Counting()
    cache = CachedEncoder(model, "m", tmp_path / "v.sqlite")
    first = [v[0] for v in cache.embed(["aa", "b", "aa"])]
    again = [v[0] for v in cache.embed(["cccc", "b"])]
    assert first == [2, 1, 2] and again == [4, 1] and model.seen == [["aa", "b"], ["cccc"]]
