"""Qdrant index holding one dense and one BM25 sparse vector per case."""
import uuid
from dataclasses import asdict

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from .config import DENSE_MODELS, QDRANT_URL, SPARSE_MODEL
from .data import Case
from .embed import dense_encoder


class CaseStore:
    def __init__(self, dense: str, avg_len: float, url: str = QDRANT_URL, collection: str = ""):
        self.spec = DENSE_MODELS[dense]
        self.collection = collection or f"cases-{dense}"
        self.client = QdrantClient(url=url, timeout=60)
        self.dense = dense_encoder(self.spec)
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, avg_len=avg_len)

    def create(self) -> None:
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(size=self.spec["size"], distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self.client.create_payload_index(self.collection, "pmcid", models.PayloadSchemaType.KEYWORD)

    def _points(self, cases: list[Case], ids: list) -> list:
        texts = [c.text for c in cases]
        dense = self.dense.embed([self.spec["doc_prefix"] + t for t in texts], batch_size=16)
        sparse = self.sparse.embed(texts)
        return [models.PointStruct(id=i, payload=asdict(case), vector={
            "dense": d.tolist(), "bm25": models.SparseVector(**s.as_object())})
            for i, case, d, s in zip(ids, cases, dense, sparse)]

    def index(self, cases: list[Case]) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.create()
        if cases:
            self.client.upload_points(self.collection, self._points(cases, list(range(len(cases)))),
                                      batch_size=128, wait=True)

    def add(self, case: Case) -> None:
        """Index one case, replacing an earlier version of it."""
        points = self._points([case], [str(uuid.uuid5(uuid.NAMESPACE_URL, case.case_id))])  # embed before removing
        if not self.client.collection_exists(self.collection):
            self.create()
        self.remove(case.case_id)
        self.client.upsert(self.collection, points, wait=True)

    def remove(self, case_id: str) -> None:
        if self.client.collection_exists(self.collection):
            found = models.Filter(must=[models.FieldCondition(key="case_id", match=models.MatchValue(value=case_id))])
            self.client.delete(self.collection, models.FilterSelector(filter=found), wait=True)

    def cases_of(self, class_key: str) -> list[dict]:
        """Every indexed case of one disease."""
        found = models.Filter(must=[models.FieldCondition(key="class_key", match=models.MatchValue(value=class_key))])
        points, _ = self.client.scroll(self.collection, scroll_filter=found, limit=200, with_payload=True)
        return [p.payload for p in points]

    def search(self, text: str, limit: int, exclude_pmcid: str | None = None) -> dict[str, list[dict]]:
        """Return the two ranked lists separately so fusion stays visible and testable."""
        query_filter = None
        if exclude_pmcid:
            query_filter = models.Filter(must_not=[models.FieldCondition(
                key="pmcid", match=models.MatchValue(value=exclude_pmcid))])
        dense = next(iter(self.dense.embed([self.spec["query_prefix"] + text]))).tolist()
        sparse = models.SparseVector(**next(iter(self.sparse.query_embed(text))).as_object())
        out = {}
        for name, vector in (("dense", dense), ("bm25", sparse)):
            hits = self.client.query_points(self.collection, query=vector, using=name, limit=limit,
                                            query_filter=query_filter, with_payload=True).points
            out[name] = [h.payload for h in hits]
        return out
