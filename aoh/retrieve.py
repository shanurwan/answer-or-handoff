"""Retrievers over one library's FAQs.

bm25        : plain BM25 over question + answer (what an Elasticsearch match query gives you)
bm25_q      : BM25 with the FAQ question weighted 3x (titles carry the intent)
dense       : bge-small embeddings (fastembed, CPU), cosine
hybrid      : reciprocal-rank fusion of bm25_q and dense

Each retriever is scoped to a single library: an answer for Purdue can only come
from Purdue's FAQs.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in for on and or is are do does can i my me how what where when who with at by be it as from".split())


def tok(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def strip_links(text: str) -> str:
    return re.sub(r"<https?://[^>]+>", "", text)


class Index:
    def __init__(self, faqs: list[dict]):
        self.faqs = faqs
        self.ids = [f["id"] for f in faqs]
        self._bm25 = BM25Okapi([tok(f["question"] + " " + strip_links(f["answer"])) for f in faqs])
        self._bm25_q = BM25Okapi([tok((f["question"] + " ") * 3 + strip_links(f["answer"])) for f in faqs])
        self._emb = None

    def _rank(self, scores) -> list[tuple[str, float]]:
        order = np.argsort(-np.asarray(scores))
        return [(self.ids[i], float(scores[i])) for i in order]

    def bm25(self, q: str, k: int = 5):
        return self._rank(self._bm25.get_scores(tok(q)))[:k]

    def bm25_q(self, q: str, k: int = 5):
        return self._rank(self._bm25_q.get_scores(tok(q)))[:k]

    def dense(self, q: str, k: int = 5):
        model = _embedder()
        if self._emb is None:
            docs = [f"{f['question']}\n{strip_links(f['answer'])[:1500]}" for f in self.faqs]
            self._emb = _norm(np.array(list(model.passage_embed(docs))))
        qv = _norm(np.array(list(model.query_embed([q]))))[0]
        return self._rank(self._emb @ qv)[:k]

    def hybrid(self, q: str, k: int = 5, rrf_k: int = 60):
        fused: dict[str, float] = {}
        for ranking in (self.bm25_q(q, 50), self.dense(q, 50)):
            for rank, (doc_id, _) in enumerate(ranking):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def get(self, doc_id: str) -> dict:
        return self.faqs[self.ids.index(doc_id)]


def _norm(m):
    return m / np.linalg.norm(m, axis=1, keepdims=True)


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding("BAAI/bge-small-en-v1.5")


RETRIEVERS = ("bm25", "bm25_q", "dense", "hybrid")


def indexes(corpus: list[dict]) -> dict[str, Index]:
    libs: dict[str, list[dict]] = {}
    for f in corpus:
        libs.setdefault(f["library"], []).append(f)
    return {lib: Index(faqs) for lib, faqs in libs.items()}
