"""Text search over plot / summary chunks.

  1. vector search: bge-small embeddings, cosine similarity with numpy (finds meaning, paraphrases)
  2. BM25: keyword search (finds exact names and rare words)
  3. both ranked lists merged with Reciprocal Rank Fusion (RRF)
  4. reranker: a cross-encoder re-scores the top 30 and gives the final order

The search can be limited to some films (the candidates found by the knowledge graph).
"""
import json
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from movierag import config

STOPWORDS = set("""a an the and or of in on at to for with by from is are was were be been it its this that
these those as about into over after before who whom which what when where why how film films movie movies
do does did has have had i you he she they we his her their our me my your""".split())
POOL = 50  # results taken from each search before merging
RERANK_POOL = 30  # merged results re-scored by the reranker


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def doc_text(c: dict) -> str:
    # the header adds the film's name: a plot chunk often never mentions it
    return f"{c['title']} ({c['year']}) - {c['section']}: {c['text']}"


class Retriever:
    def __init__(self):
        self.chunks = [json.loads(line) for line in config.CHUNKS_JSONL.read_text(encoding="utf-8").splitlines()]
        self.embeddings = np.load(config.EMBEDDINGS_NPY)
        self.qids = np.array([c["qid"] for c in self.chunks])
        self.bm25 = BM25Okapi([tokenize(doc_text(c)) for c in self.chunks])
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        self.reranker = CrossEncoder(config.RERANK_MODEL)

    def search(self, query: str, films=None, k: int = 5, max_per_film: int = 2) -> list[dict]:
        """films: list of Wikidata ids to search in (None = all films)."""
        allowed = np.ones(len(self.chunks), bool) if films is None else np.isin(self.qids, films)
        if not allowed.any():
            return []

        # 1. vector search: vectors are normalized, so the dot product is the cosine similarity
        q = self.embedder.encode(config.EMBED_QUERY_PREFIX + query, normalize_embeddings=True)
        vector_top = self.top(self.embeddings @ q, allowed)
        # 2. keyword search
        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_top = [i for i in self.top(bm25_scores, allowed) if bm25_scores[i] > 0]

        # 3. Reciprocal Rank Fusion: each list adds 1 / (60 + rank) to a chunk's score
        fused = {}
        for ranked in (vector_top, bm25_top):
            for rank, i in enumerate(ranked, 1):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:RERANK_POOL]

        # 4. reranker reads question + chunk together and scores how well the chunk answers it
        scores = self.reranker.predict([(query, doc_text(self.chunks[i])) for i in best])
        order = [i for _, i in sorted(zip(scores, best), reverse=True)]

        results, per_film = [], {}
        for i in order:
            c = self.chunks[i]
            if per_film.get(c["qid"], 0) < max_per_film:  # at most N chunks of one film
                per_film[c["qid"]] = per_film.get(c["qid"], 0) + 1
                results.append(c)
            if len(results) == k:
                break
        return results

    def top(self, scores: np.ndarray, allowed: np.ndarray) -> list[int]:
        """Indexes of the POOL best chunks among the allowed ones."""
        scores = np.where(allowed, scores, -np.inf)
        return [int(i) for i in np.argsort(-scores)[:POOL] if np.isfinite(scores[i])]
