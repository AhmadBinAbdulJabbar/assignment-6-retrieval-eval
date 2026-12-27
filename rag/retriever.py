"""Pure NumPy cosine retrieval over an in-memory index."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from rag.schemas import Chunk


def search(query_vector: np.ndarray, vectors: np.ndarray, chunks: list[Chunk], k: int = 5) -> list[tuple[Chunk, float]]:
    """Return the closest normalized chunks in descending score order."""

    if len(chunks) == 0:
        return []
    if k <= 0:
        return []

    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return [(chunk, 0.0) for chunk in chunks[:k]]

    normalized_query = query_vector / query_norm
    scores = vectors @ normalized_query
    count = min(k, len(chunks))
    indices = np.argsort(scores)[::-1][:count]
    return [(chunks[int(index)], float(scores[index])) for index in indices]


def hybrid_search(
    query: str,
    query_vector: np.ndarray,
    vectors: np.ndarray,
    chunks: list[Chunk],
    k: int = 5,
) -> list[tuple[Chunk, float]]:
    """Combine BM25 and vector rankings with reciprocal rank fusion."""

    if not chunks or k <= 0:
        return []

    tokenized_chunks = [re.findall(r"\w+", chunk.text.lower()) for chunk in chunks]
    query_tokens = re.findall(r"\w+", query.lower())
    bm25 = BM25Okapi(tokenized_chunks)
    bm25_scores = bm25.get_scores(query_tokens)
    bm25_indices = sorted(range(len(chunks)), key=lambda index: bm25_scores[index], reverse=True)
    vector_results = search(query_vector, vectors, chunks, k=len(chunks))
    chunk_indices = {chunk.chunk_id: index for index, chunk in enumerate(chunks)}

    rrf_scores = [0.0] * len(chunks)
    for rank, index in enumerate(bm25_indices, start=1):
        rrf_scores[index] += 1 / (60 + rank)
    for rank, (chunk, _) in enumerate(vector_results, start=1):
        rrf_scores[chunk_indices[chunk.chunk_id]] += 1 / (60 + rank)

    indices = sorted(range(len(chunks)), key=lambda index: rrf_scores[index], reverse=True)[:k]
    return [(chunks[index], rrf_scores[index]) for index in indices]
