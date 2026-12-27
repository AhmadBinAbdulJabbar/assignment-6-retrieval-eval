"""Tests for cosine-style top-k retrieval."""

import numpy as np

from rag.retriever import hybrid_search, search
from rag.schemas import Chunk


def test_nearest_vector_wins_and_scores_are_sorted():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]])
    chunks = [Chunk(chunk_id="a#000", source_file="a.md", index=0, text="a"), Chunk(chunk_id="b#000", source_file="b.md", index=0, text="b"), Chunk(chunk_id="c#000", source_file="c.md", index=0, text="c")]
    results = search(np.array([1.0, 0.0]), vectors, chunks, k=3)
    assert results[0][0].chunk_id == "a#000"
    assert results[0][1] >= results[1][1] >= results[2][1]


def test_k_larger_than_chunks_is_handled():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
    chunks = [Chunk(chunk_id="a#000", source_file="a.md", index=0, text="a"), Chunk(chunk_id="b#000", source_file="b.md", index=0, text="b")]
    assert len(search(np.array([1.0, 0.0]), vectors, chunks, k=10)) == 2


def test_hybrid_search_combines_vector_and_bm25_rankings():
    chunks = [
        Chunk(chunk_id="a#000", source_file="a.md", index=0, text="apple orchard"),
        Chunk(chunk_id="b#000", source_file="b.md", index=0, text="rare quartz mineral"),
        Chunk(chunk_id="c#000", source_file="c.md", index=0, text="orange grove"),
    ]
    vectors = np.array([[0.8, 0.2], [0.6, 0.4], [1.0, 0.0]])
    results = hybrid_search("quartz", np.array([1.0, 0.0]), vectors, chunks, k=3)

    assert results[0][0].chunk_id == "b#000"
    assert np.isclose(results[0][1], 1 / 61 + 1 / 63)
    assert {chunk.chunk_id for chunk, _ in results} == {"a#000", "b#000", "c#000"}


def test_hybrid_search_returns_empty_for_non_positive_k():
    chunks = [Chunk(chunk_id="a#000", source_file="a.md", index=0, text="apple")]
    assert hybrid_search("apple", np.array([1.0]), np.array([[1.0]]), chunks, k=0) == []
