# PRD: Retrieval evaluation

## Goal
Measure recall@5 of my Assignment 5 retriever, change one thing, and measure again.

## Deliverables

### 1. golden.json
20 questions. Mix: 6 `direct`, 5 `paraphrase`, 3 `exact_term`, 3 `multi_part`, 3 `must_refuse`.

```json
[
  {"id": "q01", "type": "direct", "question": "...", "answer": "...",
   "source": "file name", "chunk_ids": ["real id from the index"]}
]
```

`must_refuse` entries have `"chunk_ids": []`, `"source": null`, answer `"I don't know"`.
10 questions come straight from the documents and 10 are in my own words.

### 2. eval.py
- Command: `uv run eval.py -golden golden.json`
- Runs v0 and v1 on the same questions with k = 5.
- recall@5 = questions with at least one expected chunk in the top 5, divided by scored questions.
- `must_refuse` questions are excluded from recall (17 scored).
- Prints both scores and, per question, id, type and hit/miss for v0 and v1.
- Fails with a clear message if a chunk id in golden.json is not in the index.

### 3. v1 retriever
- BM25 keyword search (`rank-bm25`) over the same chunks.
- Merge the BM25 and vector rankings with reciprocal rank fusion: score = sum of 1 / (60 + rank).
- Return the top 5. v0 stays available and unchanged.

### 4. README.md
About one page: how to run, a table with v0 and v1 (overall and by question type), which questions changed, and 2–3 sentences on why the number moved or did not. State that a multi-part question counts as a hit if any expected chunk is retrieved.

## Out of scope
Reranking, LLM faithfulness judge, UI, changes to chunking.
