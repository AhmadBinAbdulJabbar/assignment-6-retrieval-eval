# AGENTS.md

## Project
Assignment 6: retrieval evaluation. This is a new repo built from a copy of my Assignment 5 RAG code. Read `PRD.md` and `PLAN.md` before changing anything.

## Rules
- Work through `PLAN.md` one step at a time. Stop after each step, show me what changed, and wait.
- Read the existing code first. Reuse it; do not rewrite or refactor it.
- v0 is the Assignment 5 retriever, unchanged: same chunking, embeddings and scoring.
- v1 makes exactly one change: hybrid search (BM25 + existing vector search). No reranker, no other tuning.
- No RAG frameworks (LangChain, LlamaIndex, etc.).
- Use `uv` for dependencies and running.
- Keep code small and plain. I must be able to explain every line.
- Never invent results, chunk ids or answers. Numbers come only from actually running the code.
- Do not change golden questions or expected chunk ids to improve a score.

## Secrets (an API key in Git history means zero marks)
- Keys are read from `.env` only. `.env` must be in `.gitignore` before the first commit.
- Never print, hardcode or commit a key.
- Before every commit and push, show me the staged file list and check it for secrets.
