"""Evaluate the original vector retriever against a golden question set."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from rag.index import ensure_index
from rag.llm import embed_texts
from rag.retriever import search

K = 5
QUESTION_TYPES = {"direct", "paraphrase", "exact_term", "multi_part", "must_refuse"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate v0 retrieval recall@5.")
    parser.add_argument("-golden", required=True, help="Path to the golden question JSON file")
    return parser.parse_args()


def load_questions(path: Path) -> list[dict]:
    try:
        questions = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read golden questions from {path}: {error}") from error
    if not isinstance(questions, list) or not questions:
        raise ValueError("Golden file must contain a non-empty JSON array.")

    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Each golden question must be a JSON object.")
        required = {"id", "type", "question", "answer", "source", "chunk_ids"}
        missing = required - question.keys()
        if missing:
            raise ValueError(f"Golden question is missing fields: {', '.join(sorted(missing))}")
        if question["type"] not in QUESTION_TYPES:
            raise ValueError(f"{question['id']}: unsupported question type {question['type']!r}.")
        if not isinstance(question["question"], str) or not question["question"].strip():
            raise ValueError(f"{question['id']}: question text must not be empty.")
        if not isinstance(question["chunk_ids"], list):
            raise ValueError(f"{question['id']}: chunk_ids must be a JSON array.")
        if question["type"] == "must_refuse":
            if question["chunk_ids"] or question["source"] is not None or question["answer"] != "I don't know":
                raise ValueError(f"{question['id']}: must_refuse requires empty chunk_ids, null source, and answer \"I don't know\".")
        elif not question["chunk_ids"]:
            raise ValueError(f"{question['id']}: scored questions must list at least one expected chunk ID.")
    return questions


def main() -> int:
    load_dotenv()
    args = parse_args()
    try:
        questions = load_questions(Path(args.golden))
        chunks, vectors = ensure_index()
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    known_ids = {chunk.chunk_id for chunk in chunks}
    for question in questions:
        for chunk_id in question["chunk_ids"]:
            if chunk_id not in known_ids:
                print(
                    f"Error: {question['id']} references chunk ID {chunk_id!r}, "
                    "which is not in the index.",
                    file=sys.stderr,
                )
                return 1

    scored = [question for question in questions if question["type"] != "must_refuse"]
    if not scored:
        print("Error: golden file has no scored questions.", file=sys.stderr)
        return 1

    try:
        query_vectors = embed_texts(
            [question["question"].strip() for question in scored],
            kind="query",
        )
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    hits_by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    results: dict[str, tuple[bool, list[str]]] = {}
    for question, query_vector in zip(scored, query_vectors, strict=True):
        retrieved = search(query_vector, vectors, chunks, k=K)
        retrieved_ids = [chunk.chunk_id for chunk, _ in retrieved]
        hit = bool(set(question["chunk_ids"]) & set(retrieved_ids))
        counts = hits_by_type[question["type"]]
        counts[0] += int(hit)
        counts[1] += 1
        results[question["id"]] = hit, retrieved_ids

    hits = sum(hit for hit, _ in results.values())
    print(f"v0 recall@{K}: {hits}/{len(scored)} ({hits / len(scored):.1%})")
    print("By question type:")
    for question_type in ("direct", "paraphrase", "exact_term", "multi_part"):
        type_hits, type_total = hits_by_type[question_type]
        if type_total:
            print(f"  {question_type}: {type_hits}/{type_total} ({type_hits / type_total:.1%})")

    print("Per question:")
    for question in questions:
        if question["type"] == "must_refuse":
            print(f"  {question['id']} {question['type']}: v0=unscored")
            continue
        hit, retrieved_ids = results[question["id"]]
        top_ids = ", ".join(retrieved_ids)
        status = "hit" if hit else "miss"
        print(f"  {question['id']} {question['type']}: v0={status}; top5=[{top_ids}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
