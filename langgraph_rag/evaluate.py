"""Score the graph and the plain pipeline on the same questions.

A hit means the passages given to the answer step include the right file and the passage that
holds the fact. Off-topic questions should be refused.
"""

import json
from pathlib import Path

from rag_pipeline.evaluate import QUESTIONS as PIPELINE_QUESTIONS
from rag_pipeline.index import Hit, HybridIndex

from .graph import RagGraph

QUESTIONS = Path(__file__).resolve().parent / "eval" / "questions.json"


def _hit(item: dict, hits: list[Hit]) -> bool:
    return any(
        h.chunk.source in item["sources"] and item["expect"].lower() in h.chunk.text.lower() for h in hits
    )


def _score(results: list[tuple[dict, bool, list[Hit]]]) -> dict:
    answerable = [(item, found, hits) for item, found, hits in results if item["sources"]]
    off_topic = [found for item, found, _ in results if not item["sources"]]
    score = {"questions": len(results)}
    if answerable:
        score["hit"] = sum(found and _hit(item, hits) for item, found, hits in answerable) / len(answerable)
    if off_topic:
        score["refused"] = f"{sum(not found for found in off_topic)}/{len(off_topic)}"
    return score


def baseline(index: HybridIndex, items: list[dict], k: int = 8, min_coverage: float = 0.3) -> dict:
    """rag_pipeline's behaviour: one hybrid search, refused below the coverage threshold."""
    results = []
    for item in items:
        hits = index.search(item["question"], k)
        results.append((item, max((h.coverage for h in hits), default=0) >= min_coverage, hits))
    return _score(results)


def graph(rag: RagGraph, items: list[dict]) -> dict:
    results, rewritten = [], 0
    for item in items:
        answer = rag.ask(item["question"])
        rewritten += answer.query != answer.question
        results.append((item, answer.found, answer.hits))
    return _score(results) | {"rewritten": rewritten}


def conversations(rag: RagGraph, items: list[dict], memory: bool) -> dict:
    """Score each conversation's second turn, asked after the first or on its own."""
    results = []
    for item in items:
        first, second = item["turns"]
        thread = rag.ask(first).thread_id if memory else None
        answer = rag.ask(second, thread)
        results.append((item, answer.found, answer.hits))
    return _score(results)


def run(rag: RagGraph) -> list[tuple[str, str, dict]]:
    """(question set, system, score) rows for every question set."""
    pipeline_items = json.loads(PIPELINE_QUESTIONS.read_text(encoding="utf-8"))
    extra = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    rows = []
    for split in ("dev", "test"):
        items = [q for q in pipeline_items if q["split"] == split]
        rows.append((split, "rag_pipeline", baseline(rag.index, items)))
        rows.append((split, "langgraph_rag", graph(rag, items)))
    rows.append(("variants", "rag_pipeline", baseline(rag.index, extra["variants"])))
    rows.append(("variants", "langgraph_rag", graph(rag, extra["variants"])))
    second_turns = [{"question": c["turns"][1], **c} for c in extra["conversations"]]
    rows.append(("follow-ups", "rag_pipeline", baseline(rag.index, second_turns)))
    rows.append(("follow-ups", "langgraph_rag, no memory", conversations(rag, extra["conversations"], False)))
    rows.append(("follow-ups", "langgraph_rag", conversations(rag, extra["conversations"], True)))
    return rows
