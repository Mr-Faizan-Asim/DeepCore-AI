"""Measure retrieval and refusal on eval/questions.json."""

import json

from .pipeline import PACKAGE_DIR, RagPipeline

QUESTIONS = PACKAGE_DIR / "eval" / "questions.json"


def evaluate(pipeline: RagPipeline, split: str, mode: str = "hybrid", k: int = 8) -> dict:
    questions = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["split"] == split]
    ranks, misses, refused, answered_wrongly, unanswerable = [], [], 0, [], 0
    for item in questions:
        hits = pipeline.index.search(item["question"], k, mode)
        confident = max((h.coverage for h in hits), default=0) >= pipeline.min_coverage
        if not item["sources"]:
            unanswerable += 1
            refused += not confident
            if confident:
                answered_wrongly.append(item["question"])
            continue
        # A hit must be the right file AND contain the fact, not just the right file.
        rank = next(
            (r for r, h in enumerate(hits, 1)
             if h.chunk.source in item["sources"] and item["expect"].lower() in h.chunk.text.lower()),
            None,
        )
        if rank is None or not confident:
            misses.append(item["question"])
        ranks.append(rank if confident else None)
    return {
        "mode": mode,
        "answerable": len(ranks),
        "hit@1": sum(r == 1 for r in ranks) / len(ranks),
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / len(ranks),
        f"hit@{k}": sum(r is not None for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
        "refused": f"{refused}/{unanswerable}",
        "missed": misses,
        "should_have_refused": answered_wrongly,
    }
