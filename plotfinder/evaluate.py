"""Score plot search on eval/queries.json."""

import json
from pathlib import Path

from .query import QueryParser
from .search import FilmSearch

QUERIES = Path(__file__).resolve().parent / "eval" / "queries.json"


def evaluate(search: FilmSearch, split: str) -> dict:
    parser = QueryParser(search.films)
    rows = [r for r in json.loads(QUERIES.read_text(encoding="utf-8")) if r["split"] == split]
    ranks, missed, not_claimed, off_topic = [], [], 0, 0
    for row in rows:
        results = search.search(parser.parse(row["query"]), k=5)
        titles = [match.film.title for match in results.matches]
        if row["title"] is None:
            off_topic += 1
            sure = bool(titles) and results.confident
            not_claimed += not sure
            if sure:
                missed.append(f"{row['query']} -> should not be confident about {titles[0]}")
            continue
        rank = titles.index(row["title"]) + 1 if row["title"] in titles else None
        ranks.append(rank)
        if rank != 1:
            missed.append(f"{row['query']} -> wanted {row['title']}, got {titles[:2]}")
    return {
        "queries": len(ranks),
        "hit@1": sum(r == 1 for r in ranks) / len(ranks),
        "hit@5": sum(r is not None for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
        "off_topic_not_claimed": f"{not_claimed}/{off_topic}",
        "missed": missed,
    }
