"""Import the "TMDB 5000 Movie Dataset" from Kaggle (tmdb_5000_movies.csv and tmdb_5000_credits.csv)."""

import csv
import json
from pathlib import Path

from .models import GENRES, Film

_GENRE_NAMES = {"foreign": None, "tv movie": None}
CAST_SIZE = 5
MIN_VOTES = 200


def _names(cell: str) -> list[str]:
    return [entry["name"] for entry in json.loads(cell or "[]")]


def _credits(path: Path) -> dict[str, tuple[list[str], list[str]]]:
    credits = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            directors = [p["name"] for p in json.loads(row["crew"] or "[]") if p.get("job") == "Director"]
            credits[row["movie_id"]] = (directors, _names(row["cast"])[:CAST_SIZE])
    return credits


def read(movies: Path, credits: Path) -> tuple[list[Film], int]:
    """Return the films, and how many rows were skipped for lacking a plot, date or runtime."""
    csv.field_size_limit(10_000_000)  # some cast lists are very long
    people = _credits(credits)
    rows, skipped = [], 0
    with open(movies, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                genres = [g.lower() for g in _names(row["genres"])]
                directors, cast = people.get(row["id"], ([], []))
                film = Film(
                    title=row["title"].strip(),
                    year=int(row["release_date"][:4]),
                    directors=directors,
                    cast=cast,
                    genres=[g for g in genres if _GENRE_NAMES.get(g, g) in GENRES],
                    runtime=round(float(row["runtime"])),
                    plot=row["overview"].strip(),
                    keywords=_names(row["keywords"])[:12],
                )
            except ValueError:  # empty date, runtime or overview
                skipped += 1
                continue
            rows.append((film, float(row["vote_average"] or 0), float(row["vote_count"] or 0)))
    return _rated(rows), skipped


def _rated(rows: list[tuple[Film, float, float]]) -> list[Film]:
    """Pull ratings with few votes toward the average, so one 10/10 vote does not win."""
    votes = sum(count for _, _, count in rows)
    mean = sum(score * count for _, score, count in rows) / votes if votes else 0
    films, labels = [], set()
    for film, score, count in rows:
        if film.label in labels:
            continue
        labels.add(film.label)
        rating = (score * count + mean * MIN_VOTES) / (count + MIN_VOTES) if votes else None
        films.append(Film(**(film.to_dict() | {"rating": rating and round(rating, 2)})))
    return films
