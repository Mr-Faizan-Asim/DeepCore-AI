"""Load and save film catalogues stored as JSON Lines."""

import json
from pathlib import Path

from .models import Film

BUILT_IN = Path(__file__).resolve().parent / "data" / "films.jsonl"


def load(path: Path = BUILT_IN) -> list[Film]:
    films = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                films.append(Film(**json.loads(line)))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}, line {number}: {error}") from error
    if not films:
        raise ValueError(f"{path} holds no films")
    return films


def save(films: list[Film], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for film in films:
            handle.write(json.dumps(film.to_dict(), ensure_ascii=False) + "\n")
