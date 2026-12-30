"""Search and recommendation over a film catalogue.

Uses the BM25 index and embedders from rag_pipeline. Films are short, so one film is one passage.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from rag_pipeline.embedders import EMBEDDERS
from rag_pipeline.index import Bm25
from rag_pipeline.text import tokenize

from .models import Film
from .query import Filters, Query, without
from .synonyms import related

SYNONYM_WEIGHT = 0.7


@dataclass(frozen=True)
class Match:
    film: Film
    score: float
    shared: tuple[str, ...] = ()  # keywords the film has in common with the request


@dataclass(frozen=True)
class Results:
    matches: list[Match]
    filters: Filters            # the filters that were actually used
    relaxed: tuple[str, ...] = ()  # filters dropped because nothing matched them
    confident: bool = True         # False when only a small part of the description matched


def _scale(scores: np.ndarray) -> np.ndarray:
    scores = np.clip(scores, 0, None)
    return scores / scores.max() if scores.max() > 0 else scores


class FilmSearch:
    def __init__(self, films: list[Film], embedder: str = "lsa", min_coverage: float = 0.25):
        self.films = films
        self.min_coverage = min_coverage
        texts = [film.search_text for film in films]
        self.bm25 = Bm25(texts)
        self.tokens = [set(tokenize(text)) for text in texts]
        self.embedder = EMBEDDERS[embedder]()
        self.embedder.fit(texts)
        self.vectors = self.embedder.encode(texts)
        self.keyword_counts = Counter(keyword for film in films for keyword in set(film.keywords))
        self.position = {film.label: i for i, film in enumerate(films)}

    def search(self, query: Query, k: int = 5, seen: frozenset[str] = frozenset()) -> Results:
        """Films for a request. Labels in `seen` are left out.

        Filters are only relaxed for a first answer. Someone asking for more wants the same kind.
        """
        text, coverage = self._text_scores(query.text)
        relevance = self._relevance(query, text)
        if relevance is None:
            return Results([], query.filters)
        # Without any description there is nothing to be unsure about.
        confident = not query.text or coverage >= self.min_coverage
        excluded = set(seen)
        if query.similar_to:
            excluded.add(query.similar_to.label)
        for filters, relaxed in [(query.filters, ())] if seen else self._attempts(query.filters):
            allowed = [
                i for i, film in enumerate(self.films)
                if film.label not in excluded and relevance[i] > 0 and filters.match(film)
            ]
            if allowed:
                chosen = self._diverse(allowed, relevance, query.limit or k, bool(query.text))
                matches = [Match(self.films[i], float(relevance[i]), self._shared(query, i)) for i in chosen]
                return Results(matches, filters, relaxed, confident)
        return Results([], query.filters)

    @staticmethod
    def _attempts(filters: Filters):
        """The full request first, then without the runtime, then without the years as well."""
        yield filters, ()
        relaxed, dropped = filters, ()
        for name, low, high in (("runtime", "min_runtime", "max_runtime"), ("years", "min_year", "max_year")):
            if getattr(relaxed, low) is not None or getattr(relaxed, high) is not None:
                relaxed, dropped = without(relaxed, low, high), dropped + (name,)
                yield relaxed, dropped

    def _relevance(self, query: Query, text: np.ndarray | None) -> np.ndarray | None:
        """A score per film, or None when the request matches nothing in the catalogue."""
        if query.text and text is None and not query.similar_to and query.filters == Filters():
            return None
        parts = [] if text is None else [text]
        if query.similar_to:
            parts.append(self._similarity(self.position[query.similar_to.label]))
        if parts:
            return sum(parts)
        if query.filters == Filters():
            return None
        # Only filters: every match is equally relevant, so better rated and newer films go first.
        ratings = np.array([film.rating if film.rating is not None else 5.0 for film in self.films])
        years = np.array([film.year for film in self.films], dtype=float)
        return ratings + (years - years.min() + 1) / 1000

    def _text_scores(self, text: str) -> tuple[np.ndarray | None, float]:
        """Scores for a description, and how much of it the best film covers (0 to 1)."""
        tokens = set(tokenize(text))
        keyword, covered, total = np.zeros(len(self.films)), np.zeros(len(self.films)), 0.0
        for token in tokens:
            scores = self.bm25.token_scores(token)
            idf = self.bm25.idf(token)
            present = (scores > 0) * idf
            for word in related(token):
                other = SYNONYM_WEIGHT * self.bm25.token_scores(word)
                scores = np.maximum(scores, other)
                present = np.maximum(present, (other > 0) * SYNONYM_WEIGHT * idf)
            keyword += scores
            covered += present
            total += idf
        if not keyword.any():
            return None, 0.0
        dense = self.vectors @ self.embedder.encode([text])[0]
        return _scale(keyword) + self.embedder.weight * _scale(dense), float(covered.max() / total)

    def _similarity(self, i: int) -> np.ndarray:
        """How alike two films are: keywords, genres and director count more than plot wording."""
        film = self.films[i]
        scores = _scale(self.vectors @ self.vectors[i]) * 0.5
        rare = np.array([self._keyword_overlap(film, other) for other in self.films])
        genres = np.array([
            len(set(film.genres) & set(o.genres)) / len(set(film.genres) | set(o.genres) or {""}) for o in self.films
        ])
        director = np.array([bool(set(film.directors) & set(o.directors)) for o in self.films], dtype=float)
        rare[i] = 0  # the film itself would set the scale
        return scores + _scale(rare) + 0.6 * genres + 0.15 * director

    def _keyword_overlap(self, film: Film, other: Film) -> float:
        common = set(film.keywords) & set(other.keywords)
        return sum(self.keyword_counts[k] ** -0.5 for k in common)

    def _shared(self, query: Query, i: int) -> tuple[str, ...]:
        wanted = set(tokenize(query.text))
        reference = set(query.similar_to.keywords) if query.similar_to else set()
        return tuple(k for k in self.films[i].keywords if k in reference or wanted & set(tokenize(k)))

    def _diverse(self, allowed: list[int], relevance: np.ndarray, k: int, exact: bool) -> list[int]:
        """Maximal marginal relevance, so five suggestions are not five of the same film.

        A description usually points at one film, so relevance counts for more there.
        """
        trade = 0.9 if exact else 0.75
        top = max(relevance[i] for i in allowed)
        pool = sorted(allowed, key=lambda i: (-relevance[i], i))[: max(30, k)]
        chosen = [pool.pop(0)]
        while pool and len(chosen) < k:
            closest = (self.vectors[pool] @ self.vectors[chosen].T).max(axis=1)
            values = [trade * relevance[i] / top - (1 - trade) * c for i, c in zip(pool, closest)]
            chosen.append(pool.pop(int(np.argmax(values))))
        return chosen
