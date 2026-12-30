"""Remember what was asked, so "something shorter" and "the second one" make sense."""

import re
from dataclasses import dataclass, replace

from . import answers
from .models import Film
from .query import NUMBER_WORDS, Filters, Query, QueryParser
from .search import FilmSearch, Results

_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "last": -1}
_REFERENCE = re.compile(
    rf"\b(?:the\s+)?(?:({'|'.join(_ORDINALS)})(?:\s+(?:one|film|movie))?|(?:number|no\.?|#)\s*(\d+|{'|'.join(NUMBER_WORDS)}))\b", re.I
)
_PRONOUN = re.compile(r"\b(?:it|that one|this one|that film|that movie|this film|this movie)\b", re.I)
_MORE = re.compile(
    r"^\W*(?:(?:show|give)(?: me)?\s+)?(?:some\s+|any\s+)?(?:more|others?|another(?: one)?|something else|anything else|"
    r"different ones?|next|seen (?:it|them|those|that)(?: all)?)(?:\s+(?:please|films?|movies?|ones?))*\W*$",
    re.I,
)
_REFINE = re.compile(
    r"^\W*(?:ok(?:ay)?\W+)?(?:but|and|only|just|not|no|nothing|without|except|make it|what about|how about|with|under|over|"
    r"less than|more than|from the|in the|before|after|also|instead)\b",
    re.I,
)
_COMPARE = re.compile(r"\b(shorter|longer|newer|more recent|older)\b(?!\s+than\b)", re.I)
_QUESTION = re.compile(r"^\W*(?:who|when|how|what|which|tell me|is|was)\b", re.I)


@dataclass(frozen=True)
class Reply:
    text: str
    query: Query
    results: Results | None = None  # None for a fact about one film


class Conversation:
    def __init__(self, search: FilmSearch, parser: QueryParser | None = None, llm=None):
        self.search, self.llm = search, llm
        self.parser = parser or QueryParser(search.films)
        self.query: Query | None = None
        self.shown: list[Film] = []        # the latest suggestions, in order
        self.seen: frozenset[str] = frozenset()  # everything suggested for this request

    def send(self, message: str) -> Reply:
        query, results, film = self.update(message)
        if film:
            return Reply(answers.fact(message, film), query)
        if not results.matches and _MORE.match(message) and self.shown:
            return Reply(answers.NOTHING_MORE, query, results)
        return Reply(answers.recommend(query, results, self.llm), query, results)

    def update(self, message: str) -> tuple[Query, Results | None, Film | None]:
        """Work out what is meant and remember it, without writing an answer."""
        query, keep_seen, film = self._understand(message)
        if film:
            self.shown = self.shown or [film]
            return query, None, film
        seen = self.seen if keep_seen else frozenset()
        results = self.search.search(query, seen=seen)
        if results.matches:  # a dead end should not wipe out what we were talking about
            self.query = query
            self.shown = [match.film for match in results.matches]
            self.seen = seen | {film.label for film in self.shown}
        return query, results, None

    def _understand(self, message: str) -> tuple[Query, bool, Film | None]:
        query = self.parser.parse(message)
        if query.title:
            return query, False, query.title
        if self.query is None or not self.shown:
            return query, False, None
        if _MORE.match(message):
            return replace(self.query, raw=message), True, None

        film = self._referred(message)
        if film and re.search(r"\b(?:like|similar)\b", message, re.I):
            return Query(message, "", query.filters, film, None, query.limit), False, None
        if _QUESTION.match(message) and not query.similar_to:
            film = film or (self.shown[0] if _PRONOUN.search(message) else None)
            if film:
                return query, False, film
        if query.similar_to:
            return query, False, None

        compared = self._compared(message)
        if compared:
            merged = self.query.filters.merge(query.filters).merge(compared)
            return replace(self.query, raw=message, filters=merged), False, None
        if _REFINE.match(message) and (query.filters != Filters() or query.text):
            text = " ".join(part for part in (self.query.text, query.text) if part)
            merged = self.query.filters.merge(query.filters)
            limit = query.limit or self.query.limit
            return replace(self.query, raw=message, text=text, filters=merged, limit=limit), False, None
        return query, False, None

    def _referred(self, message: str) -> Film | None:
        match = _REFERENCE.search(message)
        if not match:
            return None
        if match.group(1):
            number = _ORDINALS[match.group(1).lower()]
        else:
            number = NUMBER_WORDS.get(match.group(2).lower()) or int(match.group(2))
        number = len(self.shown) if number == -1 else number
        return self.shown[number - 1] if 1 <= number <= len(self.shown) else None

    def _compared(self, message: str) -> Filters | None:
        """Comparisons are made with the top suggestion."""
        match = _COMPARE.search(message)
        if not match:
            return None
        top, word = self.shown[0], match.group(1).lower()
        return {
            "shorter": Filters(max_runtime=top.runtime - 1),
            "longer": Filters(min_runtime=top.runtime + 1),
            "older": Filters(max_year=top.year - 1),
        }.get(word, Filters(min_year=top.year + 1))
