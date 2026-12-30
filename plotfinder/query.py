"""Turn a request in plain English into filters, a reference film and search text.

"Funny films like Shrek from the 2000s under 100 minutes, not with Eddie Murphy" becomes
genre comedy, similar to Shrek, 2000 to 2009, at most 99 minutes, without Eddie Murphy.
"""

import re
import unicodedata
from dataclasses import dataclass, field, replace

from .models import Film

GENRE_WORDS = {
    "science fiction": "science fiction|sci-?fi|scifi",
    "horror": "horror|scary|frightening|spooky",
    "comedy": "comedy|comedies|funny|hilarious",
    "romance": "romance|romances|romantic|rom-?com",
    "animation": "animation|animated|cartoons?|anime",
    "family": "for (?:the )?kids|for children|for the family|family[- ]friendly|family (?=films?|movies?)|kids(?=\\W+(?:films?|movies?))",
    "action": "action",
    "adventure": "adventures?",
    "crime": "crime|gangster",
    "documentary": "documentary|documentaries",
    "drama": "dramas?",
    "fantasy": "fantasy|fantasies",
    "history": "historical",
    "music": "musicals?|(?<=not )music|(?<=no )music|music (?=films?|movies?)",
    "mystery": "mystery|mysteries|whodunit",
    "sport": "sports?",
    "thriller": "thrillers?",
    "war": "war (?=films?|movies?)",
    "western": "westerns?",
}
NUMBER_WORDS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten".split(), 1)}
DECADE_WORDS = {"fifties": 1950, "sixties": 1960, "seventies": 1970, "eighties": 1980, "nineties": 1990}

_NEGATION = r"(?:not|no|nothing|without|except|avoid|isn't|never|don't want)(?:\s+(?:too|a|an|any|by|with|from|directed by|starring))*\s+"
_FILLER = re.compile(
    r"\b(?:please|recommend|suggest|show|find|give|tell|looking|want|watch|see|something|anything|some|films?|movies?|"
    r"flicks?|pictures?|good|great|best|one where|the one|there is|a story|really|maybe|also|but|made|released|"
    r"called|named|me|i|i'm|im|for|tonight|set|about)\b",
    re.I,
)


@dataclass(frozen=True)
class Filters:
    genres: frozenset[str] = frozenset()
    without_genres: frozenset[str] = frozenset()
    people: tuple[frozenset[str], ...] = ()  # one group per mention, any name in a group will do
    without_people: frozenset[str] = frozenset()
    min_year: int | None = None
    max_year: int | None = None
    min_runtime: int | None = None
    max_runtime: int | None = None

    def match(self, film: Film) -> bool:
        people = set(film.people)
        return (
            self.genres <= set(film.genres)
            and not self.without_genres & set(film.genres)
            and all(group & people for group in self.people)
            and not self.without_people & people
            and (self.min_year is None or film.year >= self.min_year)
            and (self.max_year is None or film.year <= self.max_year)
            and (self.min_runtime is None or film.runtime >= self.min_runtime)
            and (self.max_runtime is None or film.runtime <= self.max_runtime)
        )

    def merge(self, newer: "Filters") -> "Filters":
        """Add another request's filters. The newer request wins where they conflict."""
        genres = (self.genres - newer.without_genres) | newer.genres
        dropped = {name for name in newer.without_people}
        years = newer if (newer.min_year, newer.max_year) != (None, None) else self
        runtime = newer if (newer.min_runtime, newer.max_runtime) != (None, None) else self
        return Filters(
            genres,
            (self.without_genres - newer.genres) | newer.without_genres,
            tuple(g for g in self.people if not g & dropped) + tuple(g for g in newer.people if g not in self.people),
            (self.without_people - frozenset().union(*newer.people)) | newer.without_people,
            years.min_year,
            years.max_year,
            runtime.min_runtime,
            runtime.max_runtime,
        )

    def describe(self) -> list[str]:
        parts = [genre for genre in sorted(self.genres)]
        parts += [f"no {genre}" for genre in sorted(self.without_genres)]
        parts += ["with " + " or ".join(sorted(group)) for group in self.people]
        parts += [f"without {name}" for name in sorted(self.without_people)]
        if self.min_year is not None and self.max_year is not None:
            parts.append(str(self.min_year) if self.min_year == self.max_year else f"{self.min_year} to {self.max_year}")
        elif self.min_year is not None:
            parts.append(f"{self.min_year} or later")
        elif self.max_year is not None:
            parts.append(f"{self.max_year} or earlier")
        if self.min_runtime is not None:
            parts.append(f"at least {self.min_runtime} minutes")
        if self.max_runtime is not None:
            parts.append(f"at most {self.max_runtime} minutes")
        return parts


@dataclass(frozen=True)
class Query:
    raw: str
    text: str  # what is left to search for once filters are removed
    filters: Filters = field(default_factory=Filters)
    similar_to: Film | None = None
    title: Film | None = None  # a film the request is about, as in "who directed Heat?"
    limit: int | None = None


def fold(text: str) -> str:
    """Lowercase without accents or curly quotes. Keeps the length of ordinary text."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


class QueryParser:
    def __init__(self, films: list[Film]):
        self.films = films
        self.titles: dict[str, Film] = {}
        for film in sorted(films, key=lambda f: f.year):  # the newest film wins a shared title
            for name in self._title_forms(film.title):
                self.titles[name] = film
        self.names: dict[str, set[str]] = {}
        self.surnames: dict[str, set[str]] = {}
        for film in films:
            for person in film.people:
                self.names.setdefault(fold(person), set()).add(person)
                parts = fold(person).split()
                if len(parts) > 1 and len(parts[-1]) > 2:
                    self.surnames.setdefault(parts[-1], set()).add(person)

    @staticmethod
    def _title_forms(title: str) -> set[str]:
        full = fold(title).strip(" .")
        forms = {full}
        if full.startswith("the ") and " " in full[4:]:
            forms.add(full[4:])
        if ": " in full:  # "Fellowship of the Ring", "Terminator 2"
            forms |= {part.removeprefix("the ") for part in full.split(": ") if len(part.split()) > 1}
        return forms

    def parse(self, raw: str) -> Query:
        # `text` keeps the user's capitals. Every phrase that is understood is cut out of it.
        text = " ".join(raw.replace("\u2019", "'").split())
        similar, title, text = self._film(text)
        limit, text = self._limit(text)
        years, text = self._years(text)
        runtime, text = self._runtime(text)
        without_people, people, text = self._people(text)
        without_genres, genres, text = self._genres(text)
        filters = Filters(genres, without_genres, people, without_people, *years, *runtime)
        text = " ".join(_FILLER.sub(" ", text).split()).strip(" ,.?!")
        return Query(raw, text if re.search(r"\w", text) else "", filters, similar, title, limit)

    # Each step returns what it found and the text without the phrase it used.

    def _film(self, text: str):
        folded = fold(text)
        if len(folded) != len(text):
            text = folded
        for name in sorted(self.titles, key=len, reverse=True):
            if name not in folded:
                continue
            for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", folded):
                start, end = match.span()
                before = folded[:start].rstrip(" \"'")
                before = re.sub(r"\s*\bthe$", "", before)
                rest = f"{text[:start]} {text[end:]}"
                cue = re.search(r"(?:\blike|\bsimilar to|\bas good as|\bin the style of|\bloved|\bliked|\benjoyed|\breminds me of)$", before)
                # "a dog like her" is not about the film Her, so short common titles need capitals.
                named = text[start:end][:1].isupper() or text[start:end][:1].isdigit() or " " in name
                if cue and named:
                    return self.titles[name], None, f"{text[:cue.start()]} {text[end:]}"
                quoted = text[max(0, start - 1) : start] in ("'", '"') and start > 0
                whole = folded.strip(" ?.!\"'") == name
                question = re.match(r"\s*(?:who|when|how long|what|is|tell me about|which)\b", folded)
                if whole or quoted or (named and question and start > 0):
                    return None, self.titles[name], rest
        return None, None, text

    @staticmethod
    def _limit(text: str):
        words = "|".join(NUMBER_WORDS)
        match = re.search(
            rf"\b(?:top\s+(\d+|{words})|(\d{{1,2}}|{words})(?=\s+(?:\w+\s+){{0,2}}(?:films|movies|recommendations|suggestions)\b))",
            text,
            re.I,
        )
        if not match:
            return None, text
        value = (match.group(1) or match.group(2)).lower()
        number = NUMBER_WORDS.get(value) or int(value)
        return min(max(number, 1), 20), text[: match.start()] + " " + text[match.end() :]

    @staticmethod
    def _years(text: str):
        year = r"((?:18|19|20)\d\d)"
        decade = r"(?:the\s+)?(?:early\s+|late\s+)?(?:((?:18|19|20)\d)0'?s|'?([2-9])0'?s|(" + "|".join(DECADE_WORDS) + r"))\b"

        def first_year(m, i=1):
            if m.group(i):
                return int(m.group(i)) * 10
            if m.group(i + 1):
                return 1900 + int(m.group(i + 1)) * 10
            return DECADE_WORDS[m.group(i + 2).lower()]

        def cut(m):
            return text[: m.start()] + " " + text[m.end() :]

        if m := re.search(rf"\b(?:between|from)\s+{year}\s+(?:and|to|until|-)\s+{year}\b|\b{year}\s*-\s*{year}\b", text, re.I):
            low, high = sorted(int(g) for g in m.groups() if g)
            return (low, high), cut(m)
        for pattern, build in (
            (r"\b(?:before|older than|earlier than|pre)[\s-]+", lambda first, _: (None, first - 1)),
            (r"\b(?:after|newer than|later than|post)[\s-]+", lambda _, last: (last + 1, None)),
            (r"\bsince\s+", lambda first, _: (first, None)),
            (r"\b(?:(?:from|in|during|of)\s+)?", lambda first, last: (first, last)),
        ):
            if m := re.search(pattern + decade, text, re.I):
                first = first_year(m)
                return build(first, first + 9), cut(m)
            # A bare number such as "1917" could be a title, so a plain year needs "from" or "in".
            plain = pattern if not pattern.endswith(")?") else r"\b(?:from|in|during|of)\s+"
            if m := re.search(plain + year + r"\b", text, re.I):
                return build(int(m.group(1)), int(m.group(1))), cut(m)
        return (None, None), text

    @staticmethod
    def _runtime(text: str):
        amount = r"(\d+(?:\.\d+)?|an|a|one|two|three|four)(\s+and\s+a\s+half)?\s*(hours?|hrs?|h|minutes?|mins?|m)\b(\s+and\s+a\s+half)?"
        for words, longer in (
            (r"(?:under|below|less than|shorter than|no longer than|no more than|at most|within|max(?:imum)?)", False),
            (r"(?:over|above|more than|longer than|at least|min(?:imum)?)", True),
        ):
            if m := re.search(rf"\b(?:that (?:is|are)\s+)?({words})\s+{amount}(?:\s+long)?", text, re.I):
                raw = m.group(2).lower()
                value = 1.0 if raw in ("a", "an") else float(NUMBER_WORDS.get(raw, 0) or raw)
                value += 0.5 if m.group(3) or m.group(5) else 0
                minutes = round(value * 60) if m.group(4).lower().startswith("h") else round(value)
                inclusive = m.group(1).lower().startswith(("no ", "at ", "within", "max", "min"))
                rest = text[: m.start()] + " " + text[m.end() :]
                if longer:
                    return (minutes if inclusive else minutes + 1, None), rest
                return (None, minutes if inclusive else minutes - 1), rest
        return (None, None), text

    def _people(self, text: str):
        wanted, unwanted = [], set()

        def take(match, names):
            nonlocal text
            start = match.start()
            negative = re.search(_NEGATION + "$", text[:start], re.I)
            lead = negative or re.search(r"(?:\b(?:directed by|by|with|starring|featuring|and|or)\s+)$", text[:start], re.I)
            if negative:
                unwanted.update(names)
            else:
                wanted.append(frozenset(names))
            text = text[: lead.start() if lead else start] + " " + text[match.end() :]

        folded = fold(text)
        for name in sorted((n for n in self.names if n in folded), key=len, reverse=True):
            if len(fold(text)) == len(text) and (m := re.search(rf"(?<!\w){re.escape(name)}(?:'s)?(?!\w)", fold(text))):
                take(m, self.names[name])
        # A surname alone counts only where a person is expected: "by Nolan", "Tarantino films".
        searching = True
        while searching:
            searching = False
            for m in re.finditer(r"(?<!\w)([^\W\d_]{3,})(?:'s)?(?!\w)", text):
                names = self.surnames.get(fold(m.group(1)))
                if not names:
                    continue
                before, after = text[: m.start()], text[m.end() :]
                strong = re.search(r"\b(?:by|starring|featuring)\s+$", before, re.I)
                weak = m.group(1)[0].isupper() and (
                    re.search(rf"(?:\bwith\s+|{_NEGATION})$", before, re.I)
                    or re.match(r"\s+(?:films?|movies?|flicks?)\b", after, re.I)
                )
                if strong or weak:
                    take(m, names)
                    searching = True
                    break
        return frozenset(unwanted), tuple(wanted), text

    @staticmethod
    def _genres(text: str):
        wanted, unwanted = set(), set()
        for genre, words in GENRE_WORDS.items():
            pattern = re.compile(rf"(?P<no>\b{_NEGATION})?(?<!\w)(?:{words})(?!\w)|\bnon-(?:{words})\b", re.I)
            while m := pattern.search(text):
                negative = m.group("no") or m.group(0).lower().startswith("non-")
                (unwanted if negative else wanted).add(genre)
                text = text[: m.start()] + " " + text[m.end() :]
        return frozenset(unwanted), frozenset(wanted - unwanted), text


def without(filters: Filters, *names: str) -> Filters:
    """Copy of the filters with the named fields cleared."""
    return replace(filters, **{name: None for name in names})
