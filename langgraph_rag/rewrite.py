"""Query rewriting that needs no model: follow-ups, spelling and short forms.

The graph uses these when no LLM is configured. With an LLM, the LLM rewrites instead and
these stay as the fallback when it fails.
"""

import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from rag_pipeline.index import HybridIndex
from rag_pipeline.text import tokenize

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")

# Words that point back to the previous turn. Most are stopwords, so they add nothing to search.
_FOLLOW_UP = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|same|above|previous|former|latter)\b"
    r"|^\s*(and|also|what about|how about)\b",
    re.IGNORECASE,
)

# Short forms people type, and the words the notebooks use instead.
SHORT_FORMS = {
    "lr": "learning rate",
    "acc": "accuracy",
    "nn": "neural network",
    "cnn": "convolutional neural network",
    "tb": "tuberculosis",
    "xai": "explainable",
    "eda": "exploratory data analysis",
    "pca": "principal component analysis",
    "svm": "support vector machine",
    "rf": "random forest",
    "knn": "nearest neighbors",
    "nlp": "natural language processing",
    "bs": "batch size",
    "xray": "x-ray",
    "xrays": "x-ray",
    "finetune": "fine-tune",
    "finetuned": "fine-tuned",
    "finetuning": "fine-tuning",
}


# American and British spellings: (ending, replacement). Tried in both directions.
_SPELLINGS = [
    ("or", "our"), ("ors", "ours"),
    ("ize", "ise"), ("izes", "ises"), ("ized", "ised"), ("izing", "ising"), ("izer", "iser"),
    ("ization", "isation"), ("izations", "isations"),
    ("yze", "yse"), ("yzed", "ysed"), ("yzing", "ysing"),
    ("eling", "elling"), ("eled", "elled"), ("eler", "eller"),
    ("er", "re"), ("ers", "res"), ("og", "ogue"), ("ense", "ence"),
]
_SPELLINGS += [(b, a) for a, b in _SPELLINGS]

# Edit-distance correction only for long words: short real words are too often one letter
# away from other real words ("boots" and "bool", "winter" and "winner"). Two edits are allowed
# from LONG_TYPO_LENGTH letters; below that they turn real words into others ("detector" and
# "director").
MIN_TYPO_LENGTH = 7
LONG_TYPO_LENGTH = 10


def spellings(word: str) -> list[str]:
    """Other spellings of an English word: "tumor" -> ["tumour"], "modelling" -> ["modeling"]."""
    variants = [word[: -len(end)] + other for end, other in _SPELLINGS if word.endswith(end) and len(word) > len(end) + 2]
    return variants + (["grey"] if word == "gray" else ["gray"] if word == "grey" else [])


def is_follow_up(question: str) -> bool:
    """True when the question leans on the previous turn ("what accuracy did it get?")."""
    return bool(_FOLLOW_UP.search(question))


def title_words(source: str) -> str:
    """A file's name as words: "llm-daigt-excluded-prompts.ipynb" -> "llm daigt excluded prompts"."""
    path = PurePosixPath(source)
    name = path.stem if path.suffix in {".ipynb", ".py", ".md", ".txt", ".csv", ".pdf"} else path.name
    return " ".join(re.split(r"[\W_]+", name)).strip()


def standalone(question: str, history: list[dict]) -> str:
    """Make a follow-up searchable on its own.

    The index scores words from a file's title per file, and the other words per passage. So a
    follow-up gets the title of the file the last answer came from, which selects that file,
    while its own words select the passage. Without such a file, the previous query is joined.
    """
    if not history or not is_follow_up(question):
        return question
    previous = history[-1]
    if previous.get("sources"):
        return f"{question} {title_words(previous['sources'][0])}"
    return f"{previous['query']} {question}"


def _distance(a: str, b: str, limit: int) -> int:
    """Edit distance counting a swap of neighbouring letters as one edit. Stops past `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    rows = [list(range(len(b) + 1))]
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            cost = min(rows[-1][j] + 1, row[j - 1] + 1, rows[-1][j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cost = min(cost, rows[-2][j - 2] + 1)
            row.append(cost)
        if min(row) > limit:
            return limit + 1
        rows = [rows[-1], row]
    return rows[-1][-1]


class VocabularyRewriter:
    """Fixes words the index has never seen, so the search can find what they mean.

    Short forms are spelled out ("lr" -> "lr learning rate"), American and British
    spellings are swapped ("tumor" -> "tumour"), and long misspelt words move to the nearest
    word written in the corpus ("acuracy" -> "accuracy"). Anything else is kept as typed,
    so an off-topic question stays off-topic and is still refused.
    """

    def __init__(self, index: HybridIndex):
        self.index = index
        self.known = set(index.bm25.postings)
        self._words: Counter | None = None
        self._by_length: dict[int, list[str]] = defaultdict(list)

    @property
    def words(self) -> Counter:
        """How often each word is written in the corpus, lowercased."""
        if self._words is None:
            self._words = Counter(
                word.lower() for chunk in self.index.chunks for word in _WORD.findall(chunk.indexed_text)
            )
            for word in self._words:
                self._by_length[len(word)].append(word)
        return self._words

    def nearest(self, word: str) -> str | None:
        """The most frequent corpus word within one edit (two for long words), or None."""
        limit = 2 if len(word) >= LONG_TYPO_LENGTH else 1
        counts, best, best_key = self.words, None, None
        for length in range(len(word) - limit, len(word) + limit + 1):
            for candidate in self._by_length.get(length, ()):
                # Typos rarely change the first letter. Words written once may be typos themselves.
                if candidate[0] != word[0] or counts[candidate] < 2:
                    continue
                distance = _distance(word, candidate, limit)
                if distance <= limit:
                    key = (distance, -counts[candidate])
                    if best_key is None or key < best_key:
                        best, best_key = candidate, key
        return best

    def rewrite(self, query: str) -> str:
        """Return the query with short forms spelled out and unknown words corrected."""

        def fix(match: re.Match) -> str:
            word = match.group(0)
            lower = word.lower()
            if lower in SHORT_FORMS:
                return f"{word} {SHORT_FORMS[lower]}"
            tokens = tokenize(lower)
            if len(tokens) != 1 or tokens[0] in self.known:
                return word
            for variant in spellings(lower):
                if set(tokenize(variant)) <= self.known:
                    return variant
            best = self.nearest(lower) if len(word) >= MIN_TYPO_LENGTH else None
            return best or word

        return _WORD.sub(fix, query)
