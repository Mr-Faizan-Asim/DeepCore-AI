"""Tokenisation shared by the keyword index, the LSA embedder and the answerer."""

import re
from functools import lru_cache

import snowballstemmer

STOPWORDS = frozenset(
    """a about according after all also an and any are as at be because been before being
    but by can could did do does doing for from get had has have having he her his how i if
    in into is it its just me more most my no not of off on one only or other our out over
    own she should so some such than that the their them then there these they this those
    through to too under up us use used using very was we were what when where which while
    who whom whose why will with would you your""".split()
)

_STEMMER = snowballstemmer.stemmer("english")
_WORD = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    return _STEMMER.stemWord(word)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens without stopwords.

    Identifiers are indexed whole and in parts, so `RandomForestClassifier` is found
    by "random forest" and `read_csv` by "csv".
    """
    tokens = []
    for word in _WORD.findall(text):
        forms = [word]
        parts = _CAMEL.findall(word)
        if len(parts) > 1 and "." not in word:
            forms += parts
        for form in forms:
            form = form.lower()
            if form not in STOPWORDS and (len(form) > 1 or form.isdigit()):
                tokens.append(_stem(form))
    return tokens
