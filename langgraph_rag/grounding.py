"""Check that a generated answer stays inside the passages it was given."""

import re

_CITATION = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(%?)")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)


def _numbers(text: str) -> list[tuple[float, str, bool]]:
    """(value, as written, is a percentage) for each number in the text."""
    found = []
    for match in _NUMBER.finditer(text):
        written = match.group(0).rstrip("%")
        found.append((float(written.replace(",", "")), written, bool(match.group(1))))
    return found


def _decimals(written: str) -> int:
    return len(written.split(".")[1]) if "." in written else 0


def check(answer: str, passages: list[str], question: str = "") -> str:
    """Return "" when the answer is grounded, otherwise the reason it is not.

    Two rules, both cheap and deterministic:
    1. The answer cites at least one passage, and only passages that exist.
    2. Every number in the answer appears in a passage or in the question. A percentage may
       match a fraction ("97.13%" matches "0.9713"). Numbers are where invented facts hurt most.
    """
    cited = [int(n) for n in _CITATION.findall(answer)]
    if not cited:
        return "The answer cites no passage."
    unknown = sorted({n for n in cited if not 1 <= n <= len(passages)})
    if unknown:
        return f"The answer cites passages that do not exist: {unknown}."

    body = _LIST_MARKER.sub(" ", _CITATION.sub(" ", answer))
    known = [value for value, _, _ in _numbers(" ".join(passages) + " " + question)]
    missing = []
    for value, written, percent in _numbers(body):
        places = _decimals(written)
        if any(abs(value - k) < 1e-9 for k in known):
            continue
        if percent and any(round(k * 100, places) == value for k in known):
            continue
        missing.append(written + ("%" if percent else ""))
    if missing:
        return f"These numbers are not in the passages: {', '.join(missing)}."
    return ""
