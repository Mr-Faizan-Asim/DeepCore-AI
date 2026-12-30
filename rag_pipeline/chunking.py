"""Split sections into overlapping chunks on line boundaries."""

import hashlib
from dataclasses import asdict, dataclass

from .loaders import Section


@dataclass
class Chunk:
    source: str
    location: str
    heading: str
    text: str

    @property
    def indexed_text(self) -> str:
        """Text used for passage search. The file name is scored separately, per document."""
        return f"{self.heading}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def _split(text: str, size: int, overlap: int) -> list[str]:
    lines = []
    for line in text.strip().splitlines():
        lines += [line[i : i + size] for i in range(0, len(line), size)] or [""]
    pieces, current, length = [], [], 0
    for line in lines:
        if current and length + len(line) + 1 > size:
            pieces.append("\n".join(current))
            tail, tail_length = [], 0
            for previous in reversed(current):
                if tail_length + len(previous) + 1 > overlap:
                    break
                tail.insert(0, previous)
                tail_length += len(previous) + 1
            # Drop the overlap when it would not leave room for the next line.
            current, length = (tail, tail_length) if tail_length + len(line) + 1 <= size else ([], 0)
        current.append(line)
        length += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    return [piece for piece in pieces if piece.strip()]


def _merge_small(sections: list[Section], size: int) -> list[Section]:
    """Join neighbouring notebook cells until they fill a chunk.

    Many cells hold a single line. Indexed alone they match on their filename only and
    crowd out the cells that hold the answer.
    """
    merged: list[Section] = []
    for section in sections:
        last = merged[-1] if merged else None
        joinable = (
            last is not None
            and last.source == section.source
            and last.location.startswith("cell")
            and section.location.startswith("cell")
            and len(last.text) + len(section.text) + 2 <= size
            # A new heading starts a new chunk once the current one has some substance.
            and (last.heading == section.heading or len(last.text) < size // 3)
        )
        if joinable:
            first = last.location.split()[1].split("-")[0]
            merged[-1] = Section(
                last.source,
                f"cells {first}-{section.location.split()[1]}",
                last.heading or section.heading,
                f"{last.text}\n\n{section.text}",
            )
        else:
            merged.append(section)
    return merged


def chunk_sections(sections: list[Section], size: int = 900, overlap: int = 150) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    chunks, seen = [], set()
    for section in _merge_small(sections, size):
        for piece in _split(section.text, size, overlap):
            digest = hashlib.sha256(" ".join(piece.split()).encode()).hexdigest()
            if digest in seen:  # the repo holds near-copies of some notebooks
                continue
            seen.add(digest)
            chunks.append(Chunk(section.source, section.location, section.heading, piece))
    return chunks
