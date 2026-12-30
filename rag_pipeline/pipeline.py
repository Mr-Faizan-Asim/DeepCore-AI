"""The pipeline: load, chunk, embed, index, retrieve, answer."""

import re
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_sections
from .generators import default_generator
from .index import Hit, HybridIndex
from .loaders import iter_files, load_file

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS = PACKAGE_DIR.parent
DEFAULT_INDEX = PACKAGE_DIR / ".index"
NOT_FOUND = "I could not find that in the indexed files."


@dataclass
class Answer:
    question: str
    text: str
    found: bool
    hits: list[Hit] = field(default_factory=list)

    @property
    def cited(self) -> set[int]:
        """Passage numbers the answer refers to, like [2]."""
        numbers = {int(n) for n in re.findall(r"\[(\d+)\]", self.text)}
        return numbers & set(range(1, len(self.hits) + 1))

    def to_dict(self) -> dict:
        cited = self.cited
        return {
            "question": self.question,
            "answer": self.text,
            "found": self.found,
            "sources": [
                {"id": n, "cited": n in cited, **h.chunk.to_dict()}
                for n, h in enumerate(self.hits, 1)
            ],
        }


class RagPipeline:
    def __init__(self, index: HybridIndex, generator=None, min_coverage: float = 0.3):
        self.index = index
        self.generator = generator or default_generator()
        self.min_coverage = min_coverage

    @classmethod
    def build(cls, corpus: Path = DEFAULT_CORPUS, embedder: str = "lsa", **options) -> "RagPipeline":
        root = Path(corpus).resolve()
        if not root.is_dir():
            raise ValueError(f"Not a folder: {root}")
        sections = [section for path in iter_files(root) for section in load_file(path, root)]
        return cls(HybridIndex.build(chunk_sections(sections), embedder), **options)

    @classmethod
    def load(cls, directory: Path = DEFAULT_INDEX, **options) -> "RagPipeline":
        return cls(HybridIndex.load(Path(directory)), **options)

    def ask(self, question: str, k: int = 8) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty")
        hits = self.index.search(question, k)
        # Refuse rather than answer from passages that barely mention the question's terms.
        if max((hit.coverage for hit in hits), default=0) < self.min_coverage:
            return Answer(question, NOT_FOUND, False)
        text = self.generator.generate(question, hits)
        if text == NOT_FOUND:
            return Answer(question, NOT_FOUND, False)
        return Answer(question, text, True, hits)
