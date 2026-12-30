"""Hybrid index: FAISS vector search and BM25 keyword search, merged by score."""

import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .chunking import Chunk
from .embedders import EMBEDDERS
from .text import tokenize

FORMAT_VERSION = 1


@dataclass
class Hit:
    chunk: Chunk
    score: float     # combined score, only meaningful for ordering
    coverage: float  # share of the question's (idf-weighted) terms found in the chunk


class Bm25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.count = k1, b, len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            lengths.append(len(tokens))
            for token, frequency in Counter(tokens).items():
                self.postings[token].append((i, frequency))
        self.lengths = np.array(lengths, dtype=float)
        self.average = self.lengths.mean() or 1.0

    def idf(self, token: str) -> float:
        n = len(self.postings.get(token, ()))
        return math.log(1 + (self.count - n + 0.5) / (n + 0.5))

    def token_scores(self, token: str) -> np.ndarray:
        scores = np.zeros(self.count)
        idf = self.idf(token)
        for i, frequency in self.postings.get(token, ()):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
            scores[i] = idf * frequency * (self.k1 + 1) / (frequency + norm)
        return scores


def _scale(scores: np.ndarray) -> np.ndarray:
    """Scale to 0..1 so both searches can be added. Negative similarity counts as none."""
    scores = np.clip(scores, 0, None)
    return scores / scores.max() if scores.max() > 0 else scores


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder, vectors: faiss.Index):
        self.chunks, self.embedder, self.vectors = chunks, embedder, vectors
        self.bm25 = Bm25([chunk.indexed_text for chunk in chunks])
        self.topics = self._topics(chunks)
        self.token_sets = [set(tokenize(c.indexed_text)) | self.topics[c.source] for c in chunks]

    @staticmethod
    def _topics(chunks: list[Chunk]) -> dict[str, set[str]]:
        """Words in each file's path and first heading: what the whole file is about."""
        topics: dict[str, set[str]] = {}
        titled = set()
        for chunk in chunks:
            words = topics.setdefault(chunk.source, set(tokenize(chunk.source)))
            if chunk.heading and chunk.source not in titled:
                words |= set(tokenize(chunk.heading))
                titled.add(chunk.source)
        return topics

    @classmethod
    def build(cls, chunks: list[Chunk], embedder_name: str = "lsa") -> "HybridIndex":
        if not chunks:
            raise ValueError("Nothing to index: no supported files with text were found")
        embedder = EMBEDDERS[embedder_name]()
        texts = [chunk.indexed_text for chunk in chunks]
        embedder.fit(texts)
        matrix = embedder.encode(texts)
        vectors = faiss.IndexFlatIP(matrix.shape[1])  # inner product of unit vectors = cosine
        vectors.add(matrix)
        return cls(chunks, embedder, vectors)

    def search(self, question: str, k: int = 8, mode: str = "hybrid") -> list[Hit]:
        """mode: "hybrid", "dense" or "keyword"."""
        if mode not in {"hybrid", "dense", "keyword"}:
            raise ValueError(f"Unknown search mode: {mode}")
        tokens = tokenize(question)
        combined = np.zeros(len(self.chunks))
        if mode != "keyword":
            similarity, ids = self.vectors.search(self.embedder.encode([question]), len(self.chunks))
            dense = np.zeros(len(self.chunks))
            dense[ids[0]] = similarity[0]
            combined += _scale(dense) * (self.embedder.weight if mode == "hybrid" else 1)
        if mode != "dense":
            combined += _scale(self._keyword_scores(tokens))
        best = [int(i) for i in np.argsort(-combined, kind="stable")[:k] if combined[i] > 1e-9]
        return [Hit(self.chunks[i], float(combined[i]), self._coverage(tokens, i)) for i in best]

    def _keyword_scores(self, tokens: list[str]) -> np.ndarray:
        """BM25, except that a file's topic words count equally for all its passages.

        Questions often name a file's topic plus a detail inside it ("accuracy of the DNA
        model"). With plain BM25 the topic words pull up introductions. Here they select the
        file and the remaining words select the passage.
        """
        total = np.zeros(len(self.chunks))
        for token in set(tokens):
            on_topic = np.array([token in self.topics[chunk.source] for chunk in self.chunks])
            total += np.where(on_topic, self.bm25.idf(token), self.bm25.token_scores(token))
        return total

    def _coverage(self, tokens: list[str], i: int) -> float:
        weights = {token: self.bm25.idf(token) for token in set(tokens)}
        total = sum(weights.values())
        found = sum(w for token, w in weights.items() if token in self.token_sets[i])
        return found / total if total else 0.0

    def save(self, directory: Path) -> None:
        """Write to a temporary folder first so a failed build keeps the old index."""
        temporary = directory.with_name(directory.name + ".tmp")
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        with open(temporary / "chunks.jsonl", "w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        faiss.write_index(self.vectors, str(temporary / "vectors.faiss"))
        self.embedder.save(temporary)
        manifest = {"format": FORMAT_VERSION, "embedder": self.embedder.name, "chunks": len(self.chunks)}
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if directory.exists():
            if not (directory / "manifest.json").exists():
                raise ValueError(f"{directory} exists and is not a RAG index, refusing to replace it")
            shutil.rmtree(directory)
        temporary.rename(directory)

    @classmethod
    def load(cls, directory: Path) -> "HybridIndex":
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format"] != FORMAT_VERSION:
            raise ValueError("The index was built by another version: run `ingest` again")
        with open(directory / "chunks.jsonl", encoding="utf-8") as handle:
            chunks = [Chunk(**json.loads(line)) for line in handle]
        embedder = EMBEDDERS[manifest["embedder"]]()
        embedder.load(directory)
        return cls(chunks, embedder, faiss.read_index(str(directory / "vectors.faiss")))
