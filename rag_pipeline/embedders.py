"""Embedding models. Every `encode` returns L2-normalised float32 vectors."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from .text import tokenize


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype("float32")


class LsaEmbedder:
    """TF-IDF reduced with truncated SVD. Offline, no download, learned from the corpus."""

    name = "lsa"
    weight = 0.25  # vote in hybrid search, relative to keyword search

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions
        self.vocabulary: dict[str, int] = {}
        self.idf = np.zeros(0)
        self.components = np.zeros((0, 0))

    def _tfidf(self, texts: list[str]) -> sparse.csr_matrix:
        rows, cols, values = [], [], []
        for row, text in enumerate(texts):
            for token, count in Counter(tokenize(text)).items():
                col = self.vocabulary.get(token)
                if col is not None:
                    rows.append(row)
                    cols.append(col)
                    values.append((1 + np.log(count)) * self.idf[col])
        matrix = sparse.csr_matrix((values, (rows, cols)), shape=(len(texts), len(self.vocabulary)))
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        return sparse.diags(1 / np.where(norms == 0, 1, norms)) @ matrix

    def fit(self, texts: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD

        document_frequency = Counter(token for text in texts for token in set(tokenize(text)))
        self.vocabulary = {token: i for i, token in enumerate(sorted(document_frequency))}
        counts = np.array([document_frequency[token] for token in self.vocabulary], dtype=float)
        self.idf = np.log((1 + len(texts)) / (1 + counts)) + 1
        matrix = self._tfidf(texts)
        rank = min(self.dimensions, min(matrix.shape) - 1)
        if rank < 1:
            raise ValueError("The corpus is too small to embed: add more text")
        self.components = TruncatedSVD(rank, random_state=0).fit(matrix).components_

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(self._tfidf(texts) @ self.components.T)

    def save(self, directory: Path) -> None:
        (directory / "vocabulary.json").write_text(json.dumps(list(self.vocabulary)), encoding="utf-8")
        np.savez_compressed(directory / "lsa.npz", idf=self.idf, components=self.components)

    def load(self, directory: Path) -> None:
        tokens = json.loads((directory / "vocabulary.json").read_text(encoding="utf-8"))
        self.vocabulary = {token: i for i, token in enumerate(tokens)}
        with np.load(directory / "lsa.npz", allow_pickle=False) as data:
            self.idf, self.components = data["idf"], data["components"]


class MiniLmEmbedder:
    """all-MiniLM-L6-v2 through sentence-transformers. Downloads the model on first use."""

    name = "minilm"
    weight = 1.0
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Run `pip install sentence-transformers` to use the minilm embedder") from error
        self.model = SentenceTransformer(self.model_name)

    def fit(self, texts: list[str]) -> None:
        pass  # pretrained

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self.model.encode(texts, convert_to_numpy=True)))

    def save(self, directory: Path) -> None:
        pass

    def load(self, directory: Path) -> None:
        pass


EMBEDDERS = {cls.name: cls for cls in (LsaEmbedder, MiniLmEmbedder)}
