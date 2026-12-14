"""Embeddings behind LangChain's ``Embeddings`` interface, plus the fingerprint that the index records.

``LocalSTEmbeddings`` runs bge-m3 through sentence-transformers on Apple MPS. It is imported lazily, so the package
works without the ``local-models`` extra (the offline tests and fakes need none of it).
Every call checks the vector width, so a wrong model fails here and not inside the database.
"""

from __future__ import annotations

from typing import Any

from langchain_core.embeddings import Embeddings

from rag_lit.errors import ProviderError
from rag_lit.store.base import IndexFingerprint


class FingerprintedEmbeddings(Embeddings):
    """An ``Embeddings`` that knows which model, revision and width it produces."""

    repo: str
    revision: str
    dim: int

    def fingerprint(self) -> IndexFingerprint:
        return IndexFingerprint(self.repo, self.revision, self.dim)

    def check_width(self, vectors: list[list[float]]) -> list[list[float]]:
        for vector in vectors:
            if len(vector) != self.dim:
                raise ProviderError(f"{self.repo} returned a vector of width {len(vector)}, expected {self.dim}")
        return vectors


class LocalSTEmbeddings(FingerprintedEmbeddings):
    def __init__(self, repo: str, revision: str, *, device: str = "mps", dim: int = 1024, batch_size: int = 8) -> None:
        self.repo, self.revision, self.dim = repo, revision, dim
        self.device, self.batch_size = device, batch_size
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise ProviderError(
                    "sentence-transformers is not installed", hint="uv sync --extra local-models"
                ) from error
            self._model = SentenceTransformer(self.repo, device=self.device, revision=self.revision)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts, normalize_embeddings=True, batch_size=self.batch_size, show_progress_bar=False
        ).tolist()
        return self.check_width(vectors)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
