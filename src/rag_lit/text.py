"""Small text helpers shared by ingestion, retrieval and the citation check. No I/O."""

from __future__ import annotations

import hashlib
import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_WORD = re.compile(r"[a-z0-9]+")

# Words that carry no meaning for lexical overlap (offline gates, extractive generator, hashing embeddings).
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "did",
        "many",
        "much",
        "each",
        "per",
    ]
)


def alnum(text: str) -> str:
    """Lowercase letters and digits only. Quote checks compare in this form, so whitespace, punctuation, hyphenation and
    markdown do not matter."""
    return _NON_ALNUM.sub("", text.lower())


def spaced(text: str) -> str:
    """Lowercase words separated by single spaces."""
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


def sha256_hex(text: str, length: int = 64) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:length]
