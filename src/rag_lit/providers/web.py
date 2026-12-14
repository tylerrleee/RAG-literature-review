"""Web search: the gap-closer of the design (information that is not in the library, or is current).

Results are ``Evidence`` with ``origin="web"``. They are never written to the library.
"""

from __future__ import annotations

import hashlib
import os
from typing import Protocol

import httpx

from rag_lit.domain.models import Evidence
from rag_lit.errors import ProviderError

EXA_URL = "https://api.exa.ai/search"


class WebSearch(Protocol):
    def search(self, query: str, n: int) -> list[Evidence]: ...


class ExaSearch:
    def __init__(
        self, api_key: str | None = None, *, max_characters: int = 4000, client: httpx.Client | None = None
    ) -> None:
        self.api_key = api_key
        self.max_characters = max_characters
        self.client = client or httpx.Client(timeout=60.0)

    def search(self, query: str, n: int) -> list[Evidence]:
        key = self.api_key or os.environ.get("EXA_API_KEY")
        if not key:
            raise ProviderError("EXA_API_KEY is not set", hint="add it to .env")
        try:
            response = self.client.post(
                EXA_URL,
                headers={"x-api-key": key, "Content-Type": "application/json"},
                json={"query": query, "numResults": n, "contents": {"text": {"maxCharacters": self.max_characters}}},
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ProviderError(f"Exa: {type(error).__name__}: {str(error)[:200]}") from error
        return [
            Evidence(
                doc_id="web:" + hashlib.sha256(r["url"].encode()).hexdigest()[:16],
                origin="web",
                source_id="web",
                item_type="web",
                title=r.get("title") or "",
                url=r["url"],
                published=r.get("publishedDate") or "",
                page_content=r["text"],
                store="websearch",
                query=query,
            )
            for r in payload.get("results", [])
            if r.get("text") and r.get("url")
        ]
