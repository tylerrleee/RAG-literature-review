"""Ingest paper bundles into a store.

Contract (docs/decisions.md, "Ingestion idempotency"):

- A paper is skipped when its ``(content_hash, pipeline_hash)`` equals the stored pair. An unchanged paper costs zero
  embedding calls. ``content_hash`` covers the bundle text, its metadata and the cached table descriptions;
  ``pipeline_hash`` covers the parser version, the chunking settings and the embedder, so a chunker change re-indexes.
- Embedding runs outside the database transaction. The write is one ``replace_source`` with the version that was read
  before embedding, so a concurrent ingest of the same paper fails instead of overwriting.
- A bundle that cannot be loaded is reported in ``failed`` and its previous index is left alone, also with ``prune``.
- ``prune`` deletes papers whose bundle folder no longer exists. It never deletes a paper whose folder is present.
- The index must have been built with the embedder in use (``check_index`` raises ``IndexMismatchError`` otherwise).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.embeddings import Embeddings

from rag_lit.domain.models import Child, IndexedSource, Parent, SourceBundle, SourceMeta
from rag_lit.errors import IngestionError
from rag_lit.ingestion.bundle import discover_bundles, load_bundle
from rag_lit.ingestion.children import build_parents_and_children
from rag_lit.ingestion.describe import DescriptionSource, NoDescriptions
from rag_lit.ingestion.sections import split_sections
from rag_lit.ingestion.tables import extract_tables
from rag_lit.logging import get_logger
from rag_lit.providers.embeddings import FingerprintedEmbeddings
from rag_lit.settings import Settings
from rag_lit.store.base import DocumentStore
from rag_lit.text import alnum, sha256_hex

PARSER_VERSION = "2"  # bump when the parsing rules in bundle/tables/sections/children change
log = get_logger(__name__)


@dataclass
class ParsedSource:
    source: SourceBundle
    parents: list[Parent]
    children: list[Child]
    content_hash: str


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    embedded_children: int = 0

    def summary(self) -> str:
        return (
            f"added {len(self.added)}, updated {len(self.updated)}, unchanged {len(self.unchanged)}, "
            f"deleted {len(self.deleted)}, failed {len(self.failed)}; {self.embedded_children} children embedded"
        )


def pipeline_hash(settings: Settings, embedder: FingerprintedEmbeddings) -> str:
    fingerprint = embedder.fingerprint()
    payload = {
        "parser": PARSER_VERSION,
        "section_word_limit": settings.section_word_limit,
        "child_chunk_chars": settings.retrieval.child_chunk_chars,
        "child_overlap": settings.retrieval.child_overlap,
        "embedder": [fingerprint.embedder_repo, fingerprint.embedder_revision, fingerprint.embedding_dim],
    }
    return sha256_hex(json.dumps(payload, sort_keys=True), 32)


def parse_source(source: SourceBundle, settings: Settings, descriptions: DescriptionSource) -> ParsedSource:
    extracted = extract_tables(source)
    sections = split_sections(source, extracted.markdown_no_tables, settings.section_word_limit).sections
    found = {t.doc_id: d for t in extracted.tables if (d := descriptions.get(t.doc_id))}
    parents, children = build_parents_and_children(
        source,
        sections,
        extracted.tables,
        found,
        chunk_chars=settings.retrieval.child_chunk_chars,
        overlap=settings.retrieval.child_overlap,
    )
    content = {
        "markdown": source.markdown,
        "pages": source.pages,
        "meta": [source.title, source.authors, source.year, source.venue, source.arxiv_id, source.doi],
        "descriptions": found,
    }
    return ParsedSource(source, parents, children, sha256_hex(json.dumps(content, sort_keys=True), 32))


def ingest(
    store: DocumentStore,
    embedder: FingerprintedEmbeddings | Embeddings,
    settings: Settings,
    *,
    corpus_root: Path,
    descriptions: DescriptionSource | None = None,
    collection: str | None = None,
    prune: bool = False,
) -> IngestReport:
    if not isinstance(embedder, FingerprintedEmbeddings):
        raise IngestionError("the embedder must report its model and revision (FingerprintedEmbeddings)")
    collection = collection or settings.stores.collection
    descriptions = descriptions or NoDescriptions()
    store.check_index(collection, embedder.fingerprint())
    wanted_hash = pipeline_hash(settings, embedder)
    report = IngestReport()
    folders = discover_bundles(corpus_root)

    for folder in folders:
        try:
            parsed = parse_source(load_bundle(folder), settings, descriptions)
        except IngestionError as error:
            report.failed[folder.name] = str(error)
            log.warning("ingest_failed", source=folder.name, error=str(error))
            continue
        source = parsed.source
        state = store.get_state(collection, source.source_id)
        if state and (state.content_hash, state.pipeline_hash) == (parsed.content_hash, wanted_hash):
            report.unchanged.append(source.source_id)
            continue
        vectors = embedder.embed_documents([c.content for c in parsed.children])  # outside the transaction
        report.embedded_children += len(vectors)
        store.replace_source(
            collection,
            IndexedSource(
                source_id=source.source_id,
                content_hash=parsed.content_hash,
                pipeline_hash=wanted_hash,
                meta=SourceMeta(
                    title=source.title,
                    authors=source.authors,
                    year=source.year,
                    venue=source.venue,
                    arxiv_id=source.arxiv_id,
                    doi=source.doi,
                ),
                pages_alnum=[alnum(p) for p in source.pages],
                parents=parsed.parents,
                children=parsed.children,
                embeddings=vectors,
            ),
            expected_version=state.version if state else 0,
        )
        (report.updated if state else report.added).append(source.source_id)
        log.info("ingested", source=source.source_id, parents=len(parsed.parents), children=len(parsed.children))

    if prune:
        present = {f.name for f in folders}
        for state in store.list_states(collection):
            if state.source_id not in present and store.delete_source(collection, state.source_id):
                report.deleted.append(state.source_id)
    return report
