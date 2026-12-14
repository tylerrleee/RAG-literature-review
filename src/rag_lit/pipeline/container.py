"""Composition root: ``Settings`` -> the objects of the pipeline.

Every collaborator can be passed in, so tests build the same pipeline with fakes. ``offline=True`` swaps in the
deterministic stand-ins (hashing embeddings, lexical gates, extractive generator, no web search, no model calls), so the
whole loop runs without keys, a GPU or a subscription.

Startup is fail-closed: ``store.check_index`` raises ``IndexMismatchError`` when the index was built with another embedder,
and an empty library raises ``ConfigError`` before the first model call.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from langchain_core.embeddings import Embeddings

from rag_lit.doctor import embedder_revision
from rag_lit.errors import ConfigError, IngestionError
from rag_lit.generation.generator import AnswerGenerator, ExtractiveGenerator, LLMGenerator
from rag_lit.generation.guardrails import PageIndex
from rag_lit.pipeline.graph import PipelineDeps, RagPipeline
from rag_lit.profile import Profile, load_profile
from rag_lit.providers.claude_code import BudgetTracker, ClaudeCodeChatModel
from rag_lit.providers.embeddings import FingerprintedEmbeddings, LocalSTEmbeddings
from rag_lit.providers.fakes import HashingEmbeddings, LexicalGate
from rag_lit.providers.gates import Gate, JevGate
from rag_lit.providers.llm import StructuredLLM, UnavailableLLM
from rag_lit.providers.web import ExaSearch, WebSearch
from rag_lit.retrieval.construct import QueryConstructor
from rag_lit.retrieval.router import Router
from rag_lit.retrieval.search import LibrarySearcher
from rag_lit.retrieval.translate import QueryTranslator
from rag_lit.settings import Settings
from rag_lit.store.base import DocumentStore
from rag_lit.store.postgres import PostgresStore


def default_profile(settings: Settings) -> Profile:
    return load_profile(settings.resolve(settings.profile.path))


def default_store(settings: Settings) -> DocumentStore:
    return PostgresStore(settings.stores.pg_url, embedding_dim=settings.embedder.dim)


def default_embedder(settings: Settings, *, offline: bool = False) -> FingerprintedEmbeddings:
    if offline:
        return HashingEmbeddings(dim=settings.embedder.dim)
    e = settings.embedder
    return LocalSTEmbeddings(e.repo, embedder_revision(settings), device=e.device, dim=e.dim, batch_size=e.batch_size)


def build_pipeline(
    settings: Settings,
    *,
    offline: bool = False,
    store: DocumentStore | None = None,
    embedder: Embeddings | None = None,
    llm: StructuredLLM | None = None,
    gate: Gate | None = None,
    web: WebSearch | None = None,
    generator: AnswerGenerator | None = None,
    profile: Profile | None = None,
    now: Callable[[], datetime] = datetime.now,
) -> RagPipeline:
    profile = profile or default_profile(settings)
    store = store or default_store(settings)
    embedder = embedder or default_embedder(settings, offline=offline)
    if not isinstance(embedder, FingerprintedEmbeddings):
        raise IngestionError("the embedder must report its model and revision (FingerprintedEmbeddings)")
    collection = settings.stores.collection
    store.check_index(collection, embedder.fingerprint())
    catalog = store.catalog(collection)
    if not catalog.sources:
        raise ConfigError(f"collection {collection!r} is empty", hint="run `rag-lit ingest` first")

    tracker = BudgetTracker(settings.token_budget, settings.loop.budget_reserve)
    if llm is None:
        llm = UnavailableLLM() if offline else ClaudeCodeChatModel(llm=settings.llm, tracker=tracker)
    gate = gate or (LexicalGate() if offline else JevGate(settings.gates.model))
    if web is None and not offline and "websearch" in settings.retrieval.stores:
        web = ExaSearch(max_characters=settings.web.max_characters)
    generator = generator or (ExtractiveGenerator() if offline else LLMGenerator(llm, profile))

    return RagPipeline(
        PipelineDeps(
            settings=settings,
            profile=profile,
            catalog=catalog,
            translator=QueryTranslator(llm, settings, profile),
            router=Router(llm, store, collection, catalog, settings),
            constructor=QueryConstructor(llm, store, collection, catalog, settings),
            searcher=LibrarySearcher(store, embedder, settings, collection),
            gate=gate,
            generator=generator,
            llm=llm,
            tracker=tracker,
            pages=PageIndex(store, collection),
            web=web,
            now=now,
        )
    )
