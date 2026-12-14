"""rag_lit: self-reflective RAG over paper bundles.

Layers, from the inside out:

- ``domain``: framework-free contracts (documents, evidence, answers).
- ``ingestion``: paper bundle -> sections and tables -> parents and children. Pure functions, no I/O except reading the bundle.
- ``store``: ``DocumentStore`` protocol and its Postgres implementation. One database holds the registry, the parents and
  the children, so replacing a paper is one transaction.
- ``providers``: embeddings, Claude Code chat model, gates, web search. Each sits behind a small interface and has an offline fake.
- ``retrieval`` and ``generation``: the stages of ``docs/design.md``.
- ``pipeline``: the LangGraph loop and the composition root.
"""

__version__ = "0.1.0"
