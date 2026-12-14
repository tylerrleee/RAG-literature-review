"""``rag-lit`` command line.

    rag-lit doctor                         check Postgres, pgvector, MPS, the claude login, keys and the model lock
    rag-lit db migrate                     apply the SQL migrations
    rag-lit db reset --yes [--collection]  drop the tables (or one collection) and the index with them
    rag-lit ingest [--prune]               index the paper bundles; unchanged papers cost no embedding calls
    rag-lit ask "<question>"               run the full loop and write data/answers/<time>-<question>.{md,json}

``--offline`` swaps in the deterministic stand-ins (hashing embeddings, lexical gates, extractive answers, no model calls).
An index built offline is another index: use ``--collection`` so it does not mix with the real one (the store refuses to
use a collection with another embedder).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_lit import doctor as doctor_module
from rag_lit.errors import RagError
from rag_lit.logging import configure_logging
from rag_lit.settings import Settings, load_env_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-lit", description="Self-reflective RAG over paper bundles.")
    parser.add_argument("--log-level", default="WARNING")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="check Postgres, pgvector, MPS, the claude login and the model lock")

    db = sub.add_parser("db", help="database schema")
    db_sub = db.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser("migrate", help="apply the SQL migrations")
    reset = db_sub.add_parser("reset", help="drop the rag-lit tables, or one collection")
    reset.add_argument("--collection", help="drop only this collection")
    reset.add_argument("--yes", action="store_true", help="confirm that the index is destroyed")

    ingest = sub.add_parser("ingest", help="index the paper bundles")
    ingest.add_argument("--corpus", type=Path, help="folder of bundles (default: [rag.corpus] root)")
    ingest.add_argument("--prune", action="store_true", help="delete papers whose bundle folder is gone")
    ingest.add_argument("--offline", action="store_true", help="hashing embeddings, no model download")
    ingest.add_argument("--collection")

    ask = sub.add_parser("ask", help="answer a question from the library")
    ask.add_argument("question")
    ask.add_argument("--offline", action="store_true", help="no model calls: lexical gates and an extractive answer")
    ask.add_argument("--collection")
    return parser


def _settings(collection: str | None) -> Settings:
    settings = Settings()
    if collection:
        settings = Settings(stores={"collection": collection})
    return settings


def run(args: argparse.Namespace) -> int:
    if args.command == "doctor":
        checks = doctor_module.run_checks(Settings())
        print(doctor_module.render(checks))
        return doctor_module.exit_code(checks)

    if args.command == "db":
        from rag_lit.store import migrate

        settings = Settings()
        if args.db_command == "migrate":
            applied = migrate.migrate(settings.stores.pg_url)
            print("applied: " + (", ".join(applied) if applied else "nothing (schema is current)"))
            return 0
        if not args.yes:
            print("db reset destroys the index; pass --yes to confirm", file=sys.stderr)
            return 2
        if args.collection:
            from rag_lit.pipeline.container import default_store

            default_store(settings).drop_collection(args.collection)
            print(f"collection {args.collection!r} dropped")
        else:
            migrate.reset(settings.stores.pg_url)
            migrate.migrate(settings.stores.pg_url)
            print("tables dropped and recreated")
        return 0

    if args.command == "ingest":
        from rag_lit.ingestion.describe import DescriptionCache, NoDescriptions
        from rag_lit.ingestion.pipeline import ingest
        from rag_lit.pipeline.container import default_embedder, default_store

        settings = _settings(args.collection)
        root = args.corpus or settings.resolve(settings.corpus.root)
        descriptions = (
            DescriptionCache(settings.resolve(settings.corpus.descriptions_dir))
            if settings.corpus.descriptions_dir
            else NoDescriptions()
        )
        report = ingest(
            default_store(settings),
            default_embedder(settings, offline=args.offline),
            settings,
            corpus_root=root,
            descriptions=descriptions,
            prune=args.prune,
        )
        print(report.summary())
        for source, error in report.failed.items():
            print(f"FAILED {source}: {error}", file=sys.stderr)
        return 1 if report.failed else 0

    if args.command == "ask":
        from rag_lit.pipeline.container import build_pipeline

        settings = _settings(args.collection)
        answer = build_pipeline(settings, offline=args.offline).ask(args.question)
        print(answer.markdown)
        print(f"saved: {answer.md_path}", file=sys.stderr)
        return 0
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    load_env_files()
    try:
        return run(args)
    except RagError as error:
        print(f"{error.code}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
