# rag-literature

A self-reflective RAG system over paper bundles. It answers feasibility questions with the value, the unit and the source
(page plus heading path or Table label), says "not in library" when it has no evidence, and passes or fails a result only
against a threshold that the project profile states.

Status (2026-12-13): proof of concept, milestones 1–6 built. Text and tables are indexed; figures are phase 2. The evaluation
harness (milestone 7) and the thin notebooks (milestone 8) are not built. Design: [docs/design.md](docs/design.md).
Decisions, departures from the blueprint and findings from the first live runs: [docs/decisions.md](docs/decisions.md).

## Architecture Diagram

![Seven stages of how the RAG works](<assets/rag-diagram.svg>)

## Quickstart

```bash
uv sync --locked --extra local-models --extra typesafe   # or `make install EXTRAS="--extra local-models --extra typesafe"`
scripts/setup.sh                                          # pgvector, databases rag_lit and rag_lit_test, bge-m3 snapshot
cp .env.example .env                                      # add TYPESAFE_API_KEY and EXA_API_KEY for live runs
make doctor
make ingest                                               # indexes the bundles in [rag.corpus] root
make ask Q="For How2Sign, YouTube-ASL and OpenASL, what are the hours, number of signers, and frame rate?"
```

## Commands

| Command | Does |
|---|---|
| `make test` | Unit and e2e tests. Offline: no keys, no database. |
| `make test-integration` | Postgres tests. Needs `RAG_TEST_DATABASE_URL` (see `.env.example`). |
| `make test-live` | Real `claude -p`, Jev and Exa calls. Uses subscription tokens. |
| `make check` | ruff, ruff format check, mypy --strict |
| `rag-lit doctor` | Checks Postgres, pgvector, MPS, the claude login, API keys and the embedder snapshot |
| `rag-lit ingest [--prune]` | Indexes the paper bundles; unchanged papers cost no embedding calls |
| `rag-lit ask "<question>"` | Runs the full loop and writes `data/answers/<time>-<question>.{md,json}` |

## Layout

See the module docstring in [src/rag_lit/__init__.py](src/rag_lit/__init__.py) and [docs/decisions.md](docs/decisions.md).
The paper bundle format that `ingest` reads is in [docs/bundle-format.md](docs/bundle-format.md).

## Notebooks

`notebooks/` holds the S1–S7 notebooks of the retired `text2sign/RAG_literature`. They are the reference for the package. Milestone 8 replaces them with thin notebooks.

- **Kernel:** `text2sign-paper-tools` (the text2sign `.venv`). This repository's `.venv` does not have `langchain-postgres`, which the notebooks need. The packages are listed in `notebooks/requirements.txt`.
- **Settings:** each notebook loads `config.toml`, then replaces `models`, `rag.stores` and `rag.retrieval.children_per_parent` with the values in `notebooks/notebooks.toml`. The profile in `profiles/text2sign/` supplies `requirements.yaml` and `questions.md`.
- **Stores:** the notebooks use their own Postgres database `rag_literature` and the folder `notebooks/data/` (gitignored). They never touch the package database `rag_lit`.
- **Run order:** S1 once, S2 to index, then S3–S6; S7 runs S3–S6 with `%run -i`. Cells that call Claude, Jev or Exa run only when `RUN_CHECKS` is true. S7 sets it to false while it loads S3–S6.
