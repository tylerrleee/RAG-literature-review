# rag-literature

A self-reflective RAG system over paper bundles. It answers feasibility questions with the value, the unit and the source
(page plus heading path or Table label), says "not in library" when it has no evidence, and passes or fails a result only
against a threshold that the project profile states.

Status (2026-12-13): proof of concept, milestones 1–6 built. Text and tables are indexed; figures are phase 2. The evaluation
harness (milestone 7) and the thin notebooks (milestone 8) are not built. Design: [docs/design.md](docs/design.md).
Decisions, departures from the blueprint and findings from the first live runs: [docs/decisions.md](docs/decisions.md).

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
