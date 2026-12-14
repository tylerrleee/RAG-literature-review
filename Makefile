.DEFAULT_GOAL := help
UV ?= uv
RAG_TEST_DATABASE_URL ?= postgresql://localhost:5432/rag_lit_test
export RAG_TEST_DATABASE_URL

.PHONY: help install check fmt test test-integration test-live db-reset migrate ingest ask doctor

help: ## List the targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

install: ## Create .venv from uv.lock (add EXTRAS="--extra local-models --extra typesafe" for the live providers)
	$(UV) sync --locked $(EXTRAS)

check: ## Lint, format check and type check
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests
	$(UV) run mypy src

fmt: ## Format with ruff
	$(UV) run ruff check --fix src tests
	$(UV) run ruff format src tests

test: ## Unit and e2e tests: offline, no keys, no database
	$(UV) run pytest tests/unit tests/e2e

test-integration: ## Postgres tests; resets the schema of RAG_TEST_DATABASE_URL (default: rag_lit_test)
	RAG_TEST_REQUIRE_DB=1 $(UV) run pytest tests/integration

test-live: ## Needs the claude login, TYPESAFE_API_KEY, EXA_API_KEY and the bge-m3 snapshot
	$(UV) run pytest -m live tests/live

doctor: ## Check Postgres, pgvector, MPS, the claude login and the model lock
	$(UV) run rag-lit doctor

migrate: ## Apply migrations to the database in config.toml
	$(UV) run rag-lit db migrate

db-reset: ## Drop and recreate the rag-lit tables (destroys the index)
	$(UV) run rag-lit db reset --yes

ingest: ## Index the paper bundles (unchanged papers cost no embedding calls)
	$(UV) run rag-lit ingest --prune

ask: ## make ask Q="your question"
	$(UV) run rag-lit ask "$(Q)"
