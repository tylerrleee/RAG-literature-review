"""PostgreSQL + pgvector implementation of ``DocumentStore``.

- ``replace_source`` swaps one paper (registry row, parents, children) in one transaction.
- ``hybrid_search`` is one SQL statement: a dense list (HNSW, cosine) and a keyword list (full text, ``plainto_tsquery``)
  fused by reciprocal rank fusion, with the metadata filter applied inside both lists. The children collapse to their
  best parent before ``LIMIT``, so ``k`` counts parents.
- ``hnsw.iterative_scan = strict_order`` and ``hnsw.ef_search`` are set with ``set_config(..., true)`` in the query's own
  transaction. That works behind PgBouncer in transaction mode, where a session-level ``SET`` would leak or be lost.
  ``strict_order`` keeps the nearest-first order that ``LIMIT`` relies on (``relaxed_order`` may return rows slightly out of
  order). Iterative scan needs pgvector 0.8; with an older version only ``ef_search`` is set, because pgvector rejects
  unknown ``hnsw.*`` settings.
- With no keywords the search is dense only: ``plainto_tsquery`` needs every word to match, so a full sentence rarely does.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from rag_lit.domain.models import Catalog, CatalogSource, IndexedSource, Modality, Parent, SearchFilter
from rag_lit.errors import IndexMismatchError, StoreError
from rag_lit.store.base import DocumentState, IndexFingerprint, ParentHit, SearchParams

SCHEMA_VECTOR_WIDTH = 1024  # migrations/0001_init.sql


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split(".")[:2] if part.isdigit())


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8g}" for x in vector) + "]"


def filter_sql(f: SearchFilter) -> tuple[str, dict[str, Any]]:
    """AND-conditions (with a leading ``AND``) on the children columns, and their parameters."""
    conditions: list[str] = []
    params: dict[str, Any] = {}
    if f.source_ids:
        conditions.append("source_id = ANY(%(f_source_ids)s)")
        params["f_source_ids"] = list(f.source_ids)
    if f.item_types:
        conditions.append("item_type = ANY(%(f_item_types)s)")
        params["f_item_types"] = list(f.item_types)
    if f.labels:
        conditions.append("label = ANY(%(f_labels)s)")
        params["f_labels"] = list(f.labels)
    if f.year_min is not None:
        conditions.append("year >= %(f_year_min)s")
        params["f_year_min"] = f.year_min
    if f.year_max is not None:
        conditions.append("year <= %(f_year_max)s")
        params["f_year_max"] = f.year_max
    return "".join(f" AND {c}" for c in conditions), params


class PostgresStore:
    def __init__(self, url: str, *, embedding_dim: int = SCHEMA_VECTOR_WIDTH) -> None:
        self.url = url
        self.embedding_dim = embedding_dim
        self._iterative_scan: bool | None = None  # pgvector >= 0.8, read on first search

    @contextmanager
    def _tx(self) -> Iterator[Any]:
        """One connection, one transaction. psycopg errors become ``StoreError``; our own errors pass through."""
        try:
            with psycopg.connect(self.url, row_factory=dict_row) as conn:
                yield conn
        except psycopg.Error as error:
            raise StoreError(f"database error: {str(error).strip()[:300]}") from error

    # ---- index provenance -------------------------------------------------------------------------------------

    def check_index(self, collection: str, fingerprint: IndexFingerprint) -> None:
        if fingerprint.embedding_dim != self.embedding_dim:
            raise IndexMismatchError(
                f"embedder width {fingerprint.embedding_dim} does not fit the schema (vector({self.embedding_dim}))",
                hint="add a migration that changes the vector width, then re-ingest",
            )
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO index_meta (collection, embedder_repo, embedder_revision, embedding_dim) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (collection) DO NOTHING",
                [collection, fingerprint.embedder_repo, fingerprint.embedder_revision, fingerprint.embedding_dim],
            )
            row = conn.execute(
                "SELECT embedder_repo, embedder_revision, embedding_dim FROM index_meta WHERE collection = %s",
                [collection],
            ).fetchone()
        built = IndexFingerprint(row["embedder_repo"], row["embedder_revision"], row["embedding_dim"])
        if built != fingerprint:
            raise IndexMismatchError(
                f"collection {collection!r} was built with {built.embedder_repo}@{built.embedder_revision[:10]} "
                f"(dim {built.embedding_dim}) but this run uses {fingerprint.embedder_repo}@"
                f"{fingerprint.embedder_revision[:10]} (dim {fingerprint.embedding_dim})",
                hint=f"run `rag-lit db reset --collection {collection} --yes` and ingest again, or use another collection",
            )

    # ---- registry and writes ----------------------------------------------------------------------------------

    def get_state(self, collection: str, source_id: str) -> DocumentState | None:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT source_id, content_hash, pipeline_hash, version FROM documents WHERE collection = %s AND source_id = %s",
                [collection, source_id],
            ).fetchone()
        return DocumentState(**row) if row else None

    def list_states(self, collection: str) -> list[DocumentState]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT source_id, content_hash, pipeline_hash, version FROM documents WHERE collection = %s ORDER BY source_id",
                [collection],
            ).fetchall()
        return [DocumentState(**r) for r in rows]

    def replace_source(self, collection: str, source: IndexedSource, *, expected_version: int) -> DocumentState:
        if len(source.children) != len(source.embeddings):
            raise StoreError(
                f"{source.source_id}: {len(source.children)} children but {len(source.embeddings)} embeddings"
            )
        bad = next((len(v) for v in source.embeddings if len(v) != self.embedding_dim), None)
        if bad is not None:
            raise StoreError(f"{source.source_id}: embedding width {bad}, expected {self.embedding_dim}")
        with self._tx() as conn:
            row = conn.execute(
                "SELECT version FROM documents WHERE collection = %s AND source_id = %s FOR UPDATE",
                [collection, source.source_id],
            ).fetchone()
            current = row["version"] if row else 0
            if current != expected_version:
                raise StoreError(
                    f"{source.source_id} changed while it was embedded (expected version {expected_version}, found {current})",
                    hint="run the ingest again",
                )
            if row:
                conn.execute(
                    "DELETE FROM documents WHERE collection = %s AND source_id = %s", [collection, source.source_id]
                )
            version = current + 1
            meta = source.meta
            conn.execute(
                "INSERT INTO documents (collection, source_id, content_hash, pipeline_hash, version, title, authors, year, "
                "venue, arxiv_id, doi, pages) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [collection, source.source_id, source.content_hash, source.pipeline_hash, version, meta.title,
                 Jsonb(meta.authors), meta.year, meta.venue, meta.arxiv_id, meta.doi, Jsonb(source.pages_alnum)],
            )  # fmt: skip
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO parents (collection, doc_id, source_id, ord, item_type, label, year, page_start, page_end, "
                    "heading_path, page_content, metadata) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        [collection, p.doc_id, p.source_id, n, p.item_type, p.label, p.year, p.page_start, p.page_end,
                         p.heading_path, p.page_content, Jsonb(p.metadata)]
                        for n, p in enumerate(source.parents)
                    ],
                )  # fmt: skip
                cur.executemany(
                    "INSERT INTO children (collection, child_id, doc_id, source_id, item_type, label, year, page_start, "
                    "page_end, heading_path, child_kind, modality, content, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
                    [
                        [collection, c.child_id, c.doc_id, c.source_id, c.item_type, c.label, c.year, c.page_start, c.page_end,
                         c.heading_path, c.child_kind, c.modality, c.content, vector_literal(vec)]
                        for c, vec in zip(source.children, source.embeddings, strict=True)
                    ],
                )  # fmt: skip
        return DocumentState(source.source_id, source.content_hash, source.pipeline_hash, version)

    def delete_source(self, collection: str, source_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE collection = %s AND source_id = %s", [collection, source_id]
            )
            return bool(cur.rowcount)

    def drop_collection(self, collection: str) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM documents WHERE collection = %s", [collection])
            conn.execute("DELETE FROM index_meta WHERE collection = %s", [collection])

    # ---- reads ------------------------------------------------------------------------------------------------

    def hybrid_search(
        self,
        collection: str,
        *,
        query_vector: list[float],
        keywords: str,
        filter: SearchFilter,
        k: int,
        params: SearchParams,
        modality: Modality = "text",
    ) -> list[ParentHit]:
        where, filter_params = filter_sql(filter)
        use_keywords = bool(keywords.strip())
        values: dict[str, Any] = {
            "collection": collection, "modality": modality, "qvec": vector_literal(query_vector), "keywords": keywords,
            "dense_k": params.dense_top_k, "keyword_k": params.keyword_top_k, "rrf_k": params.rrf_k, "k": k, **filter_params,
        }  # fmt: skip
        dense = f"""
            dense AS (
                SELECT child_id, doc_id, row_number() OVER (ORDER BY embedding <=> %(qvec)s::vector) AS rnk
                FROM children
                WHERE collection = %(collection)s AND modality = %(modality)s{where}
                ORDER BY embedding <=> %(qvec)s::vector
                LIMIT %(dense_k)s
            )"""
        if use_keywords:
            keyword = f"""
            , keyword AS (
                SELECT child_id, doc_id,
                       row_number() OVER (ORDER BY ts_rank_cd(content_tsv, q.query) DESC, child_id) AS rnk
                FROM children, plainto_tsquery('english', %(keywords)s) AS q(query)
                WHERE collection = %(collection)s AND modality = %(modality)s{where} AND content_tsv @@ q.query
                ORDER BY ts_rank_cd(content_tsv, q.query) DESC, child_id
                LIMIT %(keyword_k)s
            )
            , fused AS (
                SELECT COALESCE(d.child_id, k.child_id) AS child_id, COALESCE(d.doc_id, k.doc_id) AS doc_id,
                       COALESCE(1.0::float8 / (%(rrf_k)s + d.rnk), 0) + COALESCE(1.0::float8 / (%(rrf_k)s + k.rnk), 0) AS score
                FROM dense d FULL OUTER JOIN keyword k ON d.child_id = k.child_id
            )"""
        else:
            keyword = ", fused AS (SELECT child_id, doc_id, 1.0::float8 / (%(rrf_k)s + rnk) AS score FROM dense)"
        sql = f"""
            WITH {dense}{keyword}
            , best AS (
                SELECT DISTINCT ON (doc_id) doc_id, child_id, score FROM fused ORDER BY doc_id, score DESC, child_id
            )
            SELECT p.doc_id, p.source_id, p.item_type, p.label, p.year, p.page_start, p.page_end, p.heading_path,
                   p.page_content, p.metadata, b.score, ch.child_kind
            FROM best b
            JOIN parents p ON p.collection = %(collection)s AND p.doc_id = b.doc_id
            JOIN children ch ON ch.collection = %(collection)s AND ch.child_id = b.child_id
            ORDER BY b.score DESC, p.doc_id
            LIMIT %(k)s"""
        with self._tx() as conn:
            if self._iterative_scan is None:
                row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
                self._iterative_scan = row is not None and _version_tuple(row["extversion"]) >= (0, 8)
            ef_search = max(
                params.hnsw_ef_search, params.dense_top_k
            )  # the scan must be able to return dense_top_k rows
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", [str(ef_search)])
            if self._iterative_scan:
                conn.execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
            rows = conn.execute(sql, values).fetchall()
        return [
            ParentHit(
                parent=Parent(
                    doc_id=r["doc_id"], source_id=r["source_id"], item_type=r["item_type"], label=r["label"], year=r["year"],
                    page_start=r["page_start"], page_end=r["page_end"], heading_path=r["heading_path"],
                    page_content=r["page_content"], metadata=r["metadata"],
                ),
                score=float(r["score"]),
                child_kind=r["child_kind"],
            )
            for r in rows
        ]  # fmt: skip

    def count_matching(self, collection: str, filter: SearchFilter, modality: Modality = "text") -> int:
        where, filter_params = filter_sql(filter)
        with self._tx() as conn:
            row = conn.execute(
                f"SELECT count(*) AS n FROM children WHERE collection = %(collection)s AND modality = %(modality)s{where}",
                {"collection": collection, "modality": modality, **filter_params},
            ).fetchone()
        return int(row["n"])

    def entity_sources(self, collection: str, entity_norm: str, modality: Modality = "text") -> dict[str, int]:
        if not entity_norm:
            return {}
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT source_id, count(*) AS n FROM children WHERE collection = %s AND modality = %s "
                "AND regexp_replace(lower(content), '[^a-z0-9]+', '', 'g') LIKE %s GROUP BY source_id ORDER BY source_id",
                [collection, modality, f"%{entity_norm}%"],
            ).fetchall()
        return {r["source_id"]: int(r["n"]) for r in rows}

    def catalog(self, collection: str) -> Catalog:
        with self._tx() as conn:
            docs = conn.execute(
                "SELECT d.source_id, d.title, d.year, d.venue, d.authors, d.arxiv_id, d.doi, "
                "count(p.doc_id) FILTER (WHERE p.item_type = 'section') AS sections, "
                "count(p.doc_id) FILTER (WHERE p.item_type = 'table') AS tables, "
                "count(p.doc_id) FILTER (WHERE p.item_type = 'figure') AS figures "
                "FROM documents d LEFT JOIN parents p ON p.collection = d.collection AND p.source_id = d.source_id "
                "WHERE d.collection = %s GROUP BY d.source_id, d.title, d.year, d.venue, d.authors, d.arxiv_id, d.doi "
                "ORDER BY d.source_id",
                [collection],
            ).fetchall()
            labels = conn.execute(
                "SELECT source_id, label FROM parents WHERE collection = %s AND item_type IN ('table', 'figure') AND label <> '' "
                "ORDER BY source_id, CASE item_type WHEN 'table' THEN 0 ELSE 1 END, ord",
                [collection],
            ).fetchall()
        by_source: dict[str, list[str]] = {}
        for r in labels:
            by_source.setdefault(r["source_id"], []).append(r["label"])
        return Catalog(
            sources=[
                CatalogSource(
                    source_id=d["source_id"], title=d["title"], year=d["year"], venue=d["venue"], authors=d["authors"],
                    arxiv_id=d["arxiv_id"], doi=d["doi"],
                    counts={"section": d["sections"], "table": d["tables"], "figure": d["figures"]},
                    labels=by_source.get(d["source_id"], []),
                )
                for d in docs
            ]
        )  # fmt: skip

    def page_texts(self, collection: str, source_id: str) -> list[str]:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT pages FROM documents WHERE collection = %s AND source_id = %s", [collection, source_id]
            ).fetchone()
        return list(row["pages"]) if row else []
