"""Persistent SQLite FTS5 + Quality-First Neural Vector + Cross-Encoder Rerank + Line-Grep store."""

from __future__ import annotations

import fnmatch
import json
import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from lab.pkg_atlas.hippograph import HippoGraphStore
from lab.pkg_atlas.models import DocChunk, DocHit, GrepHit, GrepResult, IndexedSourceInfo
from lab.pkg_atlas.vectors import (
    EmbeddingProvider,
    LexicalProximityReranker,
    LocalSemanticHashEmbedder,
    RerankerProvider,
    VectorIndex,
    local_rerank_score,
    pack_vector,
    rrf_fuse,
    select_embedding_provider,
    select_reranker_provider,
    unpack_vector,
)

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _trigrams(text: str) -> Counter[str]:
    clean = " ".join(text.lower().split())
    if len(clean) < 3:
        return Counter({clean: 1}) if clean else Counter()
    return Counter(clean[i : i + 3] for i in range(len(clean) - 2))


def _trigram_cosine(q_tri: Counter[str], doc_text: str) -> float:
    if not q_tri:
        return 0.0
    d_tri = _trigrams(doc_text[:1500])
    if not d_tri:
        return 0.0
    dot = sum(min(cnt, d_tri[g]) for g, cnt in q_tri.items() if g in d_tri)
    denom = max(1, sum(q_tri.values()))
    return dot / denom


def _fts_query_expr(query: str) -> str:
    terms = [t for t in _FTS_TOKEN_RE.findall(query) if len(t) > 1 or t.isdigit()]
    if not terms:
        return ""
    return " OR ".join(f'"{t}"*' for t in terms[:12])


class FTSChunkStore:
    """Thread-safe persistent SQLite FTS5 + dense neural vector + cross-encoder + regex grep store."""

    def __init__(
        self,
        db_path: Path,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._embedder = embedder or select_embedding_provider()
        self._reranker = reranker or select_reranker_provider()
        self._write_version = 0
        self._vec_cache: dict[tuple[str, str, tuple[str, ...]], tuple[int, VectorIndex]] = {}
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._hippo = HippoGraphStore(db_path, embedder=self._embedder, reranker=self._reranker)

    @property
    def hippo(self) -> HippoGraphStore:
        return self._hippo

    @property
    def embedder(self) -> EmbeddingProvider:
        return self._embedder

    @property
    def reranker_name(self) -> str:
        return self._reranker.name

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=15000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    source TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    root_path TEXT NOT NULL,
                    file_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    python_packages TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS files (
                    source TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    abs_path TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    PRIMARY KEY (source, rel_path)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    abs_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    text TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_source_file ON chunks(source, rel_path);
                CREATE TABLE IF NOT EXISTS chunk_vectors (
                    chunk_id INTEGER PRIMARY KEY,
                    embedder TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    source,
                    rel_path,
                    title,
                    text,
                    content='chunks',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, source, rel_path, title, text)
                    VALUES (new.id, new.source, new.rel_path, new.title, new.text);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, source, rel_path, title, text)
                    VALUES ('delete', old.id, old.source, old.rel_path, old.title, old.text);
                    DELETE FROM chunk_vectors WHERE chunk_id = old.id;
                END;
                """
            )
            self._conn.commit()

    def list_sources(self, *, scope: Sequence[str] | None = None) -> list[IndexedSourceInfo]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sources ORDER BY source").fetchall()
            out = [
                IndexedSourceInfo(
                    source=r["source"],
                    kind=r["kind"],
                    root_path=r["root_path"],
                    file_count=r["file_count"],
                    chunk_count=r["chunk_count"],
                    python_packages=json.loads(r["python_packages"]),
                )
                for r in rows
            ]
            if scope:
                low_scope = [s.lower() for s in scope]
                out = [
                    info for info in out
                    if any(sc in info.source.lower() for sc in low_scope)
                ]
            return out

    def get_source(self, source: str) -> IndexedSourceInfo | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM sources WHERE source = ?", (source,)).fetchone()
            if r is None:
                return None
            return IndexedSourceInfo(
                source=r["source"],
                kind=r["kind"],
                root_path=r["root_path"],
                file_count=r["file_count"],
                chunk_count=r["chunk_count"],
                python_packages=json.loads(r["python_packages"]),
            )

    def file_fingerprints(self, source: str) -> dict[str, tuple[int, int]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT rel_path, mtime_ns, size_bytes FROM files WHERE source = ?",
                (source,),
            ).fetchall()
            return {r["rel_path"]: (int(r["mtime_ns"]), int(r["size_bytes"])) for r in rows}

    def upsert_incremental(
        self,
        *,
        source: str,
        kind: str,
        root_path: str,
        python_packages: list[str],
        file_meta: dict[str, tuple[str, int, int]],
        changed_chunks: dict[str, list[DocChunk]],
        removed_paths: Iterable[str],
    ) -> IndexedSourceInfo:
        """Apply incremental inserts/deletes + dense vector embeddings inside one transaction."""
        flat_chunks: list[DocChunk] = []
        for chunks in changed_chunks.values():
            flat_chunks.extend(chunks)

        vectors_mat: np.ndarray | None = None
        if flat_chunks:
            embed_inputs = [
                f"{c.rel_path} {c.title}\n{c.text[:3500]}"
                for c in flat_chunks
            ]
            try:
                vectors_mat = self._embedder.embed_documents(embed_inputs)
            except Exception:
                vectors_mat = None

        removed_set = set(removed_paths)
        to_delete = removed_set | set(changed_chunks)
        emb_name = self._embedder.name
        emb_dim = self._embedder.dim

        with self._lock:
            for rel in to_delete:
                self._conn.execute(
                    "DELETE FROM chunks WHERE source = ? AND rel_path = ?",
                    (source, rel),
                )
                self._conn.execute(
                    "DELETE FROM files WHERE source = ? AND rel_path = ?",
                    (source, rel),
                )
            for rel, (abs_p, mtime_ns, size_b) in file_meta.items():
                if rel in to_delete:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO files(source, rel_path, abs_path, mtime_ns, size_bytes) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (source, rel, abs_p, mtime_ns, size_b),
                    )

            vec_rows: list[tuple[int, str, int, bytes]] = []
            inserted_passages: list[tuple[int, str, str, str]] = []
            for idx, c in enumerate(flat_chunks):
                cur = self._conn.execute(
                    "INSERT INTO chunks(source, rel_path, abs_path, title, start_line, end_line, text) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (c.source, c.rel_path, c.abs_path, c.title, c.start_line, c.end_line, c.text),
                )
                cid = int(cur.lastrowid or 0)
                inserted_passages.append((cid, c.rel_path, c.title, c.text))
                if vectors_mat is not None and idx < vectors_mat.shape[0]:
                    vec_rows.append((cid, emb_name, emb_dim, pack_vector(vectors_mat[idx])))

            if vec_rows:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO chunk_vectors(chunk_id, embedder, dim, vector) VALUES (?, ?, ?, ?)",
                    vec_rows,
                )

            file_cnt = self._conn.execute(
                "SELECT COUNT(*) FROM files WHERE source = ?", (source,),
            ).fetchone()[0]
            chunk_cnt = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE source = ?", (source,),
            ).fetchone()[0]
            self._conn.execute(
                "INSERT OR REPLACE INTO sources(source, kind, root_path, file_count, chunk_count, python_packages, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (source, kind, root_path, file_cnt, chunk_cnt, json.dumps(python_packages), time.time()),
            )
            self._conn.commit()
            self._write_version += 1
            self._vec_cache.clear()
            info = IndexedSourceInfo(
                source=source,
                kind=kind,  # type: ignore[arg-type]
                root_path=root_path,
                file_count=int(file_cnt),
                chunk_count=int(chunk_cnt),
                python_packages=list(python_packages),
            )

        if inserted_passages or to_delete:
            self._hippo.index_passages(
                source=source,
                removed_paths=to_delete,
                inserted_passages=inserted_passages,
            )
        return info

    def _scope_sql(
        self,
        *,
        col: str,
        source: str = "",
        scope: Sequence[str] | None = None,
    ) -> tuple[str, list[object]]:
        parts: list[str] = []
        params: list[object] = []
        if source:
            parts.append(f"lower({col}) LIKE ?")
            params.append(f"%{source.lower()}%")
        if scope:
            ors = [f"lower({col}) LIKE ?" for _ in scope]
            parts.append("(" + " OR ".join(ors) + ")")
            params.extend(f"%{s.lower()}%" for s in scope)
        if not parts:
            return "", []
        return " AND " + " AND ".join(parts), params

    def _backfill_missing_vectors(self, chunk_rows: Sequence[sqlite3.Row]) -> None:
        emb_name = self._embedder.name
        emb_dim = self._embedder.dim
        missing = [
            r for r in chunk_rows
            if r["vector"] is None or r["embedder"] != emb_name or int(r["dim"]) != emb_dim
        ]
        if not missing:
            return
        texts = [f"{r['rel_path']} {r['title']}\n{r['text'][:3500]}" for r in missing]
        try:
            mat = self._embedder.embed_documents(texts)
        except Exception:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO chunk_vectors(chunk_id, embedder, dim, vector) VALUES (?, ?, ?, ?)",
                [
                    (int(r["id"]), self._embedder.name, self._embedder.dim, pack_vector(mat[i]))
                    for i, r in enumerate(missing)
                    if i < mat.shape[0]
                ],
            )
            self._conn.commit()
            self._write_version += 1
            self._vec_cache.clear()

    def _load_vector_index(
        self,
        *,
        source: str,
        scope: Sequence[str] | None,
        sc_sql: str,
        sc_params: list[object],
        row_cache: dict[int, sqlite3.Row],
    ) -> VectorIndex | None:
        emb_name = self._embedder.name
        dim = self._embedder.dim
        cache_key = (emb_name, source.lower(), tuple(s.lower() for s in (scope or ())))
        cached = self._vec_cache.get(cache_key)
        if cached is not None and cached[0] == self._write_version:
            return cached[1]

        cand_rows = self._conn.execute(
            "SELECT c.id, c.source, c.rel_path, c.abs_path, c.title, c.start_line, c.end_line, c.text, "
            "v.embedder, v.dim, v.vector "
            f"FROM chunks c LEFT JOIN chunk_vectors v ON v.chunk_id = c.id "
            f"WHERE 1=1{sc_sql}",
            sc_params,
        ).fetchall()
        if cand_rows and any(
            r["vector"] is None or r["embedder"] != emb_name or int(r["dim"]) != dim for r in cand_rows
        ):
            self._backfill_missing_vectors(cand_rows)
            emb_name = self._embedder.name
            dim = self._embedder.dim
            cand_rows = self._conn.execute(
                "SELECT c.id, c.source, c.rel_path, c.abs_path, c.title, c.start_line, c.end_line, c.text, "
                "v.embedder, v.dim, v.vector "
                f"FROM chunks c LEFT JOIN chunk_vectors v ON v.chunk_id = c.id "
                f"WHERE 1=1{sc_sql}",
                sc_params,
            ).fetchall()

        ids_arr: list[int] = []
        vecs_list: list[np.ndarray] = []
        for r in cand_rows:
            cid = int(r["id"])
            row_cache.setdefault(cid, r)
            blob = r["vector"]
            if blob and r["embedder"] == emb_name and int(r["dim"]) == dim:
                ids_arr.append(cid)
                vecs_list.append(unpack_vector(blob, dim))

        if not vecs_list:
            return None
        vindex = VectorIndex(ids_arr, np.vstack(vecs_list))
        if len(self._vec_cache) > 16:
            self._vec_cache.clear()
        self._vec_cache[cache_key] = (self._write_version, vindex)
        return vindex

    def _hydrate_rows(self, chunk_ids: Sequence[int], row_cache: dict[int, sqlite3.Row]) -> None:
        missing = [cid for cid in chunk_ids if cid not in row_cache]
        if not missing:
            return
        for start in range(0, len(missing), 200):
            batch = missing[start : start + 200]
            qm = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT id, source, rel_path, abs_path, title, start_line, end_line, text "
                f"FROM chunks WHERE id IN ({qm})",
                batch,
            ).fetchall()
            for r in rows:
                row_cache[int(r["id"])] = r

    def search(
        self,
        *,
        query: str,
        source: str = "",
        mode: str = "hybrid",
        limit: int = 10,
        scope: Sequence[str] | None = None,
    ) -> tuple[int, list[DocHit]]:
        """Search indexed chunks using ``hybrid``, ``hippo``, ``semantic``, ``bm25``, or ``grep``."""
        if mode == "hippo":
            return self._hippo.search_ppr(
                query=query, source=source, scope=scope, limit=limit,
            )
        with self._lock:
            sc_sql, sc_params = self._scope_sql(col="c.source", source=source, scope=scope)

            if mode == "grep":
                try:
                    rx = re.compile(query, re.I)
                except re.error:
                    rx = re.compile(re.escape(query), re.I)
                rows = self._conn.execute(
                    f"SELECT c.source, c.rel_path, c.abs_path, c.title, c.start_line, c.end_line, c.text "
                    f"FROM chunks c WHERE 1=1{sc_sql}",
                    sc_params,
                ).fetchall()
                hits: list[DocHit] = []
                for r in rows:
                    matches = rx.findall(r["text"])
                    if matches:
                        hits.append(DocHit(
                            score=float(len(matches)),
                            source=r["source"],
                            rel_path=r["rel_path"],
                            abs_path=r["abs_path"],
                            title=r["title"],
                            start_line=r["start_line"],
                            end_line=r["end_line"],
                            snippet=r["text"][:700],
                        ))
                hits.sort(key=lambda h: (-h.score, h.source, h.rel_path, h.start_line))
                return len(hits), hits[:limit]

            # 1. BM25 lexical candidates
            bm25_ids: list[int] = []
            bm25_scores: dict[int, float] = {}
            row_cache: dict[int, sqlite3.Row] = {}
            if mode in ("bm25", "hybrid"):
                expr = _fts_query_expr(query)
                if expr:
                    rows = self._conn.execute(
                        "SELECT c.id, c.source, c.rel_path, c.abs_path, c.title, c.start_line, c.end_line, c.text, "
                        "bm25(chunks_fts, 0.5, 2.0, 2.5, 1.0) AS rank "
                        f"FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                        f"WHERE chunks_fts MATCH ?{sc_sql} ORDER BY rank LIMIT ?",
                        [expr, *sc_params, max(limit * 6, 60)],
                    ).fetchall()
                    for r in rows:
                        cid = int(r["id"])
                        row_cache[cid] = r
                        bm25_ids.append(cid)
                        bm25_scores[cid] = max(0.01, -float(r["rank"]))

            if mode == "bm25":
                q_tri = _trigrams(query)
                scored_bm25: list[DocHit] = []
                for cid in bm25_ids:
                    r = row_cache[cid]
                    tri_bonus = _trigram_cosine(q_tri, f"{r['rel_path']} {r['title']} {r['text']}")
                    combined = round(bm25_scores[cid] + 3.0 * tri_bonus, 3)
                    scored_bm25.append(DocHit(
                        score=combined,
                        source=r["source"],
                        rel_path=r["rel_path"],
                        abs_path=r["abs_path"],
                        title=r["title"],
                        start_line=r["start_line"],
                        end_line=r["end_line"],
                        snippet=r["text"][:700],
                    ))
                scored_bm25.sort(key=lambda h: (-h.score, h.source, h.rel_path, h.start_line))
                return len(scored_bm25), scored_bm25[:limit]

            # 2. Dense vector candidates via exact BLAS (<4096) or automatic IVF ANN (>=4096)
            vec_ids: list[int] = []
            vec_sims: dict[int, float] = {}
            q_vec: np.ndarray | None = None
            try:
                q_vec = self._embedder.embed_query(query)
                vindex = self._load_vector_index(
                    source=source, scope=scope, sc_sql=sc_sql, sc_params=sc_params, row_cache=row_cache,
                )
                if vindex is not None:
                    for cid, sim in vindex.search(q_vec, top_k=max(limit * 6, 60), min_sim=0.05):
                        vec_ids.append(cid)
                        vec_sims[cid] = sim
            except Exception:
                vec_ids = []

            # 2b. Triple-Fusion Channel 3 (mode="hybrid"): HippoRAG 2 Recognition Memory + Dual-Node CSR PPR
            hippo_ids: list[int] = []
            hippo_rr: dict[int, float] = {}
            if mode == "hybrid":
                try:
                    _, h_ranked = self._hippo.search_ppr_ranked(
                        query=query,
                        source=source,
                        scope=scope,
                        limit=max(limit * 3, 25),
                        q_vec=q_vec,
                    )
                    for rank_i, (cid, _sc, r) in enumerate(h_ranked, start=1):
                        row_cache.setdefault(cid, r)
                        hippo_ids.append(cid)
                        # Reciprocal-rank normalized associative score in (0, 1] preserves 2-hop bridge ranks
                        hippo_rr[cid] = 1.0 / float(rank_i)
                except Exception:
                    hippo_ids = []

            if mode == "semantic":
                pool_ids = vec_ids[: max(limit * 3, 25)]
                base_map = {cid: vec_sims.get(cid, 0.0) for cid in pool_ids}
            else:
                # 3-Way RRF fusing BM25 (exact lexical) + Dense Neural (1-hop semantic) + HippoRAG 2 (multi-hop PPR)
                if hippo_ids:
                    rrf_w = [1.0, 0.9, 1.35] if isinstance(self._embedder, LocalSemanticHashEmbedder) else [0.80, 1.15, 1.35]
                    fused = rrf_fuse([bm25_ids, vec_ids, hippo_ids], weights=rrf_w, k=60)
                else:
                    rrf_w = [1.25, 1.0] if isinstance(self._embedder, LocalSemanticHashEmbedder) else [0.85, 1.35]
                    fused = rrf_fuse([bm25_ids, vec_ids], weights=rrf_w, k=60)
                pool_ids = sorted(fused, key=lambda cid: -fused[cid])[: max(limit * 3, 25)]
                base_map = {cid: fused[cid] * 60.0 for cid in pool_ids}

            if not pool_ids:
                return 0, []

            self._hydrate_rows(pool_ids, row_cache)
            pool_ids = [cid for cid in pool_ids if cid in row_cache]

            # 3. Cross-encoder rerank fused with HippoRAG-2 associative rank (preserves both 1-hop precision & 2-hop bridges!)
            final_scores: dict[int, float] = {}
            if not isinstance(self._reranker, LexicalProximityReranker) and len(pool_ids) > 1:
                try:
                    docs_text = [
                        f"{row_cache[cid]['rel_path']} {row_cache[cid]['title']}\n{row_cache[cid]['text'][:2000]}"
                        for cid in pool_ids
                    ]
                    reranked = self._reranker.rerank(query, docs_text, top_k=len(pool_ids))
                    if reranked:
                        ce_vals = [sc for _, sc in reranked]
                        ce_lo, ce_hi = min(ce_vals), max(ce_vals)
                        ce_span = (ce_hi - ce_lo) if (ce_hi - ce_lo) > 1e-9 else 1.0
                        base_vals = [base_map[cid] for cid in pool_ids]
                        b_lo, b_hi = min(base_vals), max(base_vals)
                        b_span = (b_hi - b_lo) if (b_hi - b_lo) > 1e-9 else 1.0
                        has_hippo = bool(hippo_rr)
                        for idx_in_pool, rel_score in reranked:
                            if 0 <= idx_in_pool < len(pool_ids):
                                cid = pool_ids[idx_in_pool]
                                ce_norm = (rel_score - ce_lo) / ce_span
                                b_norm = (base_map[cid] - b_lo) / b_span
                                if has_hippo:
                                    h_norm = hippo_rr.get(cid, 0.0)
                                    # Max-evidence triple fusion: strong 1-hop Cross-Encoder OR strong multi-hop HippoRAG-2
                                    # bridge both survive without a 1-hop cross-encoder demoting zero-overlap 2-hop bridges
                                    primary = max(ce_norm, 0.90 * h_norm)
                                    agreement = 0.5 * (ce_norm + h_norm)
                                    final_scores[cid] = round((0.70 * primary + 0.15 * agreement + 0.15 * b_norm) * 10.0, 4)
                                else:
                                    final_scores[cid] = round((0.85 * ce_norm + 0.15 * b_norm) * 10.0, 4)
                except Exception:
                    final_scores = {}

            if not final_scores:
                for cid in pool_ids:
                    r = row_cache[cid]
                    final_scores[cid] = local_rerank_score(
                        query,
                        title=r["title"],
                        rel_path=r["rel_path"],
                        text=r["text"],
                        base_score=base_map[cid],
                    )

            ranked = sorted(final_scores, key=lambda cid: -final_scores[cid])
            out_hits = [
                DocHit(
                    score=final_scores[cid],
                    source=row_cache[cid]["source"],
                    rel_path=row_cache[cid]["rel_path"],
                    abs_path=row_cache[cid]["abs_path"],
                    title=row_cache[cid]["title"],
                    start_line=row_cache[cid]["start_line"],
                    end_line=row_cache[cid]["end_line"],
                    snippet=row_cache[cid]["text"][:750],
                )
                for cid in ranked[:limit]
            ]
            total_cands = len(set(bm25_ids) | set(vec_ids) | set(hippo_ids))
            return total_cands, out_hits

    def grep_lines(
        self,
        *,
        pattern: str,
        source: str = "",
        path_glob: str = "",
        context_lines: int = 2,
        case_sensitive: bool = False,
        scope: Sequence[str] | None = None,
        limit: int = 40,
    ) -> GrepResult:
        """Exact line-level regex search across all indexed files with before/after context."""
        flags = 0 if case_sensitive else re.I
        try:
            rx = re.compile(pattern, flags)
        except re.error:
            rx = re.compile(re.escape(pattern), flags)

        with self._lock:
            sc_sql, sc_params = self._scope_sql(col="source", source=source, scope=scope)
            file_rows = self._conn.execute(
                f"SELECT source, rel_path, abs_path FROM files WHERE 1=1{sc_sql} ORDER BY source, rel_path",
                sc_params,
            ).fetchall()

        hits: list[GrepHit] = []
        matched_files: set[str] = set()
        total_matches = 0
        ctx = max(0, min(context_lines, 6))

        for fr in file_rows:
            rel = fr["rel_path"]
            if path_glob and not (fnmatch.fnmatch(rel, path_glob) or fnmatch.fnmatch(Path(rel).name, path_glob)):
                continue
            abs_p = Path(fr["abs_path"])
            if not abs_p.is_file():
                continue
            try:
                lines = abs_p.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            file_had_hit = False
            for idx, line in enumerate(lines):
                if rx.search(line):
                    total_matches += 1
                    file_had_hit = True
                    if len(hits) < limit:
                        before = [lines[j][:240] for j in range(max(0, idx - ctx), idx)]
                        after = [lines[j][:240] for j in range(idx + 1, min(len(lines), idx + 1 + ctx))]
                        hits.append(GrepHit(
                            source=fr["source"],
                            rel_path=rel,
                            abs_path=str(abs_p),
                            lineno=idx + 1,
                            line=line[:320],
                            context_before=before,
                            context_after=after,
                        ))
            if file_had_hit:
                matched_files.add(f"{fr['source']}:{rel}")

        return GrepResult(
            pattern=pattern,
            source_filter=source,
            path_glob=path_glob,
            total_matches=total_matches,
            files_matched=len(matched_files),
            hits=hits,
        )
