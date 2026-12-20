"""Persistent SQLite FTS5 + incremental file-sync store for ``pkg-atlas``."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

from lab.pkg_atlas.models import DocChunk, DocHit, IndexedSourceInfo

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
    # Prefix-OR allows Porter stemming + partial identifier matching, BM25 ranks full coverage highest
    return " OR ".join(f'"{t}"*' for t in terms[:12])


class FTSChunkStore:
    """Thread-safe persistent SQLite FTS5 chunk store with incremental file sync."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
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
                END;
                """
            )
            self._conn.commit()

    def list_sources(self) -> list[IndexedSourceInfo]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sources ORDER BY source").fetchall()
            return [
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
        """Apply incremental inserts/deletes for changed & removed files inside one transaction."""
        with self._lock:
            to_delete = set(removed_paths) | set(changed_chunks)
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
                if rel in to_delete or rel in changed_chunks:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO files(source, rel_path, abs_path, mtime_ns, size_bytes) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (source, rel, abs_p, mtime_ns, size_b),
                    )
            for rel, chunks in changed_chunks.items():
                self._conn.executemany(
                    "INSERT INTO chunks(source, rel_path, abs_path, title, start_line, end_line, text) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (c.source, c.rel_path, c.abs_path, c.title, c.start_line, c.end_line, c.text)
                        for c in chunks
                    ],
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
            return IndexedSourceInfo(
                source=source,
                kind=kind,  # type: ignore[arg-type]
                root_path=root_path,
                file_count=int(file_cnt),
                chunk_count=int(chunk_cnt),
                python_packages=list(python_packages),
            )

    def search(
        self,
        *,
        query: str,
        source: str = "",
        mode: str = "bm25",
        limit: int = 10,
    ) -> tuple[int, list[DocHit]]:
        with self._lock:
            if mode == "grep":
                try:
                    rx = re.compile(query, re.I)
                except re.error:
                    rx = re.compile(re.escape(query), re.I)
                if source:
                    rows = self._conn.execute(
                        "SELECT source, rel_path, abs_path, title, start_line, end_line, text "
                        "FROM chunks WHERE lower(source) LIKE ?",
                        (f"%{source.lower()}%",),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT source, rel_path, abs_path, title, start_line, end_line, text FROM chunks"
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

            expr = _fts_query_expr(query)
            if not expr:
                return 0, []
            sql = (
                "SELECT c.source, c.rel_path, c.abs_path, c.title, c.start_line, c.end_line, c.text, "
                "bm25(chunks_fts, 0.5, 2.0, 2.5, 1.0) AS rank "
                "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                "WHERE chunks_fts MATCH ? "
            )
            params: list[object] = [expr]
            if source:
                sql += "AND lower(c.source) LIKE ? "
                params.append(f"%{source.lower()}%")
            sql += "ORDER BY rank LIMIT ?"
            params.append(max(limit * 4, 40))

            rows = self._conn.execute(sql, params).fetchall()
            q_tri = _trigrams(query)
            scored: list[DocHit] = []
            for r in rows:
                bm25_pos = max(0.01, -float(r["rank"]))
                tri_bonus = _trigram_cosine(q_tri, f"{r['rel_path']} {r['title']} {r['text']}")
                combined = round(bm25_pos + 3.0 * tri_bonus, 3)
                scored.append(DocHit(
                    score=combined,
                    source=r["source"],
                    rel_path=r["rel_path"],
                    abs_path=r["abs_path"],
                    title=r["title"],
                    start_line=r["start_line"],
                    end_line=r["end_line"],
                    snippet=r["text"][:700],
                ))
            scored.sort(key=lambda h: (-h.score, h.source, h.rel_path, h.start_line))
            return len(scored), scored[:limit]
