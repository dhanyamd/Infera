"""Zero-setup local SQLite cross-agent tiered memory and handoff store.

Lets multiple AI coding/research agents (Cursor, Claude Code, Codex, Sagent,
Antigravity) share persistent discoveries, repo conventions, facts, and
structured handoff packets across sessions with hybrid FTS5 + vector search.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from lab.pkg_atlas.models import (
    HandoffPacket,
    HandoffResult,
    MemoryEntry,
    MemorySaveResult,
    MemorySearchResult,
    MemoryTier,
)
from lab.pkg_atlas.vectors import (
    EmbeddingProvider,
    pack_vector,
    rrf_fuse,
    select_embedding_provider,
    unpack_vector,
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _fts_expr(query: str) -> str:
    terms = [t for t in _TOKEN_RE.findall(query) if len(t) > 1 or t.isdigit()]
    return " OR ".join(f'"{t}"*' for t in terms[:12]) if terms else ""


class AgentMemoryStore:
    """Thread-safe local SQLite tiered memory & cross-agent handoff engine."""

    def __init__(
        self,
        db_path: Path,
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._embedder = embedder or select_embedding_provider()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=15000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    citations TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL,
                    embedder TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_mem_proj_tier ON agent_memories(project, tier);
                CREATE VIRTUAL TABLE IF NOT EXISTS agent_memories_fts USING fts5(
                    project,
                    tier,
                    title,
                    content,
                    tags,
                    content='agent_memories',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );
                CREATE TRIGGER IF NOT EXISTS agent_memories_ai AFTER INSERT ON agent_memories BEGIN
                    INSERT INTO agent_memories_fts(rowid, project, tier, title, content, tags)
                    VALUES (new.id, new.project, new.tier, new.title, new.content, new.tags);
                END;
                CREATE TRIGGER IF NOT EXISTS agent_memories_ad AFTER DELETE ON agent_memories BEGIN
                    INSERT INTO agent_memories_fts(agent_memories_fts, rowid, project, tier, title, content, tags)
                    VALUES ('delete', old.id, old.project, old.tier, old.title, old.content, old.tags);
                END;

                CREATE TABLE IF NOT EXISTS agent_handoffs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project TEXT NOT NULL,
                    source_agent TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    edited_files TEXT NOT NULL,
                    open_questions TEXT NOT NULL,
                    next_steps TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_handoff_proj ON agent_handoffs(project, created_at DESC);
                """
            )
            self._conn.commit()

    def save_memory(
        self,
        *,
        content: str,
        title: str = "",
        project: str = "default",
        tier: MemoryTier = "fact",
        tags: list[str] | None = None,
        citations: list[str] | None = None,
        agent: str = "",
        ttl_seconds: float | None = None,
    ) -> MemorySaveResult:
        now = time.time()
        exp = (now + ttl_seconds) if (ttl_seconds is not None and ttl_seconds > 0) else None
        clean_tags = [t.strip() for t in (tags or []) if t.strip()]
        clean_cites = [c.strip() for c in (citations or []) if c.strip()]
        embed_text = f"{title}\n{content}\n{' '.join(clean_tags)}"
        try:
            vec = self._embedder.embed_documents([embed_text])[0]
            vec_blob = pack_vector(vec)
            emb_name = self._embedder.name
            emb_dim = self._embedder.dim
        except Exception:
            vec_blob = None
            emb_name = ""
            emb_dim = 0

        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO agent_memories(project, tier, title, content, tags, citations, agent, created_at, expires_at, embedder, dim, vector) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project.strip() or "default",
                    tier,
                    title.strip(),
                    content.strip(),
                    json.dumps(clean_tags),
                    json.dumps(clean_cites),
                    agent.strip(),
                    now,
                    exp,
                    emb_name,
                    emb_dim,
                    vec_blob,
                ),
            )
            row_id = int(cur.lastrowid or 0)
            self._conn.commit()

        return MemorySaveResult(
            entry=MemoryEntry(
                id=row_id,
                project=project.strip() or "default",
                tier=tier,
                title=title.strip(),
                content=content.strip(),
                tags=clean_tags,
                citations=clean_cites,
                agent=agent.strip(),
                created_at=now,
                expires_at=exp,
                score=1.0,
            )
        )

    def search_memories(
        self,
        *,
        query: str = "",
        project: str = "",
        tier: str = "",
        limit: int = 10,
    ) -> MemorySearchResult:
        now = time.time()
        with self._lock:
            # Prune expired scratchpad/TTL memories lazily
            self._conn.execute("DELETE FROM agent_memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            self._conn.commit()

            filters = ["1=1"]
            params: list[object] = []
            if project:
                filters.append("lower(m.project) = ?")
                params.append(project.strip().lower())
            if tier:
                filters.append("lower(m.tier) = ?")
                params.append(tier.strip().lower())
            where_sql = " AND ".join(filters)

            if not query.strip():
                rows = self._conn.execute(
                    f"SELECT m.* FROM agent_memories m WHERE {where_sql} ORDER BY m.created_at DESC LIMIT ?",
                    [*params, limit],
                ).fetchall()
                entries = [self._row_to_entry(r, 1.0) for r in rows]
                return MemorySearchResult(
                    query=query, project=project, tier=tier, total_matches=len(entries), entries=entries,
                )

            # 1. FTS5 BM25 ranking
            fts_ids: list[int] = []
            expr = _fts_expr(query)
            if expr:
                fts_rows = self._conn.execute(
                    f"SELECT m.id FROM agent_memories_fts JOIN agent_memories m ON m.id = agent_memories_fts.rowid "
                    f"WHERE agent_memories_fts MATCH ? AND {where_sql} ORDER BY bm25(agent_memories_fts) LIMIT 50",
                    [expr, *params],
                ).fetchall()
                fts_ids = [int(r["id"]) for r in fts_rows]

            # 2. Vector cosine ranking
            vec_ids: list[int] = []
            all_rows = self._conn.execute(
                f"SELECT m.* FROM agent_memories m WHERE {where_sql}",
                params,
            ).fetchall()
            row_by_id = {int(r["id"]): r for r in all_rows}

            try:
                q_vec = self._embedder.embed_query(query)
                scored_vec: list[tuple[float, int]] = []
                for r in all_rows:
                    blob = r["vector"]
                    if blob and r["embedder"] == self._embedder.name and int(r["dim"]) == self._embedder.dim:
                        d_vec = unpack_vector(blob, self._embedder.dim)
                        sim = float(np.dot(q_vec, d_vec))
                        if sim > 0.05:
                            scored_vec.append((sim, int(r["id"])))
                scored_vec.sort(key=lambda x: -x[0])
                vec_ids = [cid for _, cid in scored_vec[:50]]
            except Exception:
                vec_ids = []

            fused = rrf_fuse([fts_ids, vec_ids], weights=[1.2, 1.0])
            ranked_ids = sorted(fused, key=lambda cid: -fused[cid])[:limit]
            entries = [
                self._row_to_entry(row_by_id[cid], round(fused[cid] * 100.0, 3))
                for cid in ranked_ids
                if cid in row_by_id
            ]
            return MemorySearchResult(
                query=query,
                project=project,
                tier=tier,
                total_matches=len(fused),
                entries=entries,
            )

    def save_handoff(
        self,
        *,
        project: str = "default",
        source_agent: str = "",
        summary: str,
        plan: list[str] | None = None,
        edited_files: list[str] | None = None,
        open_questions: list[str] | None = None,
        next_steps: list[str] | None = None,
    ) -> HandoffResult:
        now = time.time()
        proj = project.strip() or "default"
        p_plan = [x.strip() for x in (plan or []) if x.strip()]
        p_files = [x.strip() for x in (edited_files or []) if x.strip()]
        p_qs = [x.strip() for x in (open_questions or []) if x.strip()]
        p_next = [x.strip() for x in (next_steps or []) if x.strip()]

        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO agent_handoffs(project, source_agent, summary, plan, edited_files, open_questions, next_steps, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    proj,
                    source_agent.strip(),
                    summary.strip(),
                    json.dumps(p_plan),
                    json.dumps(p_files),
                    json.dumps(p_qs),
                    json.dumps(p_next),
                    now,
                ),
            )
            hid = int(cur.lastrowid or 0)
            total = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM agent_handoffs WHERE lower(project) = ?",
                    (proj.lower(),),
                ).fetchone()[0]
            )
            self._conn.commit()

        # Also index a searchable summary into agent_memories (tier="handoff")
        self.save_memory(
            project=proj,
            tier="handoff",
            title=f"Handoff from {source_agent or 'agent'}",
            content=f"{summary}\nNext steps: {'; '.join(p_next)}\nEdited: {', '.join(p_files)}",
            tags=["handoff", *([source_agent] if source_agent else [])],
            citations=p_files,
            agent=source_agent,
        )

        return HandoffResult(
            action="saved",
            handoff=HandoffPacket(
                id=hid,
                project=proj,
                source_agent=source_agent.strip(),
                summary=summary.strip(),
                plan=p_plan,
                edited_files=p_files,
                open_questions=p_qs,
                next_steps=p_next,
                created_at=now,
            ),
            history_count=total,
        )

    def load_latest_handoff(self, *, project: str = "default") -> HandoffResult:
        proj = project.strip() or "default"
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agent_handoffs WHERE lower(project) = ? ORDER BY created_at DESC LIMIT 1",
                (proj.lower(),),
            ).fetchone()
            total = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM agent_handoffs WHERE lower(project) = ?",
                    (proj.lower(),),
                ).fetchone()[0]
            )
        if row is None:
            return HandoffResult(action="empty", handoff=None, history_count=0)
        return HandoffResult(
            action="loaded",
            handoff=HandoffPacket(
                id=int(row["id"]),
                project=row["project"],
                source_agent=row["source_agent"],
                summary=row["summary"],
                plan=json.loads(row["plan"]),
                edited_files=json.loads(row["edited_files"]),
                open_questions=json.loads(row["open_questions"]),
                next_steps=json.loads(row["next_steps"]),
                created_at=float(row["created_at"]),
            ),
            history_count=total,
        )

    @staticmethod
    def _row_to_entry(r: sqlite3.Row, score: float) -> MemoryEntry:
        return MemoryEntry(
            id=int(r["id"]),
            project=r["project"],
            tier=r["tier"],
            title=r["title"],
            content=r["content"],
            tags=json.loads(r["tags"]),
            citations=json.loads(r["citations"]),
            agent=r["agent"],
            created_at=float(r["created_at"]),
            expires_at=float(r["expires_at"]) if r["expires_at"] is not None else None,
            score=score,
        )
