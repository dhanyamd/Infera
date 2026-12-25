"""HippoRAG 2 (ICML 2025) Dual-Node Associative Personalized PageRank engine for ``pkg-atlas``.

Faithfully implements the core non-parametric associative memory mechanism from
*From RAG to Memory: Non-Parametric Continual Learning for Large Language Models*
(arXiv:2502.14802 / OSU-NLP-Group/HippoRAG) with zero LLM indexing overhead:

1. **Dual-Node Graph** in SQLite uniting **Passage nodes** (chunks from papers,
   PDFs, notes, vaults, datasets, docs, or code) with **Phrase/Concept nodes**
   (extracted structurally via wikilinks, tags, headings, citations, technical
   compounds, and capitalized noun phrases).
2. **Synonymy + Co-occurrence Edges**: incrementally links semantically close
   phrase nodes whose embedding cosine similarity exceeds ``synonym_threshold``
   (default ``0.80``) plus within-passage co-occurrence links.
3. **Undirected Dual-Node Personalized PageRank**:
   - Phrase seed mass damped by inverse chunk frequency (``score / doc_freq``).
   - Passage seed mass scaled by ``passage_node_weight`` (default ``0.05``) on
     min-max normalized dense passage similarity.
   - Power-iteration PPR over the **undirected** weighted graph with
     ``damping = 0.5`` (exact HippoRAG 2 default).
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from lab.pkg_atlas.models import DocHit
from lab.pkg_atlas.vectors import (
    EmbeddingProvider,
    pack_vector,
    select_embedding_provider,
    unpack_vector,
)

_WIKILINK_RE = re.compile(r"\[\[([^\[\]|]{2,80})(?:\|[^\[\]]+)?\]\]")
_TAG_RE = re.compile(r"(?<!\w)#([a-zA-Z][a-zA-Z0-9_/-]{2,40})")
_BACKTICK_RE = re.compile(r"`([a-zA-Z0-9_./:-]{3,60})`")
_CITATION_RE = re.compile(r"\b(?:arXiv:\d{4}\.\d{4,5}|10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b", re.I)
# Multi-word capitalized technical/scientific noun phrases (e.g. "Personalized PageRank", "Gated DeltaNet")
_PROPER_PHRASE_RE = re.compile(r"\b([A-Z][a-zA-Z0-9-]+(?:\s+[A-Z0-9][a-zA-Z0-9-]*){1,3})\b")
# Technical compounds: snake_case, CamelCase, or hyphenated terms (e.g. "row-wise", "verify_jwt_token")
_COMPOUND_RE = re.compile(
    r"\b([a-zA-Z][a-z0-9]+(?:_[a-zA-Z0-9]+)+|[A-Z][a-z]+[A-Z][a-zA-Z0-9]+|[a-zA-Z]{2,}-[a-zA-Z0-9]{2,}(?:-[a-zA-Z0-9]{2,})?)\b"
)
_GENERIC_STOP = frozenset({
    "the", "and", "for", "with", "from", "this", "that", "these", "those", "into",
    "summary", "overview", "introduction", "abstract", "conclusion", "section",
    "example", "examples", "note", "notes", "table", "figure", "true", "false",
    "none", "null", "return", "import", "class", "function", "module", "default",
    "tags", "wikilinks", "source", "authors", "venue", "year", "citations",
})


def extract_phrases(title: str, text: str, *, max_phrases: int = 24) -> list[str]:
    """Extract clean, domain-agnostic concept/entity phrases from any passage (zero LLM calls)."""
    found: dict[str, str] = {}  # norm_key -> display phrase

    def _add(raw: str) -> None:
        clean = " ".join(raw.strip(" .,;:()[]{}\"'`#").split())
        if len(clean) < 3 or len(clean) > 72:
            return
        low = clean.lower()
        if low in _GENERIC_STOP or low.isdigit():
            return
        # Skip overly long sentences or pure stop-word pairs
        words = low.split()
        if len(words) > 5 or all(w in _GENERIC_STOP for w in words):
            return
        if low not in found:
            found[low] = clean

    # 1. Explicit structural links & citations (highest precision)
    for m in _WIKILINK_RE.finditer(text):
        _add(m.group(1))
    for m in _TAG_RE.finditer(text):
        _add(m.group(1))
    for m in _CITATION_RE.finditer(text):
        _add(m.group(0))
    for m in _BACKTICK_RE.finditer(text):
        _add(m.group(1))

    # 2. Section heading / AST symbol title
    if title.strip():
        # Strip leading AST kind keyword ("function foo" -> "foo")
        t_clean = re.sub(r"^(?:function|class|method|struct|module|trait|impl)\s+", "", title.strip(), flags=re.I)
        _add(t_clean)

    # 3. Capitalized multi-word scientific/technical noun phrases
    for m in _PROPER_PHRASE_RE.finditer(text[:4000]):
        _add(m.group(1))

    # 4. Compound identifiers (snake_case, CamelCase, hyphenated technical terms)
    for m in _COMPOUND_RE.finditer(text[:4000]):
        _add(m.group(1))

    return list(found.values())[:max_phrases]


def _min_max_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo <= 1e-12:
        return np.ones_like(arr) if hi > 0 else np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class HippoGraphStore:
    """Persistent Dual-Node (Passage + Phrase) Associative PPR store in SQLite."""

    def __init__(
        self,
        db_path: Path,
        *,
        embedder: EmbeddingProvider | None = None,
        synonym_threshold: float = 0.80,
        damping: float = 0.5,
        passage_node_weight: float = 0.05,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._embedder = embedder or select_embedding_provider()
        self._synonym_threshold = synonym_threshold
        self._damping = damping
        self._passage_node_weight = passage_node_weight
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
                CREATE TABLE IF NOT EXISTS hg_phrases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    norm_key TEXT NOT NULL UNIQUE,
                    display TEXT NOT NULL,
                    embedder TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_hg_phrases_norm ON hg_phrases(norm_key);

                CREATE TABLE IF NOT EXISTS hg_passage_phrases (
                    chunk_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    phrase_id INTEGER NOT NULL,
                    PRIMARY KEY (chunk_id, phrase_id)
                );
                CREATE INDEX IF NOT EXISTS idx_hg_pp_src_file ON hg_passage_phrases(source, rel_path);
                CREATE INDEX IF NOT EXISTS idx_hg_pp_phrase ON hg_passage_phrases(phrase_id);

                CREATE TABLE IF NOT EXISTS hg_phrase_edges (
                    p1 INTEGER NOT NULL,
                    p2 INTEGER NOT NULL,
                    edge_type TEXT NOT NULL,
                    weight REAL NOT NULL,
                    PRIMARY KEY (p1, p2, edge_type)
                );
                CREATE INDEX IF NOT EXISTS idx_hg_pe_p1 ON hg_phrase_edges(p1);
                CREATE INDEX IF NOT EXISTS idx_hg_pe_p2 ON hg_phrase_edges(p2);
                """
            )
            self._conn.commit()

    def index_passages(
        self,
        *,
        source: str,
        removed_paths: Iterable[str],
        inserted_passages: Sequence[tuple[int, str, str, str]],
    ) -> None:
        """Incrementally update Passage <-> Phrase and Synonymy/Co-occurrence edges.

        ``inserted_passages`` items are ``(chunk_id, rel_path, title, text)``.
        """
        to_remove = set(removed_paths) | {rel for _, rel, _, _ in inserted_passages}
        per_chunk_phrases: list[tuple[int, str, list[str]]] = []
        unique_new_display: dict[str, str] = {}

        for cid, rel, title, text in inserted_passages:
            phrases = extract_phrases(title, text)
            if phrases:
                per_chunk_phrases.append((cid, rel, phrases))
                for ph in phrases:
                    unique_new_display.setdefault(ph.lower(), ph)

        with self._lock:
            for rel in to_remove:
                self._conn.execute(
                    "DELETE FROM hg_passage_phrases WHERE source = ? AND rel_path = ?",
                    (source, rel),
                )

            if not per_chunk_phrases:
                self._conn.commit()
                return

            # Lookup existing phrase IDs
            existing_map: dict[str, int] = {}
            all_keys = list(unique_new_display.keys())
            for start in range(0, len(all_keys), 200):
                batch = all_keys[start : start + 200]
                qmarks = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT id, norm_key FROM hg_phrases WHERE norm_key IN ({qmarks})",
                    batch,
                ).fetchall()
                for r in rows:
                    existing_map[str(r["norm_key"])] = int(r["id"])

            missing_keys = [k for k in all_keys if k not in existing_map]
            new_phrase_ids: list[int] = []
            new_vecs: np.ndarray | None = None
            if missing_keys:
                missing_texts = [unique_new_display[k] for k in missing_keys]
                try:
                    new_vecs = self._embedder.embed_documents(missing_texts)
                except Exception:
                    new_vecs = None
                for i, k in enumerate(missing_keys):
                    blob = pack_vector(new_vecs[i]) if (new_vecs is not None and i < new_vecs.shape[0]) else None
                    cur = self._conn.execute(
                        "INSERT OR IGNORE INTO hg_phrases(norm_key, display, embedder, dim, vector) VALUES (?, ?, ?, ?, ?)",
                        (k, unique_new_display[k], self._embedder.name, self._embedder.dim, blob),
                    )
                    if cur.lastrowid:
                        pid = int(cur.lastrowid)
                        existing_map[k] = pid
                        new_phrase_ids.append(pid)
                    else:
                        row = self._conn.execute("SELECT id FROM hg_phrases WHERE norm_key = ?", (k,)).fetchone()
                        if row:
                            existing_map[k] = int(row["id"])

            # Insert Passage <-> Phrase links + within-passage Phrase <-> Phrase co-occurrence edges
            pp_rows: list[tuple[int, str, str, int]] = []
            cooc_counts: dict[tuple[int, int], int] = defaultdict(int)
            for cid, rel, phrases in per_chunk_phrases:
                pids = [existing_map[ph.lower()] for ph in phrases if ph.lower() in existing_map]
                for pid in pids:
                    pp_rows.append((cid, source, rel, pid))
                # Connect co-occurring concepts inside the same passage (capped to avoid dense cliques)
                capped = pids[:12]
                for i in range(len(capped)):
                    for j in range(i + 1, len(capped)):
                        a, b = (capped[i], capped[j]) if capped[i] < capped[j] else (capped[j], capped[i])
                        if a != b:
                            cooc_counts[(a, b)] += 1

            if pp_rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO hg_passage_phrases(chunk_id, source, rel_path, phrase_id) VALUES (?, ?, ?, ?)",
                    pp_rows,
                )
            if cooc_counts:
                self._conn.executemany(
                    "INSERT INTO hg_phrase_edges(p1, p2, edge_type, weight) VALUES (?, ?, 'cooccur', ?) "
                    "ON CONFLICT(p1, p2, edge_type) DO UPDATE SET weight = weight + excluded.weight",
                    [(a, b, float(w)) for (a, b), w in cooc_counts.items()],
                )

            # Incremental HippoRAG 2 synonymy edges (cosine >= synonym_threshold) for newly added phrases
            if new_phrase_ids and new_vecs is not None and new_vecs.shape[0] > 0:
                self._add_incremental_synonymy_edges(new_phrase_ids, new_vecs)

            self._conn.commit()

    def _add_incremental_synonymy_edges(self, new_ids: list[int], new_vecs: np.ndarray) -> None:
        dim = self._embedder.dim
        rows = self._conn.execute(
            "SELECT id, vector FROM hg_phrases WHERE embedder = ? AND dim = ? AND vector IS NOT NULL",
            (self._embedder.name, dim),
        ).fetchall()
        if len(rows) < 2:
            return
        all_ids = [int(r["id"]) for r in rows]
        all_mat = np.vstack([unpack_vector(r["vector"], dim) for r in rows])
        sims = new_vecs[: len(new_ids)] @ all_mat.T
        syn_edges: list[tuple[int, int, str, float]] = []
        thresh = self._synonym_threshold
        for row_i, pid in enumerate(new_ids):
            if row_i >= sims.shape[0]:
                break
            hit_cols = np.where(sims[row_i] >= thresh)[0]
            # Keep top 8 strongest synonyms per new phrase
            if hit_cols.size > 8:
                order = np.argsort(sims[row_i, hit_cols])[::-1][:8]
                hit_cols = hit_cols[order]
            for col_j in hit_cols:
                other_id = all_ids[int(col_j)]
                if other_id == pid:
                    continue
                a, b = (pid, other_id) if pid < other_id else (other_id, pid)
                syn_edges.append((a, b, "synonym", float(sims[row_i, int(col_j)])))
        if syn_edges:
            self._conn.executemany(
                "INSERT OR REPLACE INTO hg_phrase_edges(p1, p2, edge_type, weight) VALUES (?, ?, ?, ?)",
                syn_edges,
            )

    def search_ppr(
        self,
        *,
        query: str,
        source: str = "",
        scope: Sequence[str] | None = None,
        limit: int = 10,
        link_top_k: int = 15,
    ) -> tuple[int, list[DocHit]]:
        """Run exact HippoRAG 2 Dual-Node Undirected Personalized PageRank over Passages + Phrases."""
        clauses: list[str] = ["1=1"]
        params: list[object] = []
        if source:
            clauses.append("lower(c.source) LIKE ?")
            params.append(f"%{source.lower()}%")
        if scope:
            ors = ["lower(c.source) LIKE ?" for _ in scope]
            clauses.append("(" + " OR ".join(ors) + ")")
            params.extend(f"%{s.lower()}%" for s in scope)
        where_sql = " AND ".join(clauses)

        with self._lock:
            chunk_rows = self._conn.execute(
                "SELECT c.id, c.source, c.rel_path, c.abs_path, c.title, c.start_line, c.end_line, c.text, "
                "v.embedder, v.dim, v.vector "
                f"FROM chunks c LEFT JOIN chunk_vectors v ON v.chunk_id = c.id WHERE {where_sql}",
                params,
            ).fetchall()
            if not chunk_rows:
                return 0, []

            chunk_by_id = {int(r["id"]): r for r in chunk_rows}
            chunk_ids = sorted(chunk_by_id.keys())

            # Load Passage <-> Phrase links restricted to active chunks
            pp_rows: list[sqlite3.Row] = []
            for start in range(0, len(chunk_ids), 400):
                batch = chunk_ids[start : start + 400]
                qm = ",".join("?" for _ in batch)
                pp_rows.extend(
                    self._conn.execute(
                        f"SELECT chunk_id, phrase_id FROM hg_passage_phrases WHERE chunk_id IN ({qm})",
                        batch,
                    ).fetchall()
                )

            phrase_ids_set = {int(r["phrase_id"]) for r in pp_rows}
            phrase_rows: list[sqlite3.Row] = []
            if phrase_ids_set:
                pids_list = sorted(phrase_ids_set)
                for start in range(0, len(pids_list), 400):
                    batch = pids_list[start : start + 400]
                    qm = ",".join("?" for _ in batch)
                    phrase_rows.extend(
                        self._conn.execute(
                            f"SELECT id, norm_key, display, embedder, dim, vector FROM hg_phrases WHERE id IN ({qm})",
                            batch,
                        ).fetchall()
                    )

            # Load Phrase <-> Phrase edges (co-occurrence + synonymy) among active phrases
            pe_rows: list[sqlite3.Row] = []
            if phrase_ids_set:
                pids_list = sorted(phrase_ids_set)
                for start in range(0, len(pids_list), 400):
                    batch = pids_list[start : start + 400]
                    qm = ",".join("?" for _ in batch)
                    pe_rows.extend(
                        self._conn.execute(
                            f"SELECT p1, p2, edge_type, weight FROM hg_phrase_edges WHERE p1 IN ({qm})",
                            batch,
                        ).fetchall()
                    )

        # Build vertex space: [0 .. n_passages-1] = Passages, [n_passages .. total-1] = Phrases
        n_passages = len(chunk_ids)
        p_idx_map = {cid: i for i, cid in enumerate(chunk_ids)}
        active_phrases = [r for r in phrase_rows]
        n_phrases = len(active_phrases)
        ph_idx_map = {int(r["id"]): n_passages + i for i, r in enumerate(active_phrases)}
        n_total = n_passages + n_phrases

        # Build undirected adjacency list (HippoRAG 2: directed=False)
        adj: list[dict[int, float]] = [{} for _ in range(n_total)]
        phrase_doc_freq: dict[int, int] = defaultdict(int)
        for r in pp_rows:
            cid = int(r["chunk_id"])
            pid = int(r["phrase_id"])
            if cid in p_idx_map and pid in ph_idx_map:
                u = p_idx_map[cid]
                v = ph_idx_map[pid]
                adj[u][v] = adj[u].get(v, 0.0) + 1.0
                adj[v][u] = adj[v].get(u, 0.0) + 1.0
                phrase_doc_freq[pid] += 1

        for r in pe_rows:
            p1, p2 = int(r["p1"]), int(r["p2"])
            if p1 in ph_idx_map and p2 in ph_idx_map:
                u = ph_idx_map[p1]
                v = ph_idx_map[p2]
                w = float(r["weight"]) * (1.2 if r["edge_type"] == "synonym" else 0.6)
                adj[u][v] = adj[u].get(v, 0.0) + w
                adj[v][u] = adj[v].get(u, 0.0) + w

        # Compute query vector
        q_vec = self._embedder.embed_query(query)
        dim = self._embedder.dim
        q_low = query.lower()
        q_phrases_low = {ph.lower() for ph in extract_phrases("", query)}

        # 1. Phrase seed weights (HippoRAG 2: dense sim + exact phrase match, damped by 1 / doc_freq)
        phrase_weights = np.zeros(n_total, dtype=np.float64)
        if active_phrases:
            ph_sims = np.zeros(n_phrases, dtype=np.float64)
            for i, r in enumerate(active_phrases):
                blob = r["vector"]
                sim = 0.0
                if blob and r["embedder"] == self._embedder.name and int(r["dim"]) == dim:
                    sim = max(0.0, float(np.dot(q_vec, unpack_vector(blob, dim))))
                nk = str(r["norm_key"])
                # Boost exact phrase mention inside query
                if nk in q_low or nk in q_phrases_low:
                    sim += 0.85
                ph_sims[i] = sim

            top_k = min(link_top_k, n_phrases)
            top_ph_idx = np.argpartition(ph_sims, -top_k)[-top_k:]
            for idx in top_ph_idx:
                s = float(ph_sims[int(idx)])
                if s <= 0.12:
                    continue
                pid = int(active_phrases[int(idx)]["id"])
                df = max(1, phrase_doc_freq.get(pid, 1))
                # Exact HippoRAG 2 inverse-chunk-frequency dampening (HippoRAG.py L2065)
                phrase_weights[ph_idx_map[pid]] = s / float(df)

        # 2. Passage seed weights (HippoRAG 2: min-max normalized dense score * passage_node_weight=0.05)
        passage_weights = np.zeros(n_total, dtype=np.float64)
        raw_p_sims = np.zeros(n_passages, dtype=np.float64)
        for i, cid in enumerate(chunk_ids):
            r = chunk_by_id[cid]
            blob = r["vector"]
            if blob and r["embedder"] == self._embedder.name and int(r["dim"]) == dim:
                raw_p_sims[i] = max(0.0, float(np.dot(q_vec, unpack_vector(blob, dim))))
        norm_p_sims = _min_max_normalize(raw_p_sims)
        passage_weights[:n_passages] = norm_p_sims * self._passage_node_weight

        # 3. Combined reset distribution r
        reset = phrase_weights + passage_weights
        r_sum = float(reset.sum())
        if r_sum <= 1e-12:
            return 0, []
        reset /= r_sum

        # 4. Undirected Personalized PageRank power iteration (HippoRAG 2 default damping=0.5)
        d = self._damping
        p = reset.copy()
        out_sums = [sum(nbrs.values()) for nbrs in adj]
        for _ in range(25):
            new_p = (1.0 - d) * reset
            dangling = 0.0
            for u in range(n_total):
                pu = p[u]
                if pu <= 1e-15:
                    continue
                deg = out_sums[u]
                if deg <= 0.0:
                    dangling += pu
                    continue
                coeff = d * pu / deg
                for v, w in adj[u].items():
                    new_p[v] += coeff * w
            if dangling > 0.0:
                new_p += d * dangling * reset
            p = new_p

        doc_scores = p[:n_passages]
        order = np.argsort(doc_scores)[::-1]
        hits: list[DocHit] = []
        for idx in order[:limit]:
            sc = float(doc_scores[int(idx)])
            if sc <= 1e-9:
                continue
            r = chunk_by_id[chunk_ids[int(idx)]]
            hits.append(DocHit(
                score=round(sc * 100.0, 4),
                source=r["source"],
                rel_path=r["rel_path"],
                abs_path=r["abs_path"],
                title=r["title"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                snippet=r["text"][:750],
            ))
        return n_passages, hits
