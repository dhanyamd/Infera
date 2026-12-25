"""HippoRAG 2 (ICML 2025) Dual-Node Associative Personalized PageRank engine for ``pkg-atlas``.

Faithfully implements the non-parametric associative memory mechanism from
*From RAG to Memory: Non-Parametric Continual Learning for Large Language Models*
(arXiv:2502.14802 / OSU-NLP-Group/HippoRAG) with **zero hardcoded stop-word lists
or domain regexes**:

1. **Pluggable ``PhraseExtractor`` Protocol**:
   - ``StatisticalPhraseExtractor`` (zero-LLM offline default): extracts candidate
     unigrams & bigrams and ranks them purely by **corpus-derived TF-IDF** so
     high-frequency filler words in *any* language or domain are automatically
     suppressed mathematically while high-specificity bridge concepts rise to the top.
   - ``OpenIEExtractor`` (opt-in via ``PKG_ATLAS_OPENIE=1``): runs exact HippoRAG 2
     LLM OpenIE ``(subject, predicate, object)`` triple extraction.
2. **Dual-Node Graph** in SQLite uniting **Passage nodes** with **Phrase nodes**,
   plus incremental **Synonymy edges** (``cosine >= 0.80``) and within-passage
   co-occurrence / OpenIE relation edges.
3. **Undirected Dual-Node Personalized PageRank** (``directed=False``, ``damping=0.5``,
   phrase seeds damped by ``1 / doc_freq``, passage seeds scaled by
   ``passage_node_weight = 0.05`` on min-max normalized dense similarity).
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import sqlite3
import subprocess
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

from lab.pkg_atlas.models import DocHit
from lab.pkg_atlas.vectors import (
    EmbeddingProvider,
    pack_vector,
    select_embedding_provider,
    unpack_vector,
)

# Pure Unicode token tokenizer (no hardcoded keywords, no language/domain-specific patterns)
_TOKEN_RE = re.compile(r"\w[\w.:/-]*\w|\w{3,}", re.UNICODE)


class PhraseExtractor(Protocol):
    """Pluggable extractor returning ``(phrases, relation_triples)`` per passage."""

    def extract_batch(
        self,
        passages: Sequence[tuple[str, str]],
        *,
        max_phrases: int = 20,
    ) -> list[tuple[list[str], list[tuple[str, str, str]]]]: ...


def _tokenize_terms(text: str) -> list[str]:
    return [m.group(0) for m in _TOKEN_RE.finditer(text[:5000]) if len(m.group(0)) >= 3 and not m.group(0).isdigit()]


class StatisticalPhraseExtractor:
    """Zero-hardcoding corpus-statistical TF-IDF keyphrase extractor (works in any domain/language)."""

    def extract_batch(
        self,
        passages: Sequence[tuple[str, str]],
        *,
        max_phrases: int = 20,
    ) -> list[tuple[list[str], list[tuple[str, str, str]]]]:
        if not passages:
            return []

        per_doc_counts: list[Counter[str]] = []
        display_map: dict[str, str] = {}
        df: Counter[str] = Counter()

        for title, text in passages:
            combined = f"{title}\n{text}" if title.strip() else text
            toks = _tokenize_terms(combined)
            cands: Counter[str] = Counter()
            for tok in toks:
                low = tok.lower()
                cands[low] += 1
                display_map.setdefault(low, tok)
            # Adjacent bigrams capture multi-word concepts ("Kestrel Syndrome", "Personalized PageRank")
            for i in range(len(toks) - 1):
                bg_disp = f"{toks[i]} {toks[i + 1]}"
                bg_low = bg_disp.lower()
                if len(bg_low) <= 64:
                    cands[bg_low] += 1
                    display_map.setdefault(bg_low, bg_disp)
            per_doc_counts.append(cands)
            for k in cands:
                df[k] += 1

        n_docs = len(passages)
        results: list[tuple[list[str], list[tuple[str, str, str]]]] = []
        for cands in per_doc_counts:
            if not cands:
                results.append(([], []))
                continue
            scored: list[tuple[float, str]] = []
            for term, tf in cands.items():
                doc_f = df[term]
                # When indexing a multi-doc batch, suppress ubiquitous terms automatically via IDF
                if n_docs >= 4 and (doc_f / n_docs) > 0.65:
                    continue
                idf = math.log((n_docs + 1.0) / (doc_f + 1.0)) + 1.0
                # Mild preference for multi-word or longer specific terms over 3-letter tokens
                len_factor = 1.0 + min(0.5, len(term) / 24.0)
                scored.append((tf * idf * len_factor, term))
            scored.sort(key=lambda x: (-x[0], x[1]))
            phrases = [display_map[term] for _, term in scored[:max_phrases]]
            results.append((phrases, []))
        return results


class OpenIEExtractor:
    """Faithful HippoRAG 2 LLM OpenIE ``(subject, predicate, object)`` triple extractor (opt-in)."""

    def __init__(self, command: Sequence[str] | None = None) -> None:
        if command is not None:
            self._command = tuple(command)
        elif env_cmd := os.environ.get("PKG_ATLAS_OPENIE_CMD", "").strip():
            self._command = tuple(shlex.split(env_cmd))
        else:
            self._command = ("claude", "-p", "--model", "haiku", "--tools", "")
        self._fallback = StatisticalPhraseExtractor()

    def extract_batch(
        self,
        passages: Sequence[tuple[str, str]],
        *,
        max_phrases: int = 20,
    ) -> list[tuple[list[str], list[tuple[str, str, str]]]]:
        out: list[tuple[list[str], list[tuple[str, str, str]]]] = []
        for title, text in passages:
            prompt = (
                "Extract factual OpenIE triples from the passage below as JSON: "
                '{"triples": [["subject", "predicate", "object"], ...]}. '
                "Return ONLY valid JSON.\n\n"
                f"Title: {title}\nPassage:\n{text[:2500]}"
            )
            try:
                proc = subprocess.run(
                    list(self._command),
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=30.0,
                    check=True,
                )
                raw = proc.stdout.strip()
                if raw.startswith("```"):
                    lines = raw.splitlines()
                    raw = "\n".join(lines[1:-1]).strip() if len(lines) >= 2 else raw
                parsed = json.loads(raw)
                triples: list[tuple[str, str, str]] = []
                phrases: list[str] = []
                seen: set[str] = set()
                for item in parsed.get("triples") or []:
                    if isinstance(item, list) and len(item) == 3:
                        s, p, o = (str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip())
                        if s and o:
                            triples.append((s, p or "related_to", o))
                            for ent in (s, o):
                                if ent.lower() not in seen:
                                    seen.add(ent.lower())
                                    phrases.append(ent)
                if phrases:
                    out.append((phrases[:max_phrases], triples))
                    continue
            except Exception:
                pass
            out.append(self._fallback.extract_batch([(title, text)], max_phrases=max_phrases)[0])
        return out


def extract_phrases(title: str, text: str, *, max_phrases: int = 20) -> list[str]:
    """Convenience single-passage wrapper around ``StatisticalPhraseExtractor``."""
    return StatisticalPhraseExtractor().extract_batch([(title, text)], max_phrases=max_phrases)[0][0]


def _select_phrase_extractor() -> PhraseExtractor:
    if os.environ.get("PKG_ATLAS_OPENIE", "").strip().lower() in ("1", "true", "yes"):
        return OpenIEExtractor()
    return StatisticalPhraseExtractor()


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
        extractor: PhraseExtractor | None = None,
        synonym_threshold: float = 0.80,
        damping: float = 0.5,
        passage_node_weight: float = 0.05,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._embedder = embedder or select_embedding_provider()
        self._extractor = extractor or _select_phrase_extractor()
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
        """Incrementally update Passage <-> Phrase, OpenIE/co-occurrence, and Synonymy edges."""
        to_remove = set(removed_paths) | {rel for _, rel, _, _ in inserted_passages}
        extracted = self._extractor.extract_batch(
            [(title, text) for _, _, title, text in inserted_passages],
            max_phrases=20,
        )

        per_chunk: list[tuple[int, str, list[str], list[tuple[str, str, str]]]] = []
        unique_new_display: dict[str, str] = {}
        for (cid, rel, _, _), (phrases, triples) in zip(inserted_passages, extracted):
            if phrases or triples:
                per_chunk.append((cid, rel, phrases, triples))
                for ph in phrases:
                    unique_new_display.setdefault(ph.lower(), ph)
                for s, _, o in triples:
                    unique_new_display.setdefault(s.lower(), s)
                    unique_new_display.setdefault(o.lower(), o)

        with self._lock:
            for rel in to_remove:
                self._conn.execute(
                    "DELETE FROM hg_passage_phrases WHERE source = ? AND rel_path = ?",
                    (source, rel),
                )

            if not per_chunk:
                self._conn.commit()
                return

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

            pp_rows: list[tuple[int, str, str, int]] = []
            rel_edges: dict[tuple[int, int, str], float] = defaultdict(float)
            for cid, rel, phrases, triples in per_chunk:
                pids = [existing_map[ph.lower()] for ph in phrases if ph.lower() in existing_map]
                for pid in pids:
                    pp_rows.append((cid, source, rel, pid))
                if triples:
                    for s, _, o in triples:
                        ps = existing_map.get(s.lower())
                        po = existing_map.get(o.lower())
                        if ps and po and ps != po:
                            a, b = (ps, po) if ps < po else (po, ps)
                            rel_edges[(a, b, "openie")] += 1.5
                else:
                    capped = pids[:10]
                    for i in range(len(capped)):
                        for j in range(i + 1, len(capped)):
                            a, b = (capped[i], capped[j]) if capped[i] < capped[j] else (capped[j], capped[i])
                            if a != b:
                                rel_edges[(a, b, "cooccur")] += 1.0

            if pp_rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO hg_passage_phrases(chunk_id, source, rel_path, phrase_id) VALUES (?, ?, ?, ?)",
                    pp_rows,
                )
            if rel_edges:
                self._conn.executemany(
                    "INSERT INTO hg_phrase_edges(p1, p2, edge_type, weight) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(p1, p2, edge_type) DO UPDATE SET weight = weight + excluded.weight",
                    [(a, b, et, float(w)) for (a, b, et), w in rel_edges.items()],
                )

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
        """Run HippoRAG 2 Dual-Node Undirected Personalized PageRank over Passages + Phrases."""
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

        n_passages = len(chunk_ids)
        p_idx_map = {cid: i for i, cid in enumerate(chunk_ids)}
        active_phrases = list(phrase_rows)
        n_phrases = len(active_phrases)
        ph_idx_map = {int(r["id"]): n_passages + i for i, r in enumerate(active_phrases)}
        n_total = n_passages + n_phrases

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
                mult = 1.4 if r["edge_type"] == "openie" else (1.2 if r["edge_type"] == "synonym" else 0.5)
                w = float(r["weight"]) * mult
                adj[u][v] = adj[u].get(v, 0.0) + w
                adj[v][u] = adj[v].get(u, 0.0) + w

        q_vec = self._embedder.embed_query(query)
        dim = self._embedder.dim
        q_low = query.lower()
        q_tokens = {t.lower() for t in _tokenize_terms(query)}

        # 1. Phrase seed weights: dense similarity + exact match, damped by 1 / doc_freq (HippoRAG 2 L2065)
        phrase_weights = np.zeros(n_total, dtype=np.float64)
        if active_phrases:
            ph_sims = np.zeros(n_phrases, dtype=np.float64)
            for i, r in enumerate(active_phrases):
                blob = r["vector"]
                sim = 0.0
                if blob and r["embedder"] == self._embedder.name and int(r["dim"]) == dim:
                    sim = max(0.0, float(np.dot(q_vec, unpack_vector(blob, dim))))
                nk = str(r["norm_key"])
                if nk in q_low or nk in q_tokens:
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
                # Automatic corpus-level hub suppression (zero hardcoded stop words)
                if n_passages >= 6 and (df / n_passages) > 0.5:
                    continue
                phrase_weights[ph_idx_map[pid]] = s / float(df)

        # 2. Passage seed weights: min-max normalized dense score * passage_node_weight (0.05)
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
