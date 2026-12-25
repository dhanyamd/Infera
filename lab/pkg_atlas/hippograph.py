"""HippoRAG 2 (ICML 2025) Dual-Node Associative Personalized PageRank + Recognition Memory engine.

Faithfully implements the full non-parametric associative memory architecture from
*From RAG to Memory: Non-Parametric Continual Learning for Large Language Models*
(arXiv:2502.14802 / OSU-NLP-Group/HippoRAG) with **zero hardcoded stop-word lists
or domain regexes**:

1. **Quality-First Pluggable ``PhraseExtractor`` Protocol**:
   - ``OpenIEExtractor`` (auto-selected whenever an LLM API key or CLI command is
     configured, or ``PKG_ATLAS_OPENIE=1``): extracts full ``(subject, predicate, object)``
     triples stored with predicates in ``hg_chunk_edges``.
   - ``StatisticalPhraseExtractor`` (zero-LLM offline fallback): Unicode unigrams &
     bigrams ranked strictly by corpus-derived TF-IDF + automatic high-DF suppression.
2. **Recognition Memory Fact/Phrase Filtering (HippoRAG 2 Section 3.3)**:
   - Filters top-K candidate facts/phrases before seeding PPR using either **LLM
     Recognition Memory** (when an LLM provider is configured, matching ``rerank_facts``)
     or **Neural Cross-Encoder Recognition Memory** (``Voyage`` / ``Cohere`` / ``Jina`` /
     local PyTorch ``cross-encoder/ms-marco-MiniLM-L-6-v2`` on MPS/CUDA/CPU) so
     irrelevant lexical hubs are pruned before graph propagation.
   - If Recognition Memory approves no facts, cleanly falls back to passage-seeded PPR.
3. **Vectorized ``scipy.sparse`` Dual-Node Undirected Personalized PageRank**:
   - Passage + Phrase dual-node undirected graph with synonymy edges (``cosine >= 0.80``),
     ``damping = 0.5``, phrase seeds damped by ``1 / doc_freq``, passage seeds scaled by
     ``passage_node_weight = 0.05`` on min-max normalized dense similarity, solved via
     vectorized CSR matrix-vector multiplication (``P_T @ p``).
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np
from scipy import sparse

from lab.pkg_atlas.llm import active_llm_provider, call_llm
from lab.pkg_atlas.models import DocHit
from lab.pkg_atlas.vectors import (
    EmbeddingProvider,
    LexicalProximityReranker,
    RerankerProvider,
    pack_vector,
    select_embedding_provider,
    select_reranker_provider,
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
            uni_scored: list[tuple[float, str]] = []
            bi_scored: list[tuple[float, str]] = []
            for term, tf in cands.items():
                doc_f = df[term]
                if n_docs >= 4 and (doc_f / n_docs) > 0.65:
                    continue
                idf = math.log((n_docs + 1.0) / (doc_f + 1.0)) + 1.0
                # Cross-document bridge bonus: terms appearing in 2..30% of docs actually link passages
                bridge_boost = 1.35 if (n_docs >= 4 and 2 <= doc_f <= max(2, int(n_docs * 0.30))) else 1.0
                score = tf * idf * bridge_boost * (1.0 + min(0.35, len(term) / 32.0))
                if " " in term:
                    bi_scored.append((score, term))
                else:
                    uni_scored.append((score, term))
            uni_scored.sort(key=lambda x: (-x[0], x[1]))
            bi_scored.sort(key=lambda x: (-x[0], x[1]))
            # Interleave top unigrams and bigrams so long bigrams never starve rare single-token bridge entities
            half = max(1, max_phrases // 2)
            merged: list[str] = []
            u_list = [display_map[t] for _, t in uni_scored[: max_phrases]]
            b_list = [display_map[t] for _, t in bi_scored[: half]]
            for i in range(max(len(u_list), len(b_list))):
                if i < len(u_list):
                    merged.append(u_list[i])
                if i < len(b_list):
                    merged.append(b_list[i])
                if len(merged) >= max_phrases:
                    break
            results.append((merged[:max_phrases], []))
        return results


class OpenIEExtractor:
    """Faithful HippoRAG 2 LLM OpenIE ``(subject, predicate, object)`` triple extractor."""

    def __init__(self, command: Sequence[str] | None = None) -> None:
        self._command = tuple(command) if command else None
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
            raw, err = call_llm(
                prompt,
                json_mode=True,
                command=self._command,
                cmd_env="PKG_ATLAS_OPENIE_CMD",
                timeout=30.0,
            )
            if not err and raw:
                try:
                    cleaned = raw.strip()
                    if cleaned.startswith("```"):
                        lines = cleaned.splitlines()
                        cleaned = "\n".join(lines[1:-1]).strip() if len(lines) >= 2 else cleaned
                    parsed = json.loads(cleaned)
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
    flag = os.environ.get("PKG_ATLAS_OPENIE", "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return StatisticalPhraseExtractor()
    if flag in ("1", "true", "yes", "on") or active_llm_provider(cmd_env="PKG_ATLAS_OPENIE_CMD"):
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


def _solve_sparse_ppr(
    n_total: int,
    rows: list[int],
    cols: list[int],
    weights: list[float],
    reset: np.ndarray,
    *,
    damping: float = 0.5,
    max_iter: int = 40,
    tol: float = 1e-6,
) -> np.ndarray:
    """Vectorized CSR sparse Personalized PageRank power iteration."""
    if not rows:
        return reset.copy()
    adj = sparse.coo_matrix(
        (np.asarray(weights, dtype=np.float64), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_total, n_total),
    ).tocsr()
    out_deg = np.asarray(adj.sum(axis=1)).ravel()
    dangling_mask = out_deg <= 0.0
    inv_deg = np.where(dangling_mask, 0.0, 1.0 / np.maximum(out_deg, 1e-15))
    # Transition transpose P^T = A^T @ diag(1 / out_deg) so P^T @ p computes next rank in one SpMV
    trans_t = (adj.T.multiply(inv_deg)).tocsr()

    p = reset.copy()
    teleport = (1.0 - damping) * reset
    has_dangling = bool(dangling_mask.any())
    for _ in range(max_iter):
        new_p = teleport + damping * (trans_t @ p)
        if has_dangling:
            dang_mass = float(p[dangling_mask].sum())
            if dang_mass > 0.0:
                new_p += damping * dang_mass * reset
        delta = float(np.abs(new_p - p).sum())
        p = new_p
        if delta < tol:
            break
    return p


class HippoGraphStore:
    """Persistent Dual-Node (Passage + Phrase) Associative PPR + Recognition Memory store in SQLite."""

    def __init__(
        self,
        db_path: Path,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        extractor: PhraseExtractor | None = None,
        synonym_threshold: float = 0.80,
        damping: float = 0.5,
        passage_node_weight: float = 0.05,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._embedder = embedder or select_embedding_provider()
        self._reranker = reranker or select_reranker_provider()
        self._extractor = extractor or _select_phrase_extractor()
        self._synonym_threshold = synonym_threshold
        self._damping = damping
        self._passage_node_weight = passage_node_weight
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

                CREATE TABLE IF NOT EXISTS hg_chunk_edges (
                    chunk_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    p1 INTEGER NOT NULL,
                    p2 INTEGER NOT NULL,
                    edge_type TEXT NOT NULL,
                    predicate TEXT NOT NULL DEFAULT '',
                    weight REAL NOT NULL,
                    PRIMARY KEY (chunk_id, p1, p2, edge_type)
                );
                CREATE INDEX IF NOT EXISTS idx_hg_ce_src_file ON hg_chunk_edges(source, rel_path);
                CREATE INDEX IF NOT EXISTS idx_hg_ce_p1 ON hg_chunk_edges(p1);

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
            # Safe migration for DBs created before `predicate` column existed
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(hg_chunk_edges)").fetchall()}
            if "predicate" not in cols:
                self._conn.execute("ALTER TABLE hg_chunk_edges ADD COLUMN predicate TEXT NOT NULL DEFAULT ''")
            self._conn.commit()

    def index_passages(
        self,
        *,
        source: str,
        removed_paths: Iterable[str],
        inserted_passages: Sequence[tuple[int, str, str, str]],
    ) -> None:
        """Incrementally update Passage <-> Phrase, per-chunk relation triples, and Synonymy edges."""
        to_remove = set(removed_paths) | {rel for _, rel, _, _ in inserted_passages}
        extracted = (
            self._extractor.extract_batch(
                [(title, text) for _, _, title, text in inserted_passages],
                max_phrases=20,
            )
            if inserted_passages
            else []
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
                self._conn.execute(
                    "DELETE FROM hg_chunk_edges WHERE source = ? AND rel_path = ?",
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
            new_pairs: list[tuple[int, np.ndarray]] = []
            if missing_keys:
                missing_texts = [unique_new_display[k] for k in missing_keys]
                try:
                    new_vecs = self._embedder.embed_documents(missing_texts)
                except Exception:
                    new_vecs = None
                emb_name = self._embedder.name
                emb_dim = self._embedder.dim
                for i, k in enumerate(missing_keys):
                    vec_i = new_vecs[i] if (new_vecs is not None and i < new_vecs.shape[0]) else None
                    blob = pack_vector(vec_i) if vec_i is not None else None
                    cur = self._conn.execute(
                        "INSERT OR IGNORE INTO hg_phrases(norm_key, display, embedder, dim, vector) VALUES (?, ?, ?, ?, ?)",
                        (k, unique_new_display[k], emb_name, emb_dim, blob),
                    )
                    if cur.rowcount > 0 and cur.lastrowid:
                        pid = int(cur.lastrowid)
                        existing_map[k] = pid
                        if vec_i is not None:
                            new_pairs.append((pid, vec_i))
                    else:
                        row = self._conn.execute("SELECT id FROM hg_phrases WHERE norm_key = ?", (k,)).fetchone()
                        if row:
                            existing_map[k] = int(row["id"])

            pp_rows: list[tuple[int, str, str, int]] = []
            ce_rows: list[tuple[int, str, str, int, int, str, str, float]] = []
            for cid, rel, phrases, triples in per_chunk:
                pids = [existing_map[ph.lower()] for ph in phrases if ph.lower() in existing_map]
                for pid in pids:
                    pp_rows.append((cid, source, rel, pid))
                chunk_edges: dict[tuple[int, int, str], tuple[str, float]] = {}
                if triples:
                    for s, pred, o in triples:
                        ps = existing_map.get(s.lower())
                        po = existing_map.get(o.lower())
                        if ps and po and ps != po:
                            a, b = (ps, po) if ps < po else (po, ps)
                            prev_pred, prev_w = chunk_edges.get((a, b, "openie"), (pred, 0.0))
                            chunk_edges[(a, b, "openie")] = (prev_pred or pred, prev_w + 1.5)
                else:
                    capped = pids[:10]
                    for i in range(len(capped)):
                        for j in range(i + 1, len(capped)):
                            a, b = (capped[i], capped[j]) if capped[i] < capped[j] else (capped[j], capped[i])
                            if a != b:
                                _, prev_w = chunk_edges.get((a, b, "cooccur"), ("", 0.0))
                                chunk_edges[(a, b, "cooccur")] = ("", prev_w + 1.0)
                for (a, b, et), (pred_s, w) in chunk_edges.items():
                    ce_rows.append((cid, source, rel, a, b, et, pred_s, float(w)))

            if pp_rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO hg_passage_phrases(chunk_id, source, rel_path, phrase_id) VALUES (?, ?, ?, ?)",
                    pp_rows,
                )
            if ce_rows:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO hg_chunk_edges(chunk_id, source, rel_path, p1, p2, edge_type, predicate, weight) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    ce_rows,
                )

            if new_pairs:
                new_ids = [pid for pid, _ in new_pairs]
                new_mat = np.vstack([v for _, v in new_pairs])
                self._add_incremental_synonymy_edges(new_ids, new_mat)

            self._conn.commit()

    def _add_incremental_synonymy_edges(self, new_ids: list[int], new_vecs: np.ndarray) -> None:
        dim = self._embedder.dim
        emb_name = self._embedder.name
        rows = self._conn.execute(
            "SELECT id, vector FROM hg_phrases WHERE embedder = ? AND dim = ? AND vector IS NOT NULL",
            (emb_name, dim),
        ).fetchall()
        if len(rows) < 2:
            return
        all_ids = [int(r["id"]) for r in rows]
        all_mat = np.vstack([unpack_vector(r["vector"], dim) for r in rows])
        sims = new_vecs @ all_mat.T
        syn_edges: list[tuple[int, int, str, float]] = []
        thresh = self._synonym_threshold
        for row_i, pid in enumerate(new_ids):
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

    def _backfill_phrase_vectors(self, phrase_rows: Sequence[sqlite3.Row]) -> bool:
        """Re-embed any phrase rows missing vectors or built by a different embedder."""
        emb_name = self._embedder.name
        emb_dim = self._embedder.dim
        stale = [
            r for r in phrase_rows
            if r["vector"] is None or r["embedder"] != emb_name or int(r["dim"]) != emb_dim
        ]
        if not stale:
            return False
        texts = [str(r["display"]) for r in stale]
        try:
            mat = self._embedder.embed_documents(texts)
        except Exception:
            return False
        with self._lock:
            self._conn.executemany(
                "UPDATE hg_phrases SET embedder = ?, dim = ?, vector = ? WHERE id = ?",
                [
                    (emb_name, emb_dim, pack_vector(mat[i]), int(r["id"]))
                    for i, r in enumerate(stale)
                    if i < mat.shape[0]
                ],
            )
            self._conn.execute("DELETE FROM hg_phrase_edges WHERE edge_type = 'synonym'")
            self._add_incremental_synonymy_edges([int(r["id"]) for r in stale[: mat.shape[0]]], mat)
            self._conn.commit()
        return True

    def _filter_with_recognition_memory(
        self,
        *,
        query: str,
        candidates: list[tuple[list[int], str, float]],
    ) -> list[tuple[list[int], float]]:
        """HippoRAG 2 Section 3.3 Recognition Memory filter over candidate facts/phrases.

        Each candidate is ``(phrase_ids, fact_or_context_text, dense_sim)``.
        1. If an LLM provider is configured, runs exact HippoRAG 2 LLM fact selection.
        2. Otherwise runs the active neural cross-encoder (Voyage/Cohere/Jina/PyTorch MPS)
           to prune low-relevance false-positive seed hubs before PPR propagation.
        """
        if not candidates:
            return []

        # Path A: Faithful HippoRAG 2 LLM Recognition Memory (when an LLM API/CLI is configured)
        if active_llm_provider() and len(candidates) > 1:
            numbered = "\n".join(f"[{i}] {txt[:260]}" for i, (_, txt, _) in enumerate(candidates))
            prompt = (
                "Select ONLY the candidate facts/concepts below that are directly relevant to or "
                "help bridge the query. Return JSON: {\"selected\": [index, ...]}. "
                "Return {\"selected\": []} if none are relevant.\n\n"
                f"Query: {query}\n\nCandidates:\n{numbered}"
            )
            raw, err = call_llm(prompt, json_mode=True, timeout=20.0)
            if not err and raw:
                try:
                    cleaned = raw.strip()
                    if cleaned.startswith("```"):
                        lines = cleaned.splitlines()
                        cleaned = "\n".join(lines[1:-1]).strip() if len(lines) >= 2 else cleaned
                    sel = json.loads(cleaned).get("selected")
                    if isinstance(sel, list):
                        approved: list[tuple[list[int], float]] = []
                        for idx in sel:
                            if isinstance(idx, int) and 0 <= idx < len(candidates):
                                pids, _, sim = candidates[idx]
                                approved.append((pids, max(sim, 0.5)))
                        return approved
                except Exception:
                    pass

        # Path B: Neural Cross-Encoder Recognition Memory (zero-LLM SOTA filtering!)
        if not isinstance(self._reranker, LexicalProximityReranker) and len(candidates) > 1:
            try:
                docs = [txt[:400] for _, txt, _ in candidates]
                reranked = self._reranker.rerank(query, docs, top_k=len(candidates))
                if reranked:
                    ce_vals = [sc for _, sc in reranked]
                    ce_lo, ce_hi = min(ce_vals), max(ce_vals)
                    ce_span = (ce_hi - ce_lo) if (ce_hi - ce_lo) > 1e-9 else 1.0
                    approved = []
                    for idx, ce_score in reranked:
                        if 0 <= idx < len(candidates):
                            pids, _, dense_sim = candidates[idx]
                            ce_norm = (ce_score - ce_lo) / ce_span
                            if ce_norm >= 0.45 or dense_sim >= 0.90:
                                approved.append((pids, dense_sim * (0.4 + ce_norm)))
                    if approved:
                        return approved
            except Exception:
                pass

        return [(pids, sim) for pids, _, sim in candidates]

    def search_ppr_ranked(
        self,
        *,
        query: str,
        source: str = "",
        scope: Sequence[str] | None = None,
        limit: int = 10,
        link_top_k: int = 15,
        q_vec: np.ndarray | None = None,
    ) -> tuple[int, list[tuple[int, float, sqlite3.Row]]]:
        """Run HippoRAG 2 Recognition Memory + Dual-Node PPR returning ``(n_passages, [(cid, score, row), ...])``."""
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

        if q_vec is None:
            q_vec = self._embedder.embed_query(query)
        emb_name = self._embedder.name
        dim = self._embedder.dim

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
            ce_rows: list[sqlite3.Row] = []
            for start in range(0, len(chunk_ids), 400):
                batch = chunk_ids[start : start + 400]
                qm = ",".join("?" for _ in batch)
                pp_rows.extend(
                    self._conn.execute(
                        f"SELECT chunk_id, phrase_id FROM hg_passage_phrases WHERE chunk_id IN ({qm})",
                        batch,
                    ).fetchall()
                )
                ce_rows.extend(
                    self._conn.execute(
                        f"SELECT p1, p2, edge_type, MAX(predicate) AS predicate, SUM(weight) AS weight "
                        f"FROM hg_chunk_edges WHERE chunk_id IN ({qm}) GROUP BY p1, p2, edge_type",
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

        if phrase_rows and self._backfill_phrase_vectors(phrase_rows):
            with self._lock:
                phrase_rows = []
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

        syn_rows: list[sqlite3.Row] = []
        if phrase_ids_set:
            with self._lock:
                pids_list = sorted(phrase_ids_set)
                for start in range(0, len(pids_list), 400):
                    batch = pids_list[start : start + 400]
                    qm = ",".join("?" for _ in batch)
                    syn_rows.extend(
                        self._conn.execute(
                            f"SELECT p1, p2, edge_type, weight FROM hg_phrase_edges "
                            f"WHERE edge_type = 'synonym' AND p1 IN ({qm})",
                            batch,
                        ).fetchall()
                    )

        n_passages = len(chunk_ids)
        p_idx_map = {cid: i for i, cid in enumerate(chunk_ids)}
        active_phrases = list(phrase_rows)
        n_phrases = len(active_phrases)
        ph_idx_map = {int(r["id"]): n_passages + i for i, r in enumerate(active_phrases)}
        ph_display = {int(r["id"]): str(r["display"]) for r in active_phrases}
        n_total = n_passages + n_phrases

        edge_rows_idx: list[int] = []
        edge_cols_idx: list[int] = []
        edge_vals: list[float] = []
        phrase_doc_freq: dict[int, int] = defaultdict(int)
        phrase_sample_chunk: dict[int, int] = {}

        for r in pp_rows:
            cid = int(r["chunk_id"])
            pid = int(r["phrase_id"])
            if cid in p_idx_map and pid in ph_idx_map:
                u = p_idx_map[cid]
                v = ph_idx_map[pid]
                edge_rows_idx.extend((u, v))
                edge_cols_idx.extend((v, u))
                edge_vals.extend((1.0, 1.0))
                phrase_doc_freq[pid] += 1
                phrase_sample_chunk.setdefault(pid, cid)

        openie_facts: list[tuple[int, int, str]] = []
        for r in ce_rows:
            p1, p2 = int(r["p1"]), int(r["p2"])
            if p1 in ph_idx_map and p2 in ph_idx_map:
                u = ph_idx_map[p1]
                v = ph_idx_map[p2]
                et = str(r["edge_type"])
                mult = 1.4 if et == "openie" else 0.5
                w = float(r["weight"]) * mult
                edge_rows_idx.extend((u, v))
                edge_cols_idx.extend((v, u))
                edge_vals.extend((w, w))
                if et == "openie":
                    pred = str(r["predicate"] or "related_to")
                    openie_facts.append((p1, p2, f"{ph_display[p1]} {pred} {ph_display[p2]}"))

        for r in syn_rows:
            p1, p2 = int(r["p1"]), int(r["p2"])
            if p1 in ph_idx_map and p2 in ph_idx_map:
                u = ph_idx_map[p1]
                v = ph_idx_map[p2]
                w = float(r["weight"]) * 1.2
                edge_rows_idx.extend((u, v))
                edge_cols_idx.extend((v, u))
                edge_vals.extend((w, w))

        q_low = query.lower()
        q_tokens = {t.lower() for t in _tokenize_terms(query)}

        # 1. Candidate fact/phrase retrieval + Recognition Memory filtering
        phrase_weights = np.zeros(n_total, dtype=np.float64)
        if active_phrases:
            ph_sims = np.zeros(n_phrases, dtype=np.float64)
            ph_sim_by_id: dict[int, float] = {}
            for i, r in enumerate(active_phrases):
                blob = r["vector"]
                sim = 0.0
                if blob and r["embedder"] == emb_name and int(r["dim"]) == dim:
                    sim = max(0.0, float(np.dot(q_vec, unpack_vector(blob, dim))))
                nk = str(r["norm_key"])
                if nk in q_low or nk in q_tokens:
                    sim += 0.85
                ph_sims[i] = sim
                ph_sim_by_id[int(r["id"])] = sim

            recog_cands: list[tuple[list[int], str, float]] = []
            if openie_facts:
                scored_facts = [
                    ([p1, p2], ftxt, max(ph_sim_by_id.get(p1, 0.0), ph_sim_by_id.get(p2, 0.0)))
                    for p1, p2, ftxt in openie_facts
                ]
                scored_facts.sort(key=lambda x: -x[2])
                recog_cands = [item for item in scored_facts[:link_top_k] if item[2] > 0.12]
            else:
                top_k = min(link_top_k, n_phrases)
                top_ph_idx = np.argpartition(ph_sims, -top_k)[-top_k:]
                top_ph_idx = top_ph_idx[np.argsort(ph_sims[top_ph_idx])[::-1]]
                for idx in top_ph_idx:
                    s = float(ph_sims[int(idx)])
                    if s <= 0.12:
                        continue
                    r = active_phrases[int(idx)]
                    pid = int(r["id"])
                    df = max(1, phrase_doc_freq.get(pid, 1))
                    if n_passages >= 6 and (df / n_passages) > 0.5:
                        continue
                    sample_cid = phrase_sample_chunk.get(pid)
                    ctx = str(chunk_by_id[sample_cid]["text"])[:240] if sample_cid in chunk_by_id else ""
                    recog_cands.append(([pid], f"{r['display']} — {ctx}".strip(), s))

            approved = self._filter_with_recognition_memory(query=query, candidates=recog_cands)
            for pids, score in approved:
                for pid in pids:
                    if pid not in ph_idx_map:
                        continue
                    df = max(1, phrase_doc_freq.get(pid, 1))
                    if n_passages >= 6 and (df / n_passages) > 0.5:
                        continue
                    phrase_weights[ph_idx_map[pid]] = max(phrase_weights[ph_idx_map[pid]], score / float(df))

        # 2. Passage seed weights: min-max normalized dense score * passage_node_weight (0.05)
        passage_weights = np.zeros(n_total, dtype=np.float64)
        raw_p_sims = np.zeros(n_passages, dtype=np.float64)
        for i, cid in enumerate(chunk_ids):
            r = chunk_by_id[cid]
            blob = r["vector"]
            if blob and r["embedder"] == emb_name and int(r["dim"]) == dim:
                raw_p_sims[i] = max(0.0, float(np.dot(q_vec, unpack_vector(blob, dim))))
        norm_p_sims = _min_max_normalize(raw_p_sims)
        # HippoRAG 2 fallback: if Recognition Memory approved zero facts, rely cleanly on passage seeds
        p_weight = 1.0 if float(phrase_weights.sum()) <= 1e-12 else self._passage_node_weight
        passage_weights[:n_passages] = norm_p_sims * p_weight

        # 3. Combined reset distribution r + vectorized sparse PPR
        reset = phrase_weights + passage_weights
        r_sum = float(reset.sum())
        if r_sum <= 1e-12:
            return 0, []
        reset /= r_sum

        p = _solve_sparse_ppr(
            n_total,
            edge_rows_idx,
            edge_cols_idx,
            edge_vals,
            reset,
            damping=self._damping,
        )

        doc_scores = p[:n_passages]
        order = np.argsort(doc_scores)[::-1]
        ranked: list[tuple[int, float, sqlite3.Row]] = []
        for idx in order[:limit]:
            sc = float(doc_scores[int(idx)])
            if sc <= 1e-9:
                continue
            cid = chunk_ids[int(idx)]
            ranked.append((cid, round(sc * 100.0, 4), chunk_by_id[cid]))
        return n_passages, ranked

    def search_ppr(
        self,
        *,
        query: str,
        source: str = "",
        scope: Sequence[str] | None = None,
        limit: int = 10,
        link_top_k: int = 15,
    ) -> tuple[int, list[DocHit]]:
        """Run HippoRAG 2 Recognition Memory + Dual-Node Undirected Personalized PageRank."""
        n_passages, ranked = self.search_ppr_ranked(
            query=query,
            source=source,
            scope=scope,
            limit=limit,
            link_top_k=link_top_k,
        )
        hits = [
            DocHit(
                score=sc,
                source=r["source"],
                rel_path=r["rel_path"],
                abs_path=r["abs_path"],
                title=r["title"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                snippet=r["text"][:750],
            )
            for _, sc, r in ranked
        ]
        return n_passages, hits
