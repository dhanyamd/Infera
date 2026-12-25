"""Iterative Multi-Hop Agentic Research (``Oracle``) over code, call-graph, hybrid docs, HippoRAG-2, memory, and web.

Combines:
1. **LLM-backed query decomposition** (when any LLM provider is configured via ``lab.pkg_atlas.llm``,
   with zero-hardcoding structural fallback offline).
2. **Round 1 multi-channel fan-out**: Python AST symbols + Hybrid Neural/BM25/Cross-Encoder Docs +
   HippoRAG-2 Recognition Memory Dual-Node PPR + Tree-Sitter CodeGraph + Cross-Agent Memory + Web.
3. **Round 2 iterative evidence-chained hop (IRCoT style)**: extracts newly discovered bridge
   concepts and downstream callees from Round 1's top evidence (via LLM follow-up planning when
   configured, or corpus-statistical bridge extraction + graph expansion offline) and executes a
   targeted second retrieval hop to close multi-hop gaps.
4. **Neural cross-encoder verification + balanced per-origin citation selection** so every evidence
   channel stays represented and grounded synthesis cites exact line-level provenance.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from typing import TYPE_CHECKING, Sequence

import httpx2

from lab.pkg_atlas.hippograph import StatisticalPhraseExtractor
from lab.pkg_atlas.llm import active_llm_provider, call_llm
from lab.pkg_atlas.models import OracleCitation, OracleResult
from lab.pkg_atlas.vectors import LexicalProximityReranker, split_code_tokens

if TYPE_CHECKING:
    from lab.pkg_atlas.indexer import PackageAtlas

_USER_AGENT = "pkg-atlas/0.2 (https://github.com/dhanyamd/Infera)"
_IDENT_RE = re.compile(r"`([a-zA-Z_][a-zA-Z0-9_.:/-]*)`|\b([a-zA-Z_][a-zA-Z0-9_]{2,}(?:_[a-zA-Z0-9]+)+|[A-Z][a-z]+[A-Z][a-zA-Z0-9]+)\b")


def decompose_question(question: str) -> tuple[list[str], list[str]]:
    """Generate focused sub-queries and candidate code symbol names from ``question``."""
    clean = " ".join(question.strip().split())
    if not clean:
        return [], []
    sub_queries: list[str] = [clean]

    symbols: list[str] = []
    for m in _IDENT_RE.finditer(clean):
        cand = (m.group(1) or m.group(2) or "").strip()
        if cand and cand not in symbols:
            symbols.append(cand)

    clauses = [c.strip() for c in re.split(r"\b(?:vs\.?|versus|compared to)\b|\?|;", clean, flags=re.I) if len(c.strip()) >= 8]
    for cl in clauses:
        if cl != clean and cl not in sub_queries:
            sub_queries.append(cl)

    uniq_toks = list(dict.fromkeys(t for t in split_code_tokens(clean) if len(t) >= 4))
    if len(uniq_toks) >= 2:
        ranked = sorted(uniq_toks, key=lambda t: (-len(t), uniq_toks.index(t)))[:8]
        distilled = " ".join(ranked)
        if distilled.lower() != clean.lower():
            sub_queries.append(distilled)

    return sub_queries[:4], symbols[:6]


def _plan_sub_queries(question: str) -> tuple[list[str], list[str]]:
    """Use configured LLM for multi-hop decomposition when available, else structural fallback."""
    base_sq, base_syms = decompose_question(question)
    if not active_llm_provider() or len(question.strip()) < 16:
        return base_sq, base_syms
    prompt = (
        "Decompose this technical/research question into 2 to 4 focused search sub-queries "
        "and up to 6 key code/domain symbol names. Return ONLY JSON: "
        '{"sub_queries": ["..."], "symbols": ["..."]}.\n\n'
        f"Question: {question}"
    )
    raw, err = call_llm(prompt, json_mode=True, timeout=15.0)
    if err or not raw:
        return base_sq, base_syms
    try:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(lines[1:-1]).strip() if len(lines) >= 2 else cleaned
        parsed = json.loads(cleaned)
        sqs = [question.strip()]
        for q in parsed.get("sub_queries") or []:
            qs = str(q).strip()
            if qs and qs not in sqs:
                sqs.append(qs)
        syms = list(base_syms)
        for s in parsed.get("symbols") or []:
            ss = str(s).strip()
            if ss and ss not in syms:
                syms.append(ss)
        return sqs[:4], syms[:6]
    except Exception:
        return base_sq, base_syms


def _derive_next_hop_followup(
    question: str,
    recent_citations: Sequence[OracleCitation],
    already_queried: set[str],
    seen_terms: set[str],
) -> tuple[str, list[str]]:
    """Derive the next iterative multi-hop follow-up query and newly discovered bridge symbols."""
    doc_snippets = [
        (c.location, c.snippet)
        for c in recent_citations
        if c.origin in ("hybrid_doc", "hippo_ppr")
    ][:4]
    if not doc_snippets:
        return "", []

    # Path A: LLM-guided iterative follow-up query (IRCoT style) when an LLM provider is configured
    if active_llm_provider():
        ev_block = "\n---\n".join(f"{loc}:\n{snip[:400]}" for loc, snip in doc_snippets)
        prompt = (
            "Given the original question and the latest retrieved snippets, identify any missing "
            "next-hop bridge entity/mechanism/symbol needed to answer the question and emit "
            'ONE concise follow-up search query as JSON: {"followup_query": "...", "bridge_symbols": ["..."]}. '
            'Return {"followup_query": "", "bridge_symbols": []} if evidence already covers the full chain.\n\n'
            f"Question: {question}\nAlready queried: {sorted(already_queried)}\n\nLatest Evidence:\n{ev_block}"
        )
        raw, err = call_llm(prompt, json_mode=True, timeout=15.0)
        if not err and raw:
            try:
                cleaned = raw.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    cleaned = "\n".join(lines[1:-1]).strip() if len(lines) >= 2 else cleaned
                parsed = json.loads(cleaned)
                fq = str(parsed.get("followup_query") or "").strip()
                bsyms = [str(s).strip() for s in (parsed.get("bridge_symbols") or []) if str(s).strip()]
                if fq and fq.lower() not in already_queried:
                    return fq, bsyms[:4]
            except Exception:
                pass

    # Path B: Zero-LLM statistical bridge extraction from the latest frontier passages
    q_low = question.lower()
    extracted = StatisticalPhraseExtractor().extract_batch(doc_snippets, max_phrases=8)
    bridges: list[str] = []
    for phrases, _ in extracted:
        for ph in phrases:
            low = ph.lower()
            if low in q_low or low in seen_terms:
                continue
            ph_toks = split_code_tokens(ph)
            if not ph_toks or all(t in seen_terms for t in ph_toks):
                continue
            if ph not in bridges:
                bridges.append(ph)
            if len(bridges) >= 4:
                break
        if len(bridges) >= 4:
            break

    if not bridges:
        return "", []
    followup = " ".join(bridges[:3])
    if followup.lower() in already_queried:
        return "", []
    return followup, [b for b in bridges if " " not in b][:3]


def _web_search_fallback(query: str, *, limit: int = 5) -> tuple[str, list[OracleCitation], str]:
    """Run optional live web search via Exa, Tavily, or built-in ``wesearch``."""
    if exa_key := os.environ.get("EXA_API_KEY", "").strip():
        try:
            with httpx2.Client(timeout=20.0) as client:
                r = client.post(
                    "https://api.exa.ai/search",
                    headers={"x-api-key": exa_key, "Content-Type": "application/json", "User-Agent": _USER_AGENT},
                    json={"query": query, "numResults": limit, "contents": {"text": {"maxCharacters": 800}}},
                )
                r.raise_for_status()
                cites = []
                for idx, item in enumerate(r.json().get("results") or [], start=1):
                    url = str(item.get("url") or "")
                    title = str(item.get("title") or url)
                    text = str(item.get("text") or "")[:600]
                    cites.append(OracleCitation(
                        cite_id=f"W{idx}",
                        origin="web",
                        source="exa",
                        location=url,
                        score=round(float(item.get("score") or 0.8), 3),
                        snippet=f"{title}\n{text}".strip(),
                    ))
                return "exa", cites, ""
        except Exception as exc:
            return "exa", [], f"Exa error: {type(exc).__name__}: {exc}"

    if tav_key := os.environ.get("TAVILY_API_KEY", "").strip():
        try:
            with httpx2.Client(timeout=20.0) as client:
                r = client.post(
                    "https://api.tavily.com/search",
                    headers={"Content-Type": "application/json", "User-Agent": _USER_AGENT},
                    json={"api_key": tav_key, "query": query, "max_results": limit, "search_depth": "basic"},
                )
                r.raise_for_status()
                cites = []
                for idx, item in enumerate(r.json().get("results") or [], start=1):
                    url = str(item.get("url") or "")
                    title = str(item.get("title") or url)
                    text = str(item.get("content") or "")[:600]
                    cites.append(OracleCitation(
                        cite_id=f"W{idx}",
                        origin="web",
                        source="tavily",
                        location=url,
                        score=round(float(item.get("score") or 0.8), 3),
                        snippet=f"{title}\n{text}".strip(),
                    ))
                return "tavily", cites, ""
        except Exception as exc:
            return "tavily", [], f"Tavily error: {type(exc).__name__}: {exc}"

    try:
        from wesearch.web import search_web
        res = search_web(query, max_results=limit)
        items = getattr(res, "results", res) if res is not None else []
        cites = []
        for idx, item in enumerate(list(items)[:limit], start=1):
            url = str(getattr(item, "url", "") or (item.get("url", "") if isinstance(item, dict) else ""))
            title = str(getattr(item, "title", "") or (item.get("title", "") if isinstance(item, dict) else url))
            snip = str(getattr(item, "snippet", "") or (item.get("snippet", "") if isinstance(item, dict) else ""))[:600]
            if url or snip:
                cites.append(OracleCitation(
                    cite_id=f"W{idx}",
                    origin="web",
                    source="wesearch",
                    location=url or title,
                    score=0.75,
                    snippet=f"{title}\n{snip}".strip(),
                ))
        return "wesearch", cites, ""
    except Exception as exc:
        return "none", [], f"Web fallback unavailable: {type(exc).__name__}: {exc}"


def _balance_citations_by_origin(citations: Sequence[OracleCitation], limit: int) -> list[OracleCitation]:
    """Select up to ``limit`` citations via round-robin across evidence origins."""
    if not citations:
        return []
    buckets: dict[str, list[OracleCitation]] = defaultdict(list)
    for c in citations:
        buckets[c.origin].append(c)
    for items in buckets.values():
        items.sort(key=lambda c: -c.score)

    origin_order = ("hybrid_doc", "hippo_ppr", "code_graph", "code_symbol", "memory", "web")
    active_keys = [k for k in origin_order if k in buckets] + [k for k in buckets if k not in origin_order]

    selected: list[OracleCitation] = []
    idx = 0
    while len(selected) < limit:
        added_any = False
        for key in active_keys:
            items = buckets[key]
            if idx < len(items):
                selected.append(items[idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def _verify_text_citations_with_reranker(
    atlas: PackageAtlas,
    question: str,
    citations: list[OracleCitation],
) -> None:
    """Re-score doc/web citations in-place using the active neural cross-encoder."""
    reranker = atlas.sources._store._reranker
    if isinstance(reranker, LexicalProximityReranker):
        return
    text_indices = [i for i, c in enumerate(citations) if c.origin in ("hybrid_doc", "web")]
    if len(text_indices) < 2:
        return
    try:
        docs = [f"{citations[i].location}\n{citations[i].snippet[:800]}" for i in text_indices]
        scored = reranker.rerank(question, docs, top_k=len(docs))
        for local_i, ce_score in scored:
            if 0 <= local_i < len(text_indices):
                c = citations[text_indices[local_i]]
                c.score = round(ce_score * 10.0 + c.score * 0.15, 4)
    except Exception:
        pass


def _synthesize_grounded(question: str, citations: Sequence[OracleCitation]) -> tuple[str, str]:
    """Optional grounded synthesis via any configured LLM provider (``lab.pkg_atlas.llm``)."""
    evidence = "\n\n".join(
        f"[{c.cite_id}] ({c.origin} | {c.source} | {c.location})\n{c.snippet[:600]}"
        for c in citations[:12]
    )
    prompt = (
        "Answer the question below strictly using the cited evidence. "
        "Cite sources inline as [C1], [H1], [G1], [M1], [W1]. State clearly if evidence is incomplete.\n\n"
        f"Question: {question}\n\nEvidence:\n{evidence}"
    )
    return call_llm(prompt, cmd_env="PKG_ATLAS_SYNTH_CMD", timeout=45.0)


def run_oracle(
    atlas: PackageAtlas,
    *,
    question: str,
    sources: Sequence[str] = (),
    project: str = "",
    scope: Sequence[str] | None = None,
    include_web: bool = False,
    synthesize: bool = False,
    max_hops: int = 3,
    limit: int = 12,
) -> OracleResult:
    """Execute adaptive N-hop grounded retrieval across AST, Triple-Fusion Docs, HippoRAG-2, CodeGraph, Memory, and Web."""
    errors: dict[str, str] = {}
    if sources:
        ing = atlas.index_sources(sources)
        errors.update(ing.errors)

    sub_queries, seed_symbols = _plan_sub_queries(question)
    citations: list[OracleCitation] = []
    seen_loc: set[str] = set()
    related_symbols: list[str] = list(seed_symbols)

    # Round 1A: Live Python AST symbol hits
    sym_idx = 0
    for sq in sub_queries[:2]:
        sres = atlas.search(query=sq, include_baselines=True, limit=5)
        for h in sres.hits:
            loc = f"{h.module}.{h.qualname}"
            if loc in seen_loc:
                continue
            seen_loc.add(loc)
            sym_idx += 1
            if h.qualname not in related_symbols:
                related_symbols.append(h.qualname)
            citations.append(OracleCitation(
                cite_id=f"S{sym_idx}",
                origin="code_symbol",
                source=h.package,
                location=loc,
                score=h.score,
                snippet=f"{h.kind} {h.qualname}{h.signature} — {h.summary}".strip(),
            ))

    # Round 1B: Hybrid (BM25 + Dense Neural Vector + RRF + Cross-Encoder Rerank)
    doc_idx = 0
    for sq in sub_queries:
        dres = atlas.search_docs(query=sq, mode="hybrid", limit=max(5, limit // 2), scope=scope)
        for h in dres.hits:
            loc = f"{h.source}:{h.rel_path}:L{h.start_line}-L{h.end_line}"
            if loc in seen_loc:
                continue
            seen_loc.add(loc)
            doc_idx += 1
            citations.append(OracleCitation(
                cite_id=f"C{doc_idx}",
                origin="hybrid_doc",
                source=h.source,
                location=f"{h.rel_path}:L{h.start_line}-L{h.end_line}",
                score=h.score,
                snippet=f"{h.title}\n{h.snippet}".strip(),
            ))
            if " " in h.title:
                tail = h.title.split()[-1]
                if tail and tail not in related_symbols and len(related_symbols) < 10:
                    related_symbols.append(tail)

    # Round 1C: HippoRAG 2 Recognition Memory + Dual-Node Associative PPR
    hippo_res = atlas.search_docs(query=question, mode="hippo", limit=max(4, limit // 2), scope=scope)
    hippo_idx = 0
    for h in hippo_res.hits:
        loc = f"{h.source}:{h.rel_path}:L{h.start_line}-L{h.end_line}"
        if loc in seen_loc:
            continue
        seen_loc.add(loc)
        hippo_idx += 1
        citations.append(OracleCitation(
            cite_id=f"H{hippo_idx}",
            origin="hippo_ppr",
            source=h.source,
            location=f"{h.rel_path}:L{h.start_line}-L{h.end_line}",
            score=h.score,
            snippet=f"{h.title}\n{h.snippet}".strip(),
        ))

    # Adaptive Iterative Multi-Hop Expansion (hops 2..max_hops; stops automatically on convergence)
    already_q = {sq.lower() for sq in sub_queries}
    seen_terms = set(split_code_tokens(question))
    frontier: list[OracleCitation] = list(citations)
    clamped_hops = max(1, min(int(max_hops), 5))
    for _hop in range(2, clamped_hops + 1):
        followup_q, bridge_syms = _derive_next_hop_followup(question, frontier, already_q, seen_terms)
        if not followup_q:
            break
        already_q.add(followup_q.lower())
        seen_terms.update(split_code_tokens(followup_q))
        sub_queries.append(followup_q)
        for bs in bridge_syms:
            if bs not in related_symbols and len(related_symbols) < 12:
                related_symbols.append(bs)
        hop_docs = atlas.search_docs(query=followup_q, mode="hybrid", limit=4, scope=scope)
        newly_added: list[OracleCitation] = []
        for h in hop_docs.hits:
            loc = f"{h.source}:{h.rel_path}:L{h.start_line}-L{h.end_line}"
            if loc in seen_loc:
                continue
            seen_loc.add(loc)
            doc_idx += 1
            cite = OracleCitation(
                cite_id=f"C{doc_idx}",
                origin="hybrid_doc",
                source=h.source,
                location=f"{h.rel_path}:L{h.start_line}-L{h.end_line}",
                score=h.score,
                snippet=f"{h.title}\n{h.snippet}".strip(),
            )
            citations.append(cite)
            newly_added.append(cite)
        if not newly_added:
            break
        frontier = newly_added

    # Round 3: Code Dependency Graph expansion (including bridge symbols discovered in Rounds 1-2)
    graph_idx = 0
    for sym in related_symbols[:5]:
        cres = atlas.find_callers(sym, scope=scope, limit=6)
        if cres.callers or cres.callees:
            loc = f"graph:{sym}"
            if loc in seen_loc:
                continue
            seen_loc.add(loc)
            graph_idx += 1
            caller_preview = ", ".join(f"{e.src_symbol}({e.rel_path}:L{e.lineno})" for e in cres.callers[:4])
            callee_preview = ", ".join(f"{e.dst_name}" for e in cres.callees[:6])
            citations.append(OracleCitation(
                cite_id=f"G{graph_idx}",
                origin="code_graph",
                source="codegraph",
                location=sym,
                score=float(len(cres.callers) + len(cres.callees)),
                snippet=f"callers=[{caller_preview or 'none'}] | callees=[{callee_preview or 'none'}]",
            ))

    # Round 4: Persistent Cross-Agent Memory hits
    mres = atlas.memory.search_memories(query=question, project=project, limit=5)
    for idx, entry in enumerate(mres.entries, start=1):
        citations.append(OracleCitation(
            cite_id=f"M{idx}",
            origin="memory",
            source=f"{entry.project}/{entry.tier}",
            location=entry.title or f"memory#{entry.id}",
            score=entry.score,
            snippet=entry.content[:500],
        ))

    # Round 5: Optional Live Web Fallback
    web_provider = ""
    if include_web:
        web_provider, web_cites, web_err = _web_search_fallback(question, limit=4)
        if web_err:
            errors["web"] = web_err
        citations.extend(web_cites)

    # Final neural cross-encoder verification + balanced per-origin selection
    _verify_text_citations_with_reranker(atlas, question, citations)
    top_cites = _balance_citations_by_origin(citations, max(limit, 8))

    synthesis = ""
    if synthesize and top_cites:
        synthesis, syn_err = _synthesize_grounded(question, top_cites)
        if syn_err:
            errors["synthesis"] = syn_err

    return OracleResult(
        question=question,
        sub_queries=sub_queries,
        scope=list(scope or ()),
        embedding_provider=atlas.sources._store.embedder.name,
        web_provider=web_provider,
        citations=top_cites,
        related_symbols=related_symbols[:10],
        memory_hits=mres.entries,
        synthesis=synthesis,
        errors=errors,
    )
