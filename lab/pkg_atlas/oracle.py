"""Multi-hop deep research (``Oracle``) over code, call-graph, hybrid docs, memory, and optional web.

Decomposes a complex engineering or research question into focused sub-queries,
retrieves evidence across all local indexes + code dependency graph + persistent
cross-agent memory + optional live web search (``EXA_API_KEY``, ``TAVILY_API_KEY``,
or built-in ``wesearch``), deduplicates, and returns an exact line-cited evidence
tree (with optional grounded synthesis via a local CLI LLM).
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import TYPE_CHECKING, Sequence

import httpx2

from lab.pkg_atlas.models import OracleCitation, OracleResult
from lab.pkg_atlas.vectors import split_code_tokens

if TYPE_CHECKING:
    from lab.pkg_atlas.indexer import PackageAtlas

_USER_AGENT = "pkg-atlas/0.2 (https://github.com/dhanyamd/Infera)"
_IDENT_RE = re.compile(r"`([a-zA-Z_][a-zA-Z0-9_.:/-]*)`|\b([a-zA-Z_][a-zA-Z0-9_]{2,}(?:_[a-zA-Z0-9]+)+|[A-Z][a-z]+[A-Z][a-zA-Z0-9]+)\b")
_STOP = frozenset({
    "how", "does", "what", "where", "when", "why", "which", "with", "from", "into",
    "this", "that", "these", "those", "have", "about", "between", "work", "works",
    "using", "used", "should", "could", "would", "there", "their", "then", "than",
})


def decompose_question(question: str) -> tuple[list[str], list[str]]:
    """Generate focused sub-queries and candidate code symbol names from ``question``."""
    clean = " ".join(question.strip().split())
    if not clean:
        return [], []
    sub_queries: list[str] = [clean]

    # Extract explicit backticked or CamelCase/snake_case code identifiers
    symbols: list[str] = []
    for m in _IDENT_RE.finditer(clean):
        cand = (m.group(1) or m.group(2) or "").strip()
        if cand and cand not in symbols:
            symbols.append(cand)

    # Split multi-clause questions on "and", "vs", "compared to", "?"
    clauses = [c.strip() for c in re.split(r"\b(?:vs\.?|versus|compared to)\b|\?|;", clean, flags=re.I) if len(c.strip()) >= 8]
    for cl in clauses:
        if cl != clean and cl not in sub_queries:
            sub_queries.append(cl)

    # Add a distilled keyword-only sub-query for high-recall retrieval
    kws = [t for t in split_code_tokens(clean) if len(t) >= 3 and t not in _STOP]
    if len(kws) >= 2:
        distilled = " ".join(dict.fromkeys(kws[:8]))
        if distilled.lower() != clean.lower():
            sub_queries.append(distilled)

    return sub_queries[:4], symbols[:6]


def _web_search_fallback(query: str, *, limit: int = 5) -> tuple[str, list[OracleCitation], str]:
    """Run optional live web search via Exa, Tavily, or built-in ``wesearch``."""
    # 1. Exa API (EXA_API_KEY)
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
        except BaseException as exc:
            return "exa", [], f"Exa error: {type(exc).__name__}: {exc}"

    # 2. Tavily API (TAVILY_API_KEY)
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
        except BaseException as exc:
            return "tavily", [], f"Tavily error: {type(exc).__name__}: {exc}"

    # 3. Built-in wesearch web search (zero API key!)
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
    except BaseException as exc:
        return "none", [], f"Web fallback unavailable: {type(exc).__name__}: {exc}"


def _synthesize_with_cli(question: str, citations: Sequence[OracleCitation]) -> tuple[str, str]:
    """Optional grounded synthesis via local ``claude`` CLI (only when ``synthesize=True``)."""
    evidence = "\n\n".join(
        f"[{c.cite_id}] ({c.origin} | {c.source} | {c.location})\n{c.snippet[:600]}"
        for c in citations[:12]
    )
    prompt = (
        "Answer the engineering question below strictly using the cited evidence. "
        "Cite sources inline as [C1], [G1], [M1], [W1]. State clearly if evidence is incomplete.\n\n"
        f"Question: {question}\n\nEvidence:\n{evidence}"
    )
    try:
        proc = subprocess.run(
            ["claude", "-p", "--model", "haiku", "--tools", ""],
            input=prompt,
            text=True,
            capture_output=True,
            timeout=45.0,
            check=True,
        )
        return proc.stdout.strip(), ""
    except BaseException as exc:
        return "", f"Synthesis skipped: {type(exc).__name__}: {exc}"


def run_oracle(
    atlas: PackageAtlas,
    *,
    question: str,
    sources: Sequence[str] = (),
    project: str = "",
    scope: Sequence[str] | None = None,
    include_web: bool = False,
    synthesize: bool = False,
    limit: int = 12,
) -> OracleResult:
    """Execute multi-hop grounded retrieval across AST, Hybrid Docs, CodeGraph, Memory, and Web."""
    errors: dict[str, str] = {}
    if sources:
        ing = atlas.index_sources(sources)
        errors.update(ing.errors)

    sub_queries, seed_symbols = decompose_question(question)
    citations: list[OracleCitation] = []
    seen_loc: set[str] = set()
    related_symbols: list[str] = list(seed_symbols)

    # Hop 1: Live Python AST symbol hits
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

    # Hop 2: Hybrid (BM25 + Dense Vector + RRF + Rerank) across all indexed repos/packages/papers/OpenAPI/HF/vaults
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
            # Extract symbol hints from AST titles (e.g. "function foo")
            if " " in h.title:
                tail = h.title.split()[-1]
                if tail and tail not in related_symbols and len(related_symbols) < 10:
                    related_symbols.append(tail)

    # Hop 2b: HippoRAG 2 Dual-Node Associative PPR (surfaces multi-hop bridge passages with zero lexical overlap!)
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

    # Hop 3: Code Dependency Graph expansion (callers & ripple-effect neighbors)
    graph_idx = 0
    for sym in related_symbols[:4]:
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
                score=1.0,
                snippet=f"callers=[{caller_preview or 'none'}] | callees=[{callee_preview or 'none'}]",
            ))

    # Hop 4: Persistent Cross-Agent Memory hits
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

    # Hop 5: Optional Live Web Fallback
    web_provider = ""
    if include_web:
        web_provider, web_cites, web_err = _web_search_fallback(question, limit=4)
        if web_err:
            errors["web"] = web_err
        citations.extend(web_cites)

    # Keep balanced top citations
    citations.sort(key=lambda c: -c.score)
    top_cites = citations[: max(limit, 8)]

    synthesis = ""
    if synthesize and top_cites:
        synthesis, syn_err = _synthesize_with_cli(question, top_cites)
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
