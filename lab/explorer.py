"""Parallel cluster-by-cluster DFS comprehension before Scientist synthesis.

Partitions the supplied graph purely from its own structure (visual islands
when the schema exposes them, otherwise connected components), feeds every
single node and every single internal and cross-cluster edge in DFS order to
parallel open-ended readers using the same configured model, and hands the
stitched multi-cluster knowledge map plus exact cross-cluster topology to the
Scientist so it can reason over 100% of the graph without cherry-picking.
"""

from __future__ import annotations

import collections
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from lab import corpus
from lab.tools import Bench, Session


class ClusterReading(BaseModel):
    cluster: str = Field(description="Cluster selector as given.")
    comprehension: str = Field(
        description="Your open-ended scientific comprehension of this cluster's "
                    "complete DFS knowledge flow (including unlinked internal "
                    "tensions between sub-lineages inside the same cluster), its "
                    "key claims and external-frontier gaps, and every consequential "
                    "cross-cluster connection, grounded in concrete handles (Kind#number).")


class BatchDigest(BaseModel):
    clusters: List[ClusterReading] = Field(default_factory=list)
    shared_threads: List[str] = Field(
        default_factory=list,
        description="Unlinked knowledge flows — both internally across separate "
                    "sub-lineages/branches within a cluster and across multiple "
                    "clusters — capturing shared bottlenecks, recurring failure "
                    "laws, hidden assumptions, or external-frontier gaps where no "
                    "explicit edge connects them yet, citing exact handles (Kind#number).")


CHARTER = """\
You are reading one or more clusters of a knowledge graph in full DFS order so a Research Scientist can reason over the entire graph without missing anything.

Read every node's content and every directed edge — both inside each cluster and crossing into outside clusters. Treat smaller, sparse, or unmeasured domain clusters with equal rigor to large, experiment-heavy hubs; whenever a cluster lacks prior experiments, measurements, or diagnostic verification yet carries real scientific or technical claims, flag its missing verification bridges (diagnostic, analytical, empirical, or experimental) explicitly rather than leaving it hanging. When a cluster or chunk spans multiple distinct sub-families or nested lines of inquiry, preserve each distinct lineage and specialized thread explicitly rather than collapsing the entire chunk into its highest-degree hub. Surface non-obvious anomalies, under-explored lineages across every record kind present, concrete cross-cluster bridges, external-literature open questions directly implied by the claims, AND in `shared_threads` explicitly surface unlinked structural parallels (both internally between separate branches inside one cluster and across distinct clusters where NO explicit edge connects them yet). Ground everything in concrete handles (`Kind#number` and `family:Kind#number` where shown). Do not audit database formatting or invent anything absent from the graph. Return ONLY JSON matching the requested schema.
"""


def _reader_model(bench: Bench, override: str = "") -> Optional[str]:
    if override and override.strip():
        return override.strip()
    return bench.model or None


def _partition_groups(data: dict[str, Any]) -> Tuple[str, List[dict[str, Any]], Dict[str, str]]:
    clusters, kind, islands = corpus._partitions(data)
    if islands["groups"]:
        return "island", list(islands["groups"]), dict(islands["home"])
    return kind, list(clusters["groups"]), dict(clusters["home"])


def _dfs_member_order(data: dict[str, Any], members: Sequence[str],
                      root: Optional[str]) -> List[str]:
    member_set = set(members)
    if not member_set:
        return []
    seeds: List[str] = []
    if root and root in member_set:
        seeds.append(root)
    for h in members:
        if h not in seeds:
            seeds.append(h)

    seen: set[str] = set()
    ordered: List[str] = []
    for seed in seeds:
        if seed in seen:
            continue
        stack = [seed]
        while stack:
            node = stack.pop()
            if node in seen or node not in member_set:
                continue
            seen.add(node)
            ordered.append(node)
            nxt_nodes = []
            for edge in data["incoming"].get(node, ()):
                src = str(edge["from_id"])
                if src in member_set and src not in seen:
                    nxt_nodes.append(src)
            for edge in data["outgoing"].get(node, ()):
                dst = str(edge["to_id"])
                if dst in member_set and dst not in seen:
                    nxt_nodes.append(dst)
            for nxt in reversed(nxt_nodes):
                stack.append(nxt)
    return ordered


def _projection_keys(data: dict[str, Any]) -> frozenset[str]:
    """Derive relation projection keys from the snapshot manifest/legend when present."""
    keys: set[str] = set()
    for rel in (data.get("manifest") or {}).get("relations", {}).values():
        if isinstance(rel, list):
            keys.update(str(x) for x in rel)
    return frozenset(keys)


def _format_chunk(data: dict[str, Any], partition: str, key: str, title: str,
                  chunk_handles: Sequence[str], full_member_set: set[str],
                  home: Dict[str, str], part_idx: int, part_total: int,
                  proj_keys: frozenset[str],
                  family_home: Optional[Dict[str, str]] = None,
                  family_titles: Optional[Dict[str, str]] = None) -> str:
    chunk_set = set(chunk_handles)
    seen_e: set[Tuple[str, str, str]] = set()
    internal_edges: List[dict[str, Any]] = []
    for e in data["edges"]:
        src, dst = str(e["from_id"]), str(e["to_id"])
        if ((src in chunk_set and dst in full_member_set)
                or (dst in chunk_set and src in full_member_set)):
            ek = (src, str(e["edge_kind"]), dst)
            if ek not in seen_e:
                seen_e.add(ek)
                internal_edges.append(e)

    boundary_edges = [
        e for e in data["edges"]
        if (str(e["from_id"]) in chunk_set and str(e["to_id"]) not in full_member_set)
        or (str(e["to_id"]) in chunk_set and str(e["from_id"]) not in full_member_set)
    ]

    part_tag = f" [part {part_idx}/{part_total}]" if part_total > 1 else ""
    lines = [
        f"=== CLUSTER {partition}:{key}{part_tag} "
        f"(chunk_records={len(chunk_handles)}, cluster_total={len(full_member_set)}, "
        f"internal_edges={len(internal_edges)}, cross_cluster_edges={len(boundary_edges)}) "
        f":: {title} ===",
    ]
    if family_home and partition != "family":
        fam_counts: Dict[str, int] = collections.Counter()
        for h in chunk_handles:
            fk = family_home.get(h)
            if fk:
                fam_counts[fk] += 1
        if len(fam_counts) > 1:
            lines.append(f"DISTINCT TOPIC SUB-FAMILIES IN THIS CHUNK ({len(fam_counts)}):")
            for fk, cnt in sorted(fam_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                ftitle = (family_titles or {}).get(fk, "")
                label = f" :: {ftitle}" if ftitle else ""
                lines.append(f"  family:{fk} (records_in_chunk={cnt}){label}")
    lines.append("RECORDS (DFS order):")
    for h in chunk_handles:
        row = data["by_id"].get(h)
        if row:
            lines.extend(corpus._brief_record_lines(row, proj_keys))

    if internal_edges:
        lines.append(f"INTERNAL EDGES ({len(internal_edges)}):")
        for e in internal_edges:
            lines.append(corpus._brief_edge_line(e, data["by_id"]))

    if boundary_edges:
        lines.append(f"CROSS-CLUSTER BOUNDARY EDGES ({len(boundary_edges)}):")
        for e in boundary_edges:
            src, dst = str(e["from_id"]), str(e["to_id"])
            ext = dst if src in full_member_set else src
            ext_cluster = home.get(ext, "external")
            base = corpus._brief_edge_line(e, data["by_id"],
                                           show_peer_title=True,
                                           inside=full_member_set)
            lines.append(f"{base}  (target_cluster={partition}:{ext_cluster})")
    return "\n".join(lines)


def plan_batches(data: dict[str, Any],
                 budget_chars: int = 120_000
                 ) -> Tuple[str, List[Dict[str, Any]]]:
    """Partition 100% of records and edges into lossless DFS cluster batches."""
    limit = max(1, int(budget_chars))
    clusters_meta, sub_kind, _ = corpus._partitions(data)
    partition, groups, home = _partition_groups(data)
    family_home: Optional[Dict[str, str]] = None
    family_titles: Optional[Dict[str, str]] = None
    if sub_kind == "family" and partition != "family":
        rooted_keys = {
            str(g["key"]) for g in clusters_meta.get("groups", ())
            if isinstance(g.get("root"), dict)
        }
        family_home = {
            h: fk for h, fk in (clusters_meta.get("home") or {}).items()
            if fk in rooted_keys
        }
        family_titles = {
            str(g["key"]): " ".join(
                str((g.get("root") or g.get("head") or data["by_id"].get(str(g["key"])) or {}).get("title") or "").split()
            )
            for g in clusters_meta.get("groups", ())
            if str(g["key"]) in rooted_keys
        }
    proj_keys = _projection_keys(data)
    units: List[Dict[str, Any]] = []

    for group in groups:
        key = str(group["key"])
        head = group.get("head") or data["by_id"].get(key) or {}
        title = " ".join(str(head.get("title") or group.get("title") or "").split())
        members = list(group["members"])
        member_set = set(members)
        ordered = _dfs_member_order(data, members, key if key in member_set else None)

        full_text = _format_chunk(data, partition, key, title, ordered,
                                  member_set, home, 1, 1, proj_keys,
                                  family_home=family_home, family_titles=family_titles)
        if len(full_text) <= limit or len(ordered) <= 1:
            units.append({
                "clusters": [f"{partition}:{key}"],
                "record_count": len(ordered),
                "text": full_text,
            })
        else:
            n_parts = max(2, (len(full_text) + limit - 1) // limit)
            step = (len(ordered) + n_parts - 1) // n_parts
            parts = [ordered[i:i + step] for i in range(0, len(ordered), step)]
            for idx, chunk in enumerate(parts, start=1):
                chunk_text = _format_chunk(data, partition, key, title, chunk,
                                           member_set, home, idx, len(parts), proj_keys,
                                           family_home=family_home, family_titles=family_titles)
                units.append({
                    "clusters": [f"{partition}:{key} (part {idx}/{len(parts)})"],
                    "record_count": len(chunk),
                    "text": chunk_text,
                })

    batches: List[Dict[str, Any]] = []
    cur_clusters: List[str] = []
    cur_texts: List[str] = []
    cur_records = 0
    cur_chars = 0

    for u in units:
        ulen = len(u["text"])
        if cur_texts and cur_chars + ulen + 2 > limit:
            batches.append({
                "index": len(batches) + 1,
                "clusters": cur_clusters,
                "record_count": cur_records,
                "text": "\n\n".join(cur_texts),
            })
            cur_clusters, cur_texts, cur_records, cur_chars = [], [], 0, 0
        cur_clusters.extend(u["clusters"])
        cur_texts.append(u["text"])
        cur_records += u["record_count"]
        cur_chars += ulen + 2

    if cur_texts:
        batches.append({
            "index": len(batches) + 1,
            "clusters": cur_clusters,
            "record_count": cur_records,
            "text": "\n\n".join(cur_texts),
        })

    return partition, batches


def cross_cluster_topology(data: dict[str, Any]) -> str:
    """Exact cluster-to-cluster connectivity table with zero cherry-picking."""
    partition, groups, home = _partition_groups(data)
    titles = {
        str(g["key"]): " ".join(str((g.get("head") or {}).get("title") or g.get("title") or "").split())[:64]
        for g in groups
    }
    pair_edges: Dict[Tuple[str, str], List[dict[str, Any]]] = collections.defaultdict(list)
    for edge in data["edges"]:
        src, dst = str(edge["from_id"]), str(edge["to_id"])
        cs, cd = home.get(src), home.get(dst)
        if not cs or not cd or cs == cd:
            continue
        pair = (cs, cd) if cs < cd else (cd, cs)
        pair_edges[pair].append(edge)

    total_cross = sum(len(v) for v in pair_edges.values())
    lines = [
        f"GLOBAL CROSS-{partition.upper()} CONNECTIVITY "
        f"({len(groups)} {partition}s, {total_cross} cross-{partition} edge(s) across {len(pair_edges)} pair(s)):"
    ]
    if not pair_edges:
        lines.append("  (no direct cross-cluster edges)")
        return "\n".join(lines)

    for (a, b), edges in sorted(pair_edges.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        kind_counts = collections.Counter(str(e.get("edge_kind")) for e in edges)
        kstr = ", ".join(f"{k}x{n}" for k, n in kind_counts.most_common())
        lines.append(
            f"  {partition}:{a} ({titles.get(a, '')}) <-> "
            f"{partition}:{b} ({titles.get(b, '')}) :: {len(edges)} edge(s) [{kstr}]"
        )
    lines.append(
        "  Note: These are ONLY pre-existing explicit cross-edges — not the full "
        "boundary of knowledge flow (unlinked clusters may still share hidden "
        "bottlenecks, assumptions, or governing mechanisms)."
    )
    return "\n".join(lines)


def _render_digest_text(partition: str, total_records: int, total_edges: int,
                        cluster_count: int, readings: Sequence[ClusterReading],
                        topology: str, notes: Sequence[str] = (),
                        shared_threads: Sequence[str] = ()) -> str:
    lines = [
        f"COMPLETE MULTI-CLUSTER KNOWLEDGE FLOW MAP "
        f"({cluster_count} {partition}s covering {total_records:,} records & {total_edges:,} edges — 100% traversed)",
        "",
    ]
    for r in readings:
        lines.append(f"### {r.cluster}")
        lines.append(r.comprehension.strip())
        lines.append("")
    if shared_threads:
        lines.append("UNLINKED KNOWLEDGE FLOWS (INTERNAL & MULTI-CLUSTER):")
        for t in shared_threads:
            lines.append(f"  - {t.strip()}")
        lines.append("")
    if notes:
        lines.append("READER NOTES:")
        for n in notes:
            lines.append(f"  - {n}")
        lines.append("")
    lines.append(topology)
    return "\n".join(lines)


def _fallback_reading(batch: Dict[str, Any]) -> List[ClusterReading]:
    return [
        ClusterReading(
            cluster=cname,
            comprehension=(
                f"Reader batch did not return structured JSON ({batch['record_count']} records); "
                f"inspect directly via `python graph.py cluster {cname.split()[0]} --brief --order dfs`."
            ),
        )
        for cname in batch["clusters"]
    ]


def has_multiple_clusters(knowledge: Any) -> bool:
    cpath = getattr(knowledge, "corpus_path", "")
    if cpath and (Path(cpath) / "manifest.json").is_file():
        data = corpus._load(Path(cpath))
    else:
        data = corpus._runtime_data(knowledge)
    _, groups, _ = _partition_groups(data)
    return len(groups) > 1


def _content_fingerprint(corpus_dir: Path) -> Tuple[str, str]:
    """Return the (records_sha256, edges_sha256) pair from a corpus manifest."""
    try:
        manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
        files = manifest.get("files") or {}
        return str(files.get("records.jsonl", "")), str(files.get("edges.jsonl", ""))
    except (OSError, ValueError):
        return "", ""


def _load_cached_map(cache_path: Path) -> str:
    """Load a cached cluster_map.json from cache_path or a sibling identical corpus."""
    candidates = [cache_path]
    corpus_dir = cache_path.parent
    fp = _content_fingerprint(corpus_dir)
    if all(fp) and corpus_dir.parent.is_dir():
        for sibling in sorted(corpus_dir.parent.iterdir()):
            if sibling == corpus_dir or not sibling.is_dir():
                continue
            if _content_fingerprint(sibling) == fp:
                candidates.append(sibling / cache_path.name)
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            cached = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("rendered"):
                if cand != cache_path:
                    try:
                        cache_path.write_text(cand.read_text(encoding="utf-8"), encoding="utf-8")
                    except OSError:
                        pass
                return str(cached["rendered"])
        except (OSError, ValueError):
            continue
    return ""


def comprehend(bench: Bench, knowledge: Any, workdir: str,
               *, reader_model: str = "",
               budget_chars: Optional[int] = None
               ) -> Tuple[str, float, str, List[Session]]:
    """Run concurrent cluster comprehension over 100% of records and edges."""
    cpath = getattr(knowledge, "corpus_path", "")
    if cpath and (Path(cpath) / "manifest.json").is_file():
        data = corpus._load(Path(cpath))
        cache_path = Path(cpath) / "cluster_map.json"
    else:
        data = corpus._runtime_data(knowledge)
        cache_path = None

    effective_budget = int(budget_chars or getattr(knowledge, "budget", 0) or 120_000)
    partition, batches = plan_batches(data, budget_chars=effective_budget)
    _, groups, _ = _partition_groups(data)
    topology = cross_cluster_topology(data)

    if cache_path is not None:
        cached_rendered = _load_cached_map(cache_path)
        if cached_rendered:
            return cached_rendered, 0.0, "", []

    schema = json.dumps(BatchDigest.model_json_schema(), indent=2)
    chosen_model = _reader_model(bench, reader_model)
    root = Path(workdir).resolve() / "turns" / "cluster-readers"
    root.mkdir(parents=True, exist_ok=True)

    def _run_batch(batch: Dict[str, Any]) -> Tuple[int, List[ClusterReading], List[str], Session, str]:
        room = tempfile.mkdtemp(prefix=f"batch-{batch['index']:02d}-", dir=root)
        prompt = (
            f"Read every record and edge in {', '.join(batch['clusters'])} below "
            f"({batch['record_count']} records) and report your scientific comprehension "
            f"of its DFS knowledge flow, explicit bridges, external gaps, and "
            f"unlinked patterns within and across clusters (`shared_threads`).\n\n"
            f"{batch['text']}"
        )
        session = bench.ask(
            "CLUSTER_READER",
            prompt,
            room,
            charter=CHARTER,
            schema=schema,
            model=chosen_model,
            tools="" if bench.cli == "claude" else None,
        )
        if getattr(session, "exhausted", ""):
            return batch["index"], [], [], session, session.exhausted
        if session.structured:
            try:
                digest = BatchDigest.model_validate(session.structured)
                if digest.clusters:
                    return batch["index"], list(digest.clusters), list(digest.shared_threads), session, ""
            except Exception:
                pass
            try:
                single = ClusterReading.model_validate(session.structured)
                return batch["index"], [single], [], session, ""
            except Exception:
                pass
        return batch["index"], _fallback_reading(batch), [], session, ""

    results: List[Tuple[int, List[ClusterReading], List[str], Session, str]] = []
    max_workers = (
        1 if getattr(bench, "sequential", False)
        else (min(2, len(batches)) if getattr(bench, "cli", "") == "gemini" else len(batches))
    )
    if max_workers <= 1:
        results = [_run_batch(b) for b in batches]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_run_batch, batches))

    results.sort(key=lambda r: r[0])
    total_cost = sum(float(getattr(r[3], "cost_usd", 0.0) or 0.0) for r in results)
    sessions = [r[3] for r in results]
    exhausted = next((r[4] for r in results if r[4]), "")
    if exhausted:
        return "", total_cost, exhausted, sessions

    all_readings: List[ClusterReading] = []
    all_shared: List[str] = []
    notes: List[str] = []
    for idx, readings, shared, sess, _ in results:
        all_readings.extend(readings)
        all_shared.extend(s for s in shared if str(s).strip())
        if sess.failed or not sess.structured:
            notes.append(f"Batch {idx} fell back to structural pointer ({sess.stopped or 'no structured output'}).")

    rendered = _render_digest_text(
        partition=partition,
        total_records=len(data["records"]),
        total_edges=len(data["edges"]),
        cluster_count=len(groups),
        readings=all_readings,
        topology=topology,
        notes=notes,
        shared_threads=all_shared,
    )

    if cache_path is not None and not notes:
        try:
            cache_path.write_text(
                json.dumps({"rendered": rendered, "batches": len(batches),
                            "clusters": len(groups)}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    return rendered, total_cost, "", sessions
