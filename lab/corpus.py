"""Materialize and inspect a complete, immutable graph snapshot."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence


FORMAT = 1
DATA_FILES = (
    "records.jsonl", "edges.jsonl", "history.jsonl", "series.jsonl",
    "legend.json", "graph.py",
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _jsonl(rows: Iterable[Any]) -> str:
    return "".join(_json(row) + "\n" for row in rows)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relation_roles() -> dict[str, Any]:
    from trackinizer.types.edges import kind_group_members
    from trackinizer.types.inquiries import KIND_TO_CLASS

    from lab import atlas
    roles = atlas.roles()
    return {
        "hierarchy": list(roles.hierarchy),
        "provenance": list(roles.provenance),
        "prerequisite": list(roles.prerequisite),
        "evidence": list(roles.evidence),
        "descent": list(roles.tree),
        "root_kinds": sorted(kind_group_members(roles.root_group))
        if roles.root_group else [],
        "record_kinds": sorted(KIND_TO_CLASS),
        "reading": "Derived from the schema's own structure, not from a list "
                   "of names. `descent` is what puts a record under another "
                   "and therefore what forms families; `evidence` carries "
                   "signed weight and forms no family.",
    }


def _snapshot_rows(knowledge: Any) -> tuple[list[dict[str, Any]],
                                             list[dict[str, Any]],
                                             dict[str, list[dict]],
                                             dict[str, list[dict]]]:
    records = sorted(knowledge.records,
                     key=lambda r: (str(r.get("kind")), str(r.get("id"))))
    edges = sorted(knowledge.edges,
                   key=lambda e: (str(e.get("from_id")),
                                  str(e.get("edge_kind")), str(e.get("to_id"))))
    history = {str(k): list(v) for k, v in
               sorted((getattr(knowledge, "history", {}) or {}).items())}
    series = {str(k): list(v) for k, v in
              sorted((getattr(knowledge, "series", {}) or {}).items())}
    return records, edges, history, series


def materialize(knowledge: Any, workdir: Any) -> Path:
    records, edges, history, series = _snapshot_rows(knowledge)
    legend = knowledge.legend.model_dump(mode="json")
    tool = Path(__file__).read_text(encoding="utf-8")
    outside = sum(1 for edge in edges if edge.get("peer_outside_read"))
    limitations = [
        "Agent-session transcripts are not embedded in this epistemic snapshot."
    ]
    if knowledge.narrowed:
        limitations.append("Kinds narrowed to: " + ", ".join(knowledge.narrowed))
    if knowledge.scoped.strip():
        limitations.append("Scoped: " + knowledge.scoped.strip())
    if knowledge.truncated:
        limitations.append("Paging stopped on: " + ", ".join(knowledge.truncated))
    if knowledge.withheld_sessions:
        limitations.append(
            f"{knowledge.withheld_sessions} agent transcript(s) were withheld.")
    if outside:
        limitations.append(
            f"{outside} edge(s) reach a record outside this declared read.")

    # WHICH RELATION PLAYS WHICH PART, DERIVED ONCE AND WRITTEN DOWN.
    #
    # `graph.py` ships as a standalone script with no imports from this
    # package, so it cannot derive these itself — which is why `_families`
    # had the two names typed into it, and why `_chain` copied them. A typed
    # name is wrong on any graph whose schema calls them something else, and
    # it is silently wrong: the families come back as one undifferentiated
    # blob and nothing says why.
    #
    # Derived here, where the schema IS importable, and carried in the
    # manifest so the tool reads them rather than remembering them.
    descent = _relation_roles()

    scope = {
        "source": knowledge.source,
        "at": knowledge.at,
        "relations": descent,
        "narrowed": list(knowledge.narrowed),
        "scoped": knowledge.scoped,
        "withheld_sessions": knowledge.withheld_sessions,
        "truncated": list(knowledge.truncated),
        "peer_outside_read": outside,
        "limitations": limitations,
        "complete_within_declared_scope": not knowledge.truncated and outside == 0,
    }
    payload = {
        "format": FORMAT,
        "scope": scope,
        "records": records,
        "edges": edges,
        "history": history,
        "series": series,
        "legend": legend,
        "tool": tool,
    }
    digest = hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()
    root = Path(workdir).resolve() / "corpora" / digest
    manifest_path = root / "manifest.json"
    files = {
        "records.jsonl": _jsonl(records),
        "edges.jsonl": _jsonl(edges),
        "history.jsonl": _jsonl(
            {"id": handle, "events": events}
            for handle, events in history.items()),
        "series.jsonl": _jsonl(
            {"id": handle, "points": points}
            for handle, points in series.items()),
        "legend.json": _json(legend) + "\n",
        "graph.py": tool,
    }
    manifest = {
        **scope,
        "format": FORMAT,
        "digest": digest,
        "counts": {
            "records": len(records),
            "edges": len(edges),
            "history_records": len(history),
            "history_events": sum(len(v) for v in history.values()),
            "series_records": len(series),
            "series_points": sum(len(v) for v in series.values()),
            "per_kind": dict(Counter(str(row.get("kind")) for row in records)),
        },
        "authoritative_files": [
            "records.jsonl", "edges.jsonl", "history.jsonl", "series.jsonl",
            "legend.json",
        ],
        "files": {
            name: hashlib.sha256(content.encode("utf-8")).hexdigest()
            for name, content in files.items()
        },
    }
    if _snapshot_matches(root, manifest):
        return root

    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (root / name).write_text(content, encoding="utf-8")
    manifest_path.write_text(_json(manifest) + "\n", encoding="utf-8")
    return root


def _snapshot_matches(root: Path, manifest: dict[str, Any]) -> bool:
    try:
        saved = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if saved != manifest:
            return False
        return all(_sha(root / name) == expected
                   for name, expected in manifest["files"].items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _indexed(records: list[dict[str, Any]], edges: list[dict[str, Any]],
             history: dict[str, list[dict]] | None = None,
             series: dict[str, list[dict]] | None = None,
             manifest: dict[str, Any] | None = None
             ) -> dict[str, Any]:
    by_id = {str(row["id"]): row for row in records}
    outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    incoming: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in edges:
        outgoing[str(edge["from_id"])].append(edge)
        incoming[str(edge["to_id"])].append(edge)
    return {
        "manifest": manifest or {}, "records": records, "edges": edges,
        "history": history or {}, "series": series or {}, "by_id": by_id,
        "outgoing": outgoing, "incoming": incoming,
    }


def _load(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

    def rows(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in
                (root / name).read_text(encoding="utf-8").splitlines() if line]

    records = rows("records.jsonl")
    edges = rows("edges.jsonl")
    history = {row["id"]: row["events"] for row in rows("history.jsonl")}
    series = {row["id"]: row["points"] for row in rows("series.jsonl")}
    return _indexed(records, edges, history, series, manifest)


def _page(rows: Sequence[Any], offset: int, limit: int,
          all_rows: bool) -> dict[str, Any]:
    if all_rows:
        return {"total": len(rows), "items": list(rows)}
    stop = offset + limit
    return {
        "total": len(rows), "offset": offset, "limit": limit,
        "items": list(rows[offset:stop]),
        "next_offset": stop if stop < len(rows) else None,
    }


def _neighbours(data: dict[str, Any], handle: str,
                direction: str = "both") -> list[str]:
    return sorted({nxt for nxt, _edge in _steps(data, handle, direction)})


def _steps(data: dict[str, Any], handle: str,
           direction: str) -> list[tuple[str, dict[str, Any]]]:
    steps: list[tuple[str, dict[str, Any]]] = []
    if direction in ("out", "both"):
        steps.extend((str(edge["to_id"]), edge)
                     for edge in data["outgoing"].get(handle, []))
    if direction in ("in", "both"):
        steps.extend((str(edge["from_id"]), edge)
                     for edge in data["incoming"].get(handle, []))
    return sorted(steps, key=lambda pair: (
        pair[0], str(pair[1].get("edge_kind")), str(pair[1].get("from_id")),
        str(pair[1].get("to_id"))))


def _induced_edges(data: dict[str, Any],
                   seen: set[str]) -> list[dict[str, Any]]:
    return [edge for edge in data["edges"]
            if str(edge["from_id"]) in seen and str(edge["to_id"]) in seen]


def _micros(value: Any) -> int:
    if not isinstance(value, str) or not value:
        return 0
    try:
        stamp = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return 0
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=datetime.timezone.utc)
    elapsed = stamp.astimezone(datetime.timezone.utc) - datetime.datetime(
        1970, 1, 1, tzinfo=datetime.timezone.utc)
    return ((elapsed.days * 86400 + elapsed.seconds) * 1_000_000
            + elapsed.microseconds)


def _family_group(key: str, root: dict[str, Any] | None,
                  members: list[dict[str, Any]]) -> dict[str, Any]:
    newest = members[0].get("created")
    kinds: Counter[str] = Counter()
    for member in members:
        kind = str(member.get("kind"))
        kinds[kind] += 1
        if _micros(member.get("created")) > _micros(newest):
            newest = member.get("created")
    return {
        "key": key, "root": root,
        "members": [str(member["id"]) for member in members],
        "newest": newest, "kinds": dict(kinds),
    }


def _families(data: dict[str, Any]) -> dict[str, Any]:
    # Read off the manifest, not named here. The two relations that form
    # families were typed into this function, which is correct for one schema
    # and silently wrong for any other: the families come back as a single
    # undifferentiated blob and nothing explains why.
    hierarchy = _roles(data, "hierarchy")
    provenance = _roles(data, "provenance")
    prerequisite = _roles(data, "prerequisite")
    root_kinds = _roles(data, "root_kinds")
    descent = tuple(hierarchy) + tuple(provenance)

    by_id = data["by_id"]
    below: dict[str, list[str]] = defaultdict(list)
    narrowing: set[str] = set()
    bound: set[tuple[str, str]] = set()
    for edge in data["edges"]:
        source, target = str(edge["from_id"]), str(edge["to_id"])
        if edge.get("edge_kind") in tuple(hierarchy) + tuple(prerequisite):
            bound.add((source, target))
            bound.add((target, source))
    for edge in data["edges"]:
        source, target = str(edge["from_id"]), str(edge["to_id"])
        kind = edge.get("edge_kind")
        if kind not in descent:
            continue
        if source not in by_id or target not in by_id:
            continue
        if (kind in provenance
                and by_id[source].get("kind") in root_kinds
                and by_id[target].get("kind") in root_kinds
                and (source, target) in bound):
            # The UI suppresses a requires companion between two Issues.
            continue
        if kind in hierarchy:
            narrowing.add(source)
        below[target].append(source)

    roots = sorted(
        (row for row in data["records"]
         if row.get("kind") in root_kinds and row["id"] not in narrowing
         and row["id"] in below),
        key=lambda row: _micros(row.get("created")), reverse=True)
    above: dict[str, list[tuple[str, int]]] = {
        str(row["id"]): [] for row in data["records"]}
    groups: list[dict[str, Any]] = []
    for root in roots:
        root_id = str(root["id"])
        depths = {root_id: 0}
        pending = deque([root_id])
        while pending:
            handle = pending.popleft()
            for child in below.get(handle, []):
                if child not in depths:
                    depths[child] = depths[handle] + 1
                    pending.append(child)
        for handle, depth in depths.items():
            above[handle].append((root_id, depth))
        groups.append(_family_group(
            root_id, root, [by_id[handle] for handle in depths]))

    under = {
        handle: [root for root, _depth in sorted(tops, key=lambda item: item[1])]
        for handle, tops in above.items()
    }
    groups.sort(key=lambda group: _micros(group["newest"]), reverse=True)
    unrooted = [row for row in data["records"] if not above[str(row["id"])]]
    if unrooted:
        groups.append(_family_group("unrooted", None, unrooted))
    return {
        "purpose": "Traversal staging only; family membership is not evidence.",
        "groups": groups,
        "home": {handle: tops[0] if tops else "unrooted"
                 for handle, tops in under.items()},
        "under": under,
    }


def _island_cap(total: int) -> int:
    return max(240, math.ceil(total * 0.4))


def _least_island(total: int) -> int:
    return min(24, max(3, math.ceil(total * 0.08)))


def _split_island(key: str, members: list[str],
                  children_of: dict[str, list[str]], cap: int
                  ) -> list[tuple[str, list[str]]]:
    if len(members) <= cap:
        return [(key, members)]
    member_set = set(members)
    depth = {key: 0}
    pending = deque([key])
    while pending:
        handle = pending.popleft()
        for child in children_of.get(handle, []):
            if child not in member_set or child in depth:
                continue
            depth[child] = depth[handle] + 1
            pending.append(child)
    ordered = sorted(members, key=lambda handle: depth.get(handle, len(members)))
    chunks = math.ceil(len(ordered) / cap)
    per = math.ceil(len(ordered) / chunks)
    return [(ordered[at], ordered[at:at + per])
            for at in range(0, len(ordered), per)]


def _island_group(key: str, by_id: dict[str, dict[str, Any]],
                  members: list[str]) -> dict[str, Any]:
    rows = [by_id[handle] for handle in members]
    newest = rows[0].get("created")
    kinds: Counter[str] = Counter()
    for row in rows:
        kind = str(row.get("kind"))
        kinds[kind] += 1
        if _micros(row.get("created")) > _micros(newest):
            newest = row.get("created")
    return {
        "key": key, "head": by_id[key], "members": members,
        "size": len(members), "newest": newest, "kinds": dict(kinds),
    }


def _islands(data: dict[str, Any]) -> dict[str, Any]:
    """Partition records the way the UI canvas draws its visual islands."""
    hierarchy = _roles(data, "hierarchy")
    provenance = _roles(data, "provenance")
    prerequisite = _roles(data, "prerequisite")
    root_kinds = _roles(data, "root_kinds")
    nodes = sorted(data["records"], key=lambda row: (
        _micros(row.get("created")), str(row["id"])))
    by_id = {str(row["id"]): row for row in nodes}
    children_of: dict[str, list[str]] = defaultdict(list)
    parent_of: dict[str, str] = {}
    kin: dict[str, list[str]] = defaultdict(list)
    pointed_at: dict[str, list[str]] = defaultdict(list)
    bound: set[tuple[str, str]] = set()
    edges: list[tuple[str, str, dict[str, Any]]] = []
    for edge in data["edges"]:
        source, target = str(edge["from_id"]), str(edge["to_id"])
        if source not in by_id or target not in by_id:
            continue
        edges.append((source, target, edge))
        if edge.get("edge_kind") in tuple(hierarchy) + tuple(prerequisite):
            bound.add((source, target))
            bound.add((target, source))
    for source, target, edge in edges:
        kind = edge.get("edge_kind")
        kinship = kind in hierarchy or (
            kind in provenance
            and not (by_id[source].get("kind") in root_kinds
                     and by_id[target].get("kind") in root_kinds
                     and (source, target) in bound))
        if kinship:
            children_of[target].append(source)
            kin[target].append(source)
            kin[source].append(target)
            parent_of.setdefault(source, target)
        pointed_at[target].append(source)

    seen: set[str] = set()
    components: list[tuple[str, list[str], bool]] = []
    for node in nodes:
        start = str(node["id"])
        if start in seen:
            continue
        members = [start]
        seen.add(start)
        for handle in members:
            for other in kin.get(handle, []):
                if other not in seen:
                    seen.add(other)
                    members.append(other)
        mine = set(members)
        built = {
            handle: bool(children_of.get(handle))
            or any(source in mine for source in pointed_at.get(handle, []))
            for handle in members
        }
        crown = ""
        crown_at: int | None = None
        for headed in (True, False):
            for handle in members:
                if handle in parent_of or (headed and not built[handle]):
                    continue
                at = _micros(by_id[handle].get("created"))
                if crown_at is None or at > crown_at:
                    crown, crown_at = handle, at
            if crown:
                break
        if not crown:
            for handle in members:
                at = _micros(by_id[handle].get("created"))
                if crown_at is None or at > crown_at:
                    crown, crown_at = handle, at
        components.append((crown, members, not built[crown]))

    cap = _island_cap(len(nodes))
    least = _least_island(len(nodes))
    refined: dict[str, str] = {}
    headless: set[str] = set()
    for crown, members, nameless in components:
        for key, row in _split_island(crown, members, children_of, cap):
            if nameless:
                headless.add(key)
            for handle in row:
                refined[handle] = key

    parent: dict[str, str] = {}
    size: dict[str, int] = {}
    for key in refined.values():
        parent.setdefault(key, key)
        size[key] = size.get(key, 0) + 1

    def find(key: str) -> str:
        top = key
        while parent.get(top, top) != top:
            top = parent[top]
        current = key
        while current != top:
            following = parent[current]
            parent[current] = top
            current = following
        return top

    touch: dict[str, dict[str, int]] = defaultdict(dict)

    def meets(source: str, target: str) -> None:
        row = touch[source]
        row[target] = row.get(target, 0) + 1

    for source, target, _edge in edges:
        left, right = refined.get(source), refined.get(target)
        if left is None or right is None or left == right:
            continue
        meets(left, right)
        meets(right, left)

    def busiest(row: dict[str, int]) -> str | None:
        best = None
        count = 0
        for key, value in row.items():
            if value > count:
                best, count = key, value
        return best

    window: dict[str, list[int]] = {}
    for handle, key in refined.items():
        at = _micros(by_id[handle].get("created"))
        row = window.setdefault(key, [at, at])
        row[0] = min(row[0], at)
        row[1] = max(row[1], at)

    def nearest(small: str, ranked: list[str]) -> str:
        first, last = window.get(small, [0, 0])
        into = ranked[-1]
        gap = math.inf
        for key in reversed(ranked):
            if key == small:
                continue
            start, end = window.get(key, [0, 0])
            distance = start - last if last < start else first - end if first > end else 0
            if distance < gap:
                into, gap = key, distance
        return into

    def pull(key: str) -> int:
        return sum(touch.get(key, {}).values())

    def absorb(small: str, fallback: str) -> None:
        readable: dict[str, int] = {}
        undersized: dict[str, int] = {}
        for other, count in touch.get(small, {}).items():
            representative = find(other)
            if representative == small:
                continue
            row = readable if size[representative] >= least else undersized
            row[representative] = row.get(representative, 0) + count
        home = busiest(readable) or busiest(undersized) or fallback
        parent[small] = home
        size[home] += size.pop(small)
        row_small = touch.pop(small, {})
        row_home = touch.setdefault(home, {})
        for other, count in row_small.items():
            row_home[other] = count
        row_home.pop(small, None)
        row_home.pop(home, None)

    while True:
        ranked = sorted(
            (key for key in size if find(key) == key),
            key=lambda key: (size[key], pull(key)))
        if len(ranked) < 2:
            break
        small = next((key for key in ranked if size[key] < least), None)
        if small is None:
            break
        fallback = ranked[-1] if touch.get(small) else nearest(small, ranked)
        absorb(small, fallback)

    homes = {handle: find(key) for handle, key in refined.items()}
    held: dict[str, list[str]] = defaultdict(list)
    for handle, key in homes.items():
        held[key].append(handle)
    nameless: set[str] = set()
    for key, members in held.items():
        mine = set(members)
        built = bool(children_of.get(key)) or any(
            source in mine for source in pointed_at.get(key, []))
        if not built:
            nameless.add(key)
    groups = []
    for key, members in held.items():
        group = _island_group(key, by_id, members)
        group["headless"] = key in nameless
        groups.append(group)
    groups.sort(key=lambda group: (-group["size"], group["key"]))
    return {
        "purpose": "UI canvas orientation only; island membership is not evidence.",
        "cap": cap, "minimum": least,
        "relations": {
            "hierarchy": list(hierarchy), "provenance": list(provenance),
            "prerequisite": list(prerequisite), "root_kinds": list(root_kinds),
        },
        "groups": groups, "home": homes,
        "headless": [group["key"] for group in groups if group["headless"]],
    }


def _roles(data: dict[str, Any], part: str) -> tuple[str, ...]:
    """Which relations play one structural part, read off the manifest.

    Written there at materialise time, where the schema is importable. Read
    here rather than named, so this tool works on a graph whose schema calls
    its relations something else entirely.
    """
    relations = data.get("manifest", {}).get("relations") or {}
    found = tuple(relations.get(part) or ())
    if not found:
        # NOT GUESSED. A fallback here would be a relation name typed into a
        # tool that is meant to work on somebody else's schema, and it would
        # be silently wrong rather than loudly absent: families would come
        # back as one blob, descent would reach nothing, and every answer
        # would still look like an answer.
        raise SystemExit(
            f"this corpus's manifest declares no {part!r} relation, so "
            f"descent through it cannot be computed. The manifest is written "
            f"at materialise time from the schema itself; a snapshot without "
            f"it was written by an older version and should be re-materialised.")
    return found


def _runtime_relations() -> dict[str, Any]:
    try:
        return _relation_roles()
    except (ImportError, AttributeError, SystemExit):
        return {}


def _runtime_data(knowledge: Any) -> dict[str, Any]:
    records, edges, history, series = _snapshot_rows(knowledge)
    return _indexed(records, edges, history, series, {
        "relations": _runtime_relations(),
        "scope": {
            "scoped": str(getattr(knowledge, "scoped", "") or ""),
            "truncated": tuple(getattr(knowledge, "truncated", ()) or ()),
        },
    })


def _generic_groups(data: dict[str, Any],
                    members: Iterable[str] | None = None) -> dict[str, Any]:
    by_id = (data["by_id"] if members is None else
             {handle: data["by_id"][handle] for handle in members
              if handle in data["by_id"]})
    adjacent: dict[str, set[str]] = {handle: set() for handle in by_id}
    for edge in data["edges"]:
        source, target = str(edge["from_id"]), str(edge["to_id"])
        if source in by_id and target in by_id:
            adjacent[source].add(target)
            adjacent[target].add(source)
    seen: set[str] = set()
    groups: list[dict[str, Any]] = []
    home: dict[str, str] = {}
    under: dict[str, list[str]] = {}
    for start in sorted(by_id):
        if start in seen:
            continue
        component = [start]
        seen.add(start)
        for handle in component:
            for other in sorted(adjacent[handle]):
                if other not in seen:
                    seen.add(other)
                    component.append(other)
        key = component[0]
        kinds = Counter(str(by_id[handle].get("kind")) for handle in component)
        groups.append({
            "key": key, "root": None, "members": component,
            "size": len(component), "kinds": dict(kinds),
        })
        for handle in component:
            home[handle] = key
            under[handle] = [key]
    return {
        "purpose": "Connected components computed from the supplied graph; "
                   "membership is navigation, never evidence.",
        "groups": groups, "home": home, "under": under,
    }


def _schema_applies(data: dict[str, Any]) -> bool:
    relations = data.get("manifest", {}).get("relations") or {}
    known = set(relations.get("record_kinds") or ())
    return bool(known) and all(
        str(row.get("kind")) in known for row in data["records"])


def _partitions(data: dict[str, Any]) -> tuple[dict[str, Any], str,
                                               dict[str, Any]]:
    if not _schema_applies(data):
        return (_generic_groups(data), "component",
                {"groups": [], "home": {}, "headless": []})
    try:
        families = _families(data)
    except SystemExit:
        clusters, kind = _generic_groups(data), "component"
    else:
        rooted = [group for group in families["groups"]
                  if isinstance(group.get("root"), dict)]
        if rooted:
            covered = {handle for group in rooted for handle in group["members"]}
            rootless = [handle for handle in data["by_id"] if handle not in covered]
            clusters = {**families, "groups": rooted}
            if rootless:
                extra = _generic_groups(data, rootless)
                clusters["groups"] += extra["groups"]
                clusters["home"].update(extra["home"])
                clusters["under"].update(extra["under"])
            kind = "family"
        else:
            clusters, kind = _generic_groups(data), "component"
    try:
        islands = _islands(data)
    except SystemExit:
        islands = {"groups": [], "home": {}, "headless": []}
    return clusters, kind, islands


def _subgraph(data: dict[str, Any], members: Sequence[str],
              edge_kinds: set[str] | None = None) -> dict[str, Any]:
    keep = set(members)
    records = [data["by_id"][handle] for handle in members
               if handle in data["by_id"]]
    edges = [edge for edge in data["edges"]
             if str(edge["from_id"]) in keep and str(edge["to_id"]) in keep
             and (edge_kinds is None
                  or str(edge.get("edge_kind")) in edge_kinds)]
    return _indexed(records, edges)


def _component_seeds(data: dict[str, Any]) -> list[str]:
    adjacent: dict[str, set[str]] = {handle: set() for handle in data["by_id"]}
    for edge in data["edges"]:
        source, target = str(edge["from_id"]), str(edge["to_id"])
        if source in adjacent and target in adjacent:
            adjacent[source].add(target)
            adjacent[target].add(source)
    seen: set[str] = set()
    seeds: list[str] = []
    for start in sorted(adjacent):
        if start in seen:
            continue
        seeds.append(start)
        pending = [start]
        seen.add(start)
        while pending:
            handle = pending.pop()
            for other in adjacent[handle]:
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
    return seeds


def _cover(data: dict[str, Any], seeds: Sequence[str], order: str,
           direction: str = "both") -> list[str]:
    handles: list[str] = []
    seen: set[str] = set()
    depth = max(0, len(data["records"]) - 1)
    for seed in seeds:
        if seed not in data["by_id"]:
            continue
        visited, _edges = _traverse(data, seed, depth, direction, order)
        for handle in visited:
            if handle not in seen:
                seen.add(handle)
                handles.append(handle)
    return handles


def _flow_view(data: dict[str, Any], members: Sequence[str], root_id: str,
               partition: str, order: str) -> tuple[dict[str, Any], list[str],
                                                   list[str], str]:
    relations = data.get("manifest", {}).get("relations") or {}
    if _schema_applies(data):
        descent = set(relations.get("descent") or ())
    else:
        descent = {str(edge.get("edge_kind")) for edge in data["edges"]}
    flow = _subgraph(data, members, descent)
    rooted = partition != "island" and root_id in flow["by_id"]
    seeds = [root_id] if rooted else []
    seeds += [seed for seed in _component_seeds(flow) if seed not in seeds]
    direction = "in" if rooted else "both"
    return flow, _cover(flow, seeds, order, direction), seeds, direction


def _cluster_view(data: dict[str, Any], group: dict[str, Any],
                  under: dict[str, list[str]], partition: str,
                  order: str) -> dict[str, Any]:
    members = [str(handle) for handle in group["members"]]
    member_set = set(members)
    sub = _subgraph(data, members)
    root = group.get("root") or group.get("head")
    root_id = str(root["id"]) if isinstance(root, dict) else ""
    seeds = ([root_id] if root_id in sub["by_id"] else []) + [
        seed for seed in _component_seeds(sub) if seed != root_id]
    handles = _cover(sub, seeds, order)
    flow, flow_handles, flow_seeds, flow_direction = _flow_view(
        data, members, root_id, partition, order)
    boundary = [edge for edge in data["edges"]
                if (str(edge["from_id"]) in member_set)
                != (str(edge["to_id"]) in member_set)]
    shared = {
        handle: [other for other in under.get(handle, []) if other != group["key"]]
        for handle in members if len(under.get(handle, [])) > 1
    }
    return {
        "partition": partition,
        "key": group["key"],
        "root": root_id or None,
        "title": str(root.get("title") or "") if isinstance(root, dict) else "",
        "size": len(members),
        "kinds": group.get("kinds", {}),
        "order": order,
        "seeds": seeds,
        "covered": len(set(handles)),
        "complete": set(handles) == member_set,
        "edges": len(sub["edges"]),
        "boundary_edges": len(boundary),
        "flow_records": len(set(flow_handles)),
        "flow_edges": len(flow["edges"]),
        "flow_complete": set(flow_handles) == set(flow["by_id"]),
        "flow_direction": flow_direction,
        "flow_seeds": flow_seeds,
        "shared": shared,
        "preview_records": [data["by_id"][handle] for handle in handles[:2]],
        "preview_edges": sub["edges"][:2],
        "boundary_preview": boundary[:1],
    }


def _cluster_reading(data: dict[str, Any], order: str = "dfs"
                     ) -> dict[str, Any]:
    clusters, kind, islands = _partitions(data)
    island_under = {handle: [key] for handle, key in islands["home"].items()}
    jobs = ([("cluster", index, group)
             for index, group in enumerate(clusters["groups"])]
            + [("island", index, group)
               for index, group in enumerate(islands["groups"])])
    views: dict[tuple[str, int], dict[str, Any]] = {}
    if jobs:
        with ThreadPoolExecutor(max_workers=min(32, len(jobs))) as pool:
            pending = {
                pool.submit(_cluster_view, data, group,
                            clusters["under"] if label == "cluster"
                            else island_under, kind if label == "cluster"
                            else "island", order): (label, index)
                for label, index, group in jobs
            }
            for future, (label, index) in pending.items():
                views[(label, index)] = future.result()
    def _band_rank(v: dict[str, Any]) -> tuple[int, int, str, int, str]:
        k = str(v.get("key", ""))
        head, _, tail = k.partition("#")
        return (
            -int(v.get("boundary_edges", 0)),
            -int(v.get("edges", 0)),
            head,
            int(tail) if tail.isdigit() else 0,
            k,
        )

    def _stratified_order(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Interleave large, medium, and compact clusters round-robin deterministically.

        Avoids both mega-hub monopoly (sorting purely by -size) and low-ID stub
        starvation (sorting purely by handle), giving every size regime equal exposure.
        """
        ranked = sorted(items, key=lambda v: (-int(v.get("size", 0)), _band_rank(v)))
        n = len(ranked)
        if n <= 3:
            return ranked
        thirds = max(1, (n + 2) // 3)
        bands = [
            sorted(ranked[:thirds], key=_band_rank),
            sorted(ranked[thirds : 2 * thirds], key=_band_rank),
            sorted(ranked[2 * thirds :], key=_band_rank),
        ]
        out: list[dict[str, Any]] = []
        max_len = max(len(b) for b in bands)
        for i in range(max_len):
            for band in bands:
                if i < len(band):
                    out.append(band[i])
        return out

    cluster_views = _stratified_order(
        [views[("cluster", index)] for index in range(len(clusters["groups"]))]
    )
    island_views = _stratified_order(
        [views[("island", index)] for index in range(len(islands["groups"]))]
    )
    all_records = set(data["by_id"])
    cluster_covered = {handle for group in clusters["groups"]
                       for handle in group["members"]}
    island_covered = {handle for group in islands["groups"]
                      for handle in group["members"]}
    home = clusters["home"]
    cross = sum(
        1 for edge in data["edges"]
        if str(edge["from_id"]) in home and str(edge["to_id"]) in home
        and home[str(edge["from_id"])] != home[str(edge["to_id"])])
    unresolved = [edge for edge in data["edges"]
                  if (str(edge["from_id"]) not in all_records
                      or str(edge["to_id"]) not in all_records)
                  and not edge.get("peer_outside_read")]
    boundary = [edge for edge in data["edges"]
                if (str(edge["from_id"]) in all_records)
                != (str(edge["to_id"]) in all_records)]
    incomplete = [f"{view['partition']}:{view['key']}"
                  for view in cluster_views + island_views
                  if not view["complete"] or not view["flow_complete"]]
    duplicate_records = len(data["records"]) - len(all_records)
    manifest = data.get("manifest", {})
    truncated = bool((manifest.get("scope") or {}).get("truncated")
                     or manifest.get("truncated"))
    complete = (
        duplicate_records == 0
        and cluster_covered == all_records
        and (not island_views or island_covered == all_records)
        and not unresolved
        and not truncated
        and not incomplete)
    return {
        "purpose": "Runtime graph traversal and coverage, not evidence or a "
                   "scientific conclusion. Query a cluster for its full "
                   "records, signed edges, boundary connections and flow.",
        "order": order,
        "parallel": len(jobs) > 1,
        "workers": min(32, len(jobs)),
        "complete": complete,
        "coverage": {
            "records": len(data["records"]),
            "unique_records": len(all_records),
            "duplicate_records": duplicate_records,
            "edges": len(data["edges"]),
            "boundary_edges": len(boundary),
            "unresolved_edges": len(unresolved),
            "clusters": len(cluster_views),
            "islands": len(island_views),
            "rootless_records": sum(
                len(group["members"]) for group in clusters["groups"]
                if not group.get("root")),
            "cross_cluster_edges": cross,
            "incomplete_clusters": incomplete,
            "source_truncated": truncated,
            "complete": complete,
        },
        "clusters": cluster_views,
        "islands": island_views,
    }


def _cluster_detail(data: dict[str, Any], selector: str, order: str
                    ) -> dict[str, Any]:
    clusters, kind, islands = _partitions(data)
    prefix, separator, key = selector.partition(":")
    if not separator:
        prefix, key = kind, selector
    if prefix == kind:
        group = next((g for g in clusters["groups"] if g["key"] == key), None)
        partition, under = kind, clusters["under"]
    elif prefix == "island":
        group = next((g for g in islands["groups"] if g["key"] == key), None)
        partition = "island"
        under = {handle: [home] for handle, home in islands["home"].items()}
    else:
        raise SystemExit(
            f"unknown cluster partition {prefix!r}; use {kind!r} or 'island'")
    if group is None:
        raise SystemExit(f"no {prefix} cluster named {key}")
    members = [str(handle) for handle in group["members"]]
    member_set = set(members)
    sub = _subgraph(data, members)
    root = group.get("root") or group.get("head")
    root_id = str(root["id"]) if isinstance(root, dict) else ""
    seeds = ([root_id] if root_id in sub["by_id"] else []) + [
        seed for seed in _component_seeds(sub) if seed != root_id]
    handles = _cover(sub, seeds, order)
    ordered = handles + sorted(member_set - set(handles))
    flow, flow_handles, flow_seeds, flow_direction = _flow_view(
        data, members, root_id, partition, order)
    induced = [edge for edge in data["edges"]
               if str(edge["from_id"]) in member_set
               and str(edge["to_id"]) in member_set]
    boundary = [edge for edge in data["edges"]
                if (str(edge["from_id"]) in member_set)
                != (str(edge["to_id"]) in member_set)]
    return {
        "purpose": "A complete scoped graph view. Membership and descent are "
                   "navigation; only the actual edges and source content can "
                   "support a scientific claim.",
        "partition": partition,
        "key": group["key"],
        "root": root_id or None,
        "title": str(root.get("title") or "") if isinstance(root, dict) else "",
        "order": order,
        "seeds": seeds,
        "dfs" if order == "dfs" else "bfs": ordered,
        "complete": set(handles) == member_set,
        "records": [data["by_id"][handle] for handle in ordered],
        "edges": induced,
        "boundary_edges": boundary,
        "flow": flow_handles,
        "flow_edges": flow["edges"],
        "flow_complete": set(flow_handles) == set(flow["by_id"]),
        "flow_direction": flow_direction,
        "flow_seeds": flow_seeds,
        "shared": {
            handle: [other for other in under.get(handle, []) if other != key]
            for handle in members if len(under.get(handle, [])) > 1
        },
    }


def read_clusters(knowledge: Any, order: str = "dfs") -> dict[str, Any]:
    if order not in ("bfs", "dfs"):
        raise ValueError("order must be 'bfs' or 'dfs'")
    return _cluster_reading(_runtime_data(knowledge), order)


def read_cluster(knowledge: Any, selector: str,
                 order: str = "dfs") -> dict[str, Any]:
    if order not in ("bfs", "dfs"):
        raise ValueError("order must be 'bfs' or 'dfs'")
    return _cluster_detail(_runtime_data(knowledge), selector, order)


def _chain(data: dict[str, Any], handle: str) -> dict[str, Any]:
    """How this record got here: its line up to its family root, root first.

    The question an agent asks first about any record it did not expect to
    find, and the one `path` answers badly. `path` walks edges in either
    direction and returns a shortest route, so it will happily reach a root
    through a citation — which is not how the record came to be there.

    This follows only the relations that put a record UNDER something, which
    is what made the families in the first place, so the answer is the record's
    actual line of descent. Each step says which relation carried it, because
    "refined from" and "produced by" are different accounts of how a record
    came to exist and the difference changes what it inherits.

    Loops terminate. A corpus can hold a cycle, and a reader following one by
    hand does not find out until it has gone round twice.
    """
    rows = data["by_id"]
    if handle not in rows:
        return {"handle": handle, "error": "no record of that handle"}
    descent = _roles(data, "descent")
    above: dict[str, tuple[str, str]] = {}
    for edge in data["edges"]:
        if edge.get("edge_kind") in descent:
            above.setdefault(str(edge["from_id"]),
                             (str(edge["to_id"]), str(edge["edge_kind"])))
    line: list[dict[str, Any]] = []
    seen = {handle}
    at = handle
    while at in above:
        parent, relation = above[at]
        if parent in seen or parent not in rows:
            break
        seen.add(parent)
        line.append({"handle": parent, "reached_by": relation,
                     "title": rows[parent].get("title")})
        at = parent
    return {
        "handle": handle,
        "title": rows[handle].get("title"),
        "line": list(reversed(line)),
        "root": line[-1]["handle"] if line else handle,
        "depth": len(line),
        "reading": "Root first, then each step down to this record. "
                   "`reached_by` is the relation that put the child under the "
                   "parent; it is descent, not evidence.",
    }


def _traverse(data: dict[str, Any], start: str, depth: int,
              direction: str, order: str) -> tuple[list[str], list[dict[str, Any]]]:
    expanded: dict[str, int] = {}
    emitted: set[str] = set()
    visited: list[str] = []
    pending: Any = deque([(start, 0)]) if order == "bfs" else [(start, 0)]
    while pending:
        handle, distance = pending.popleft() if order == "bfs" else pending.pop()
        if distance >= expanded.get(handle, distance + 1):
            continue
        if handle not in emitted:
            emitted.add(handle)
            visited.append(handle)
        expanded[handle] = distance
        if distance >= depth:
            continue
        following = [(nxt, edge) for nxt, edge in _steps(data, handle, direction)
                     if nxt != handle]
        if order == "dfs":
            following.reverse()
        for nxt, _edge in following:
            pending.append((nxt, distance + 1))
    return visited, _induced_edges(data, set(expanded))


def _walk(data: dict[str, Any], start: str, depth: int,
          direction: str) -> tuple[set[str], list[dict[str, Any]]]:
    visited, edges = _traverse(data, start, depth, direction, "bfs")
    return set(visited), edges


def _path(data: dict[str, Any], start: str, end: str,
          direction: str) -> list[str]:
    queue = deque([start])
    seen = {start}
    previous: dict[str, tuple[str, dict[str, Any]]] = {}
    while queue:
        handle = queue.popleft()
        if handle == end:
            break
        for nxt, edge in _steps(data, handle, direction):
            if nxt in seen:
                continue
            seen.add(nxt)
            previous[nxt] = (handle, edge)
            queue.append(nxt)
    if end != start and end not in previous:
        return []
    path = [end]
    while path[-1] != start:
        path.append(previous[path[-1]][0])
    return list(reversed(path))


def _path_edges(data: dict[str, Any], handles: list[str],
                direction: str) -> list[dict[str, Any]]:
    pairs = set(zip(handles, handles[1:]))
    return [edge for edge in data["edges"]
            if (str(edge["from_id"]), str(edge["to_id"])) in pairs
            or (direction in ("in", "both") and
                (str(edge["to_id"]), str(edge["from_id"])) in pairs)]


def _simple_paths(data: dict[str, Any], start: str, end: str,
                  direction: str, max_depth: int,
                  limit: int) -> tuple[list[dict[str, Any]], bool]:
    found: list[dict[str, Any]] = []
    stack: list[tuple[str, list[str], list[dict[str, Any]]]] = [
        (start, [start], [])]
    while stack:
        handle, handles, edges = stack.pop()
        if handle == end:
            found.append({"path": handles, "edges": edges})
            if len(found) >= limit:
                return found, bool(stack)
            continue
        if len(handles) - 1 >= max_depth:
            continue
        seen = set(handles)
        following = [(nxt, edge) for nxt, edge in _steps(data, handle, direction)
                     if nxt not in seen]
        for nxt, edge in reversed(following):
            stack.append((nxt, handles + [nxt], edges + [edge]))
    return found, False


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def _positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _parser(root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read the complete local graph corpus.")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="Verify counts and every checksum.")
    check.set_defaults(handler=lambda args, data: _check(root, data))

    counts = commands.add_parser("counts", help="Show the manifest counts.")
    counts.set_defaults(handler=lambda args, data: data["manifest"]["counts"])

    manifest = commands.add_parser("manifest", help="Show scope and completeness limits.")
    manifest.set_defaults(handler=lambda args, data: data["manifest"])

    islands = commands.add_parser(
        "islands", help="Show the UI canvas's visual islands for parallel reading.")
    islands.add_argument("--brief", action="store_true",
                         help="One-line-per-island summary sorted largest first.")
    islands.set_defaults(handler=lambda args, data: _groups_cli(_islands(data), "island", args))

    families = commands.add_parser(
        "families", help="Show the UI's topmost-Issue families for traversal.")
    families.add_argument("--brief", action="store_true",
                          help="One-line-per-family summary sorted largest first.")
    families.set_defaults(handler=lambda args, data: _groups_cli(_families(data), "family", args))

    clusters = commands.add_parser(
        "clusters", help="Run concurrent full-depth traversal of every cluster.")
    clusters.add_argument("--order", choices=("bfs", "dfs"), default="dfs")
    clusters.add_argument(
        "--summary", action="store_true",
        help="Compact JSON index of every cluster/island without heavy record/edge previews.")
    clusters.add_argument(
        "--brief", action="store_true",
        help="Compact one-line-per-cluster coverage index (~8k tokens for 870 clusters).")
    clusters.add_argument("--offset", type=_nonnegative, default=0)
    clusters.add_argument(
        "--limit", type=_nonnegative, default=0,
        help="Optional slice size for clusters/islands (0 means all).")
    clusters.set_defaults(handler=lambda args, data: _clusters_cli(data, args))

    cluster = commands.add_parser(
        "cluster", help="Read one cluster's records, edges, boundary and flow.")
    cluster.add_argument("selector", help="PARTITION:KEY, or a key in the primary partition")
    cluster.add_argument("--order", choices=("bfs", "dfs"), default="dfs")
    cluster.add_argument(
        "--brief", action="store_true",
        help="Multi-line human/agent-legible records, signed edges and boundary bridges without database boilerplate.")
    cluster.add_argument("--offset", type=_nonnegative, default=0)
    cluster.add_argument(
        "--limit", type=_nonnegative, default=0,
        help="Optional record slice size in --brief mode (0 means all).")
    cluster.set_defaults(handler=lambda args, data: _cluster_cli(data, args))

    chain = commands.add_parser(
        "chain", help="How a record got here: its line up to its family root.")
    chain.add_argument("handle")
    chain.set_defaults(handler=lambda args, data: _chain(data, args.handle))

    record = commands.add_parser("record", help="Read one record and its full neighbourhood.")
    record.add_argument("handle")
    record.set_defaults(handler=lambda args, data: _record(data, args.handle))

    walk = commands.add_parser("walk", help="Read a connected subgraph by BFS or DFS.")
    walk.add_argument("handle")
    walk.add_argument("--depth", type=_nonnegative, default=1)
    walk.add_argument("--direction", choices=("in", "out", "both"), default="both")
    walk.add_argument("--order", choices=("bfs", "dfs"), default="bfs")
    walk.add_argument(
        "--brief", action="store_true",
        help="Multi-line human/agent-legible records and edges without database boilerplate.")
    walk.set_defaults(handler=lambda args, data: _walk_result(data, args))

    neighbours = commands.add_parser("neighbours", help="Read every adjacent record.")
    neighbours.add_argument("handle")
    neighbours.add_argument("--direction", choices=("in", "out", "both"),
                            default="both")
    neighbours.set_defaults(handler=lambda args, data: _neighbours_result(data, args))

    path = commands.add_parser("path", help="Find a shortest path between two records.")
    path.add_argument("start")
    path.add_argument("end")
    path.add_argument("--direction", choices=("in", "out", "both"), default="both")
    path.set_defaults(handler=lambda args, data: _path_result(data, args))

    paths = commands.add_parser("paths", help="Enumerate bounded simple paths.")
    paths.add_argument("start")
    paths.add_argument("end")
    paths.add_argument("--direction", choices=("in", "out", "both"), default="both")
    paths.add_argument("--max-depth", type=_nonnegative, default=6)
    paths.add_argument("--limit", type=_positive, default=20)
    paths.set_defaults(handler=lambda args, data: _paths_result(data, args))

    search = commands.add_parser("search", help="Search every record, edge, history and series.")
    search.add_argument("term")
    search.add_argument("--kind")
    search.add_argument("--offset", type=_nonnegative, default=0)
    search.add_argument("--limit", type=_positive, default=50)
    search.add_argument("--all", action="store_true")
    search.set_defaults(handler=lambda args, data: _search(data, args))

    history = commands.add_parser("history", help="Read every retained audit event for a record.")
    history.add_argument("handle")
    history.set_defaults(handler=lambda args, data: {
        "id": args.handle, "events": data["history"].get(args.handle, [])})

    series = commands.add_parser("series", help="Read every retained metric point for an experiment.")
    series.add_argument("handle")
    series.set_defaults(handler=lambda args, data: {
        "id": args.handle, "points": data["series"].get(args.handle, [])})
    return parser


def _groups_cli(payload: dict[str, Any], label: str,
                args: argparse.Namespace) -> Any:
    if not getattr(args, "brief", False):
        return payload
    groups = sorted(payload.get("groups", []),
                    key=lambda g: (-int(g.get("size", 0)), str(g.get("key", ""))))
    lines = [f"{label.upper()}S total={len(groups)}"]
    for g in groups:
        head = g.get("head") or {}
        ttl = " ".join(str(head.get("title") or g.get("title") or "").split())[:72]
        kinds = " ".join(f"{k}x{n}" for k, n in sorted((g.get("kinds") or {}).items()))
        lines.append(f"  {label}:{g.get('key')} size={g.get('size')} [{kinds}] :: {ttl}")
    return "\n".join(lines)


_ENVELOPE_KEYS = frozenset({
    "id", "kind", "seq", "uuid", "title", "created", "modified", "ended",
    "account", "owner", "marginal_cost", "subscribers", "filed_from_chat",
    "app", "audience",
})


def _brief_record_lines(row: dict[str, Any],
                        projection_keys: frozenset[str] = frozenset()) -> list[str]:
    title = " ".join(str(row.get("title") or "").split())
    scalars: list[str] = []
    bodies: list[str] = []
    skip = _ENVELOPE_KEYS | projection_keys
    for key, val in sorted(row.items()):
        if key in skip or val in (None, "", [], {}):
            continue
        if isinstance(val, str):
            text = " ".join(val.strip().split())
            if not text:
                continue
            if len(text) <= 48 and "\n" not in val:
                scalars.append(f"{key}={text}")
            else:
                bodies.append(f"    {key}: {text}")
        elif isinstance(val, (int, float, bool)):
            scalars.append(f"{key}={val}")
        else:
            bodies.append(f"    {key}: {_json(val)}")
    tag_str = f" [{' '.join(scalars)}]" if scalars else ""
    return [f"  {row.get('id')}{tag_str} :: {title}", *bodies]


def _brief_edge_line(edge: dict[str, Any], by_id: dict[str, dict[str, Any]],
                     show_peer_title: bool = False,
                     inside: set[str] | None = None) -> str:
    val = edge.get("valence")
    vtag = f"({val:+g})" if isinstance(val, (int, float)) else ""
    line = f"  {edge.get('from_id')} --{edge.get('edge_kind')}{vtag}--> {edge.get('to_id')}"
    if show_peer_title and inside is not None:
        src, dst = str(edge.get("from_id")), str(edge.get("to_id"))
        ext = dst if src in inside and dst not in inside else (src if dst in inside else "")
        peer = by_id.get(ext) if ext else None
        if peer and peer.get("title"):
            pttl = " ".join(str(peer["title"]).split())[:80]
            line += f"  [outside {ext} :: {pttl}]"
    note = edge.get("note")
    if isinstance(note, str) and note.strip():
        line += f" | note: {' '.join(note.strip().split())}"
    return line


def _cluster_cli(data: dict[str, Any], args: argparse.Namespace) -> Any:
    detail = _cluster_detail(data, args.selector, args.order)
    if not getattr(args, "brief", False):
        return detail
    recs = detail["records"]
    offset = int(getattr(args, "offset", 0) or 0)
    limit = int(getattr(args, "limit", 0) or 0)
    sliced = recs[offset:offset + limit] if limit > 0 else recs[offset:]
    inside = {str(r.get("id")) for r in recs}
    ttl = " ".join(str(detail.get("title") or "").split())
    lines = [
        f"CLUSTER {detail['partition']}:{detail['key']} complete={detail['complete']} "
        f"order={detail['order']} records={len(recs)} edges={len(detail['edges'])} "
        f"boundary_edges={len(detail['boundary_edges'])} :: {ttl}",
        f"RECORDS ({len(sliced)} shown of {len(recs)}, offset={offset}):",
    ]
    for row in sliced:
        lines.extend(_brief_record_lines(row))
    if offset + len(sliced) < len(recs):
        lines.append(
            f"  ... ({len(recs) - offset - len(sliced)} more records; "
            f"pass --offset {offset + len(sliced)} --limit {limit or 200})")
    lines.append(f"EDGES ({len(detail['edges'])} internal):")
    for edge in detail["edges"]:
        lines.append(_brief_edge_line(edge, data["by_id"]))
    lines.append(f"BOUNDARY EDGES ({len(detail['boundary_edges'])} cross-cluster):")
    for edge in detail["boundary_edges"]:
        lines.append(_brief_edge_line(edge, data["by_id"],
                                      show_peer_title=True, inside=inside))
    return "\n".join(lines)


def _clusters_cli(data: dict[str, Any], args: argparse.Namespace) -> Any:
    reading = _cluster_reading(data, args.order)
    summary = bool(getattr(args, "summary", False))
    brief = bool(getattr(args, "brief", False))
    offset = int(getattr(args, "offset", 0) or 0)
    limit = int(getattr(args, "limit", 0) or 0)
    if brief:
        items = reading["islands"] + reading["clusters"]
        sliced = items[offset:offset + limit] if limit > 0 else items[offset:]
        cov = reading["coverage"]
        lines = [
            f"COMPLETE={reading['complete']} order={reading['order']} "
            f"records={cov['records']} edges={cov['edges']} "
            f"clusters={cov['clusters']} islands={cov['islands']} "
            f"cross_cluster_edges={cov['cross_cluster_edges']}"
        ]
        for v in sliced:
            ttl = " ".join(str(v.get("title") or "").split())[:72]
            lines.append(
                f"{v['partition']}:{v['key']} size={v['size']} edges={v['edges']} "
                f"boundary={v['boundary_edges']} :: {ttl}"
            )
        return "\n".join(lines)
    if not summary and offset == 0 and limit == 0:
        return reading

    def _trim(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sliced = items[offset:offset + limit] if limit > 0 else items[offset:]
        if not summary:
            return sliced
        keep_keys = (
            "partition", "key", "root", "title", "size", "kinds", "order",
            "covered", "complete", "edges", "boundary_edges", "flow_complete",
        )
        return [{k: item[k] for k in keep_keys if k in item} for item in sliced]

    out = dict(reading)
    out["total_clusters"] = len(reading["clusters"])
    out["total_islands"] = len(reading["islands"])
    out["clusters"] = _trim(reading["clusters"])
    out["islands"] = _trim(reading["islands"])
    return out


def _record(data: dict[str, Any], handle: str) -> dict[str, Any]:
    if handle not in data["by_id"]:
        raise SystemExit(f"no record named {handle}")
    neighbours = _neighbours(data, handle)
    incident = data["incoming"].get(handle, []) + data["outgoing"].get(handle, [])
    return {
        "record": data["by_id"][handle],
        "neighbours": [data["by_id"][h] for h in neighbours if h in data["by_id"]],
        "edges": incident,
        "history": data["history"].get(handle, []),
        "series": data["series"].get(handle, []),
    }


def _walk_result(data: dict[str, Any], args: argparse.Namespace) -> Any:
    if args.handle not in data["by_id"]:
        raise SystemExit(f"no record named {args.handle}")
    seen, edges = _traverse(data, args.handle, args.depth,
                            args.direction, args.order)
    recs = [data["by_id"][h] for h in seen if h in data["by_id"]]
    if getattr(args, "brief", False):
        lines = [
            f"WALK start={args.handle} depth={args.depth} direction={args.direction} "
            f"order={args.order} records={len(recs)} edges={len(edges)}",
            "RECORDS:",
        ]
        for row in recs:
            lines.extend(_brief_record_lines(row))
        lines.append("EDGES:")
        for edge in edges:
            lines.append(_brief_edge_line(edge, data["by_id"]))
        return "\n".join(lines)
    return {
        "start": args.handle, "depth": args.depth, "direction": args.direction,
        "order": args.order,
        "records": recs,
        "edges": edges,
    }


def _neighbours_result(data: dict[str, Any],
                       args: argparse.Namespace) -> dict[str, Any]:
    if args.handle not in data["by_id"]:
        raise SystemExit(f"no record named {args.handle}")
    handles = _neighbours(data, args.handle, args.direction)
    incident = [edge for _neighbour, edge
                in _steps(data, args.handle, args.direction)]
    return {
        "id": args.handle, "direction": args.direction,
        "neighbours": [data["by_id"][h] for h in handles if h in data["by_id"]],
        "edges": incident,
    }


def _path_result(data: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    for handle in (args.start, args.end):
        if handle not in data["by_id"]:
            raise SystemExit(f"no record named {handle}")
    handles = _path(data, args.start, args.end, args.direction)
    return {
        "start": args.start, "end": args.end, "direction": args.direction,
        "path": handles,
        "edges": _path_edges(data, handles, args.direction),
    }


def _paths_result(data: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    for handle in (args.start, args.end):
        if handle not in data["by_id"]:
            raise SystemExit(f"no record named {handle}")
    found, truncated = _simple_paths(
        data, args.start, args.end, args.direction, args.max_depth, args.limit)
    return {
        "start": args.start, "end": args.end, "direction": args.direction,
        "max_depth": args.max_depth, "limit": args.limit,
        "total": len(found), "paths": found,
        "truncated": truncated,
    }


def _search(data: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    term = args.term.casefold()
    matches: list[dict[str, Any]] = []
    if term:
        for row in data["records"]:
            if args.kind and row.get("kind") != args.kind:
                continue
            if term in _json(row).casefold():
                matches.append({"group": "records", "item": row})
        for edge in data["edges"]:
            if term in _json(edge).casefold():
                matches.append({"group": "edges", "item": edge})
        for handle, events in data["history"].items():
            if term in _json(events).casefold():
                matches.append({"group": "history", "id": handle, "item": events})
        for handle, points in data["series"].items():
            if term in _json(points).casefold():
                matches.append({"group": "series", "id": handle, "item": points})
    page = _page(matches, args.offset, args.limit, args.all)
    return {"term": args.term, **page}


def _check(root: Path, data: dict[str, Any]) -> dict[str, Any]:
    manifest = data["manifest"]
    problems: list[str] = []
    for name, expected in manifest["files"].items():
        path = root / name
        if not path.exists():
            problems.append(f"missing {name}")
        elif _sha(path) != expected:
            problems.append(f"checksum mismatch: {name}")
    counts = {
        "records": len(data["records"]),
        "edges": len(data["edges"]),
        "history_records": len(data["history"]),
        "history_events": sum(len(v) for v in data["history"].values()),
        "series_records": len(data["series"]),
        "series_points": sum(len(v) for v in data["series"].values()),
    }
    for name, actual in counts.items():
        if actual != manifest["counts"][name]:
            problems.append(
                f"{name}: manifest says {manifest['counts'][name]}, found {actual}")
    if manifest.get("format") != FORMAT:
        problems.append(f"format: manifest says {manifest.get('format')}, "
                        f"tool expects {FORMAT}")
    per_kind = Counter(str(row.get("kind")) for row in data["records"])
    for name, expected in manifest["counts"].get("per_kind", {}).items():
        if per_kind.get(name, 0) != expected:
            problems.append(f"{name}: manifest says {expected}, "
                            f"found {per_kind.get(name, 0)}")
    if len(data["by_id"]) != len(data["records"]):
        problems.append("record handles are not unique")
    for row in data["records"]:
        if not row.get("id") or not row.get("kind"):
            problems.append(f"record is missing id or kind: {row!r}")
            break
    for edge in data["edges"]:
        if not all(edge.get(field) for field in ("from_id", "to_id", "edge_kind")):
            problems.append(f"edge is missing a required field: {edge!r}")
            break
    return {"ok": not problems, "digest": manifest["digest"], "problems": problems}


def main(argv: Sequence[str] | None = None) -> int:
    root = Path(__file__).resolve().parent
    parser = _parser(root)
    args = parser.parse_args(argv)
    try:
        data = _load(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if args.command != "check":
            raise
        digest = ""
        try:
            digest = str(json.loads(
                (root / "manifest.json").read_text(encoding="utf-8")
            ).get("digest", ""))
        except (OSError, ValueError, AttributeError):
            pass
        result = {"ok": False, "digest": digest,
                  "problems": [f"could not load snapshot: {exc}"]}
    else:
        result = args.handler(args, data)
    if isinstance(result, str):
        print(result)
    else:
        print(_json(result))
    failed = isinstance(result, dict) and result.get("ok") is False
    if args.command in ("clusters", "cluster") and isinstance(result, dict):
        failed = failed or not result.get("complete", True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
