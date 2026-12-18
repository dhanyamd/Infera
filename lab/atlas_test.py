"""The graph view, and the guards that keep it reading the schema.

Two kinds of test here. The first kind holds this module to the same rule
`reader.py` is held to: it may not name the graph's vocabulary, because a
renderer that names half the relations stops reading them and the next
relation the schema adds is invisible to every brief depending on it.

The second kind is regression cover for defects that only a CONCURRENT round
reaches — a shared lazy index published before it was built, and a cache keyed
on a memory address. Neither fails in a sequential test run, and both corrupt
real work.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lab import atlas
from lab.reader import EDGE_POLICIES, KIND_TO_CLASS, LEGEND, Knowledge


def _graph() -> Knowledge:
    """A few records joined by whatever relations the schema actually has.

    Built from the legend rather than from typed-in relation names, so this
    fixture cannot be the thing that reintroduces a hardcoded vocabulary into
    the tests that exist to forbid one.
    """
    kinds = sorted({r.kind for r in LEGEND.relations})
    relation = kinds[0] if kinds else ""
    records = [
        {"id": f"r{n}", "kind": "Issue", "seq": n, "title": f"record {n}",
         "description": f"what record {n} says", "status": "active"}
        for n in range(1, 6)
    ]
    edges = [
        {"from_id": f"r{n + 1}", "to_id": f"r{n}", "edge_kind": relation,
         "note": "", "valence": None}
        for n in range(1, 5)
    ]
    return Knowledge(records=records, edges=edges, source="fixture",
                     at="2026-11-28T00:00:00Z",
                     per_kind={"Issue": len(records)}, legend=LEGEND)


# ═════════════════════ THE VOCABULARY IS READ, NOT REMEMBERED


def test_this_module_names_no_relation_and_no_kind() -> None:
    """The same guard `reader.py` carries, for the same reason.

    Scanned as identifiers and string constants in the module's own
    executable body rather than as raw text, because a text scan finds the
    module's own prose — which is a mistake made four separate times in the
    reader before it stopped being made.

    `atlas.py` derives every structural role from the schema's published
    attributes: which way a relation cascades, how wide its endpoint group
    is, whether it carries signed weight. That derivation is what lets this
    render a graph belonging to somebody else, about something nobody here
    anticipated.
    """
    tree = ast.parse(Path(atlas.__file__).read_text())
    vocabulary = (set(EDGE_POLICIES)
                  | {p.forward_label for p in EDGE_POLICIES.values()}
                  | {p.inverse_label for p in EDGE_POLICIES.values()}
                  | set(KIND_TO_CLASS))
    # The edge's own columns are structure, not vocabulary: they are what
    # makes an edge an edge.
    allowed = {"note", "valence", "labels", "priority"}
    offenders = []
    for top in tree.body:
        for node in ast.walk(top):
            found = None
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                found = node.value
            elif isinstance(node, ast.Attribute):
                found = node.attr
            elif isinstance(node, ast.Name):
                found = node.id
            if found in vocabulary and found not in allowed:
                offenders.append(f"{getattr(top, 'name', '<module>')}: {found}")
    assert not offenders, (
        "the atlas names part of the graph's vocabulary instead of reading "
        f"it: {sorted(set(offenders))[:6]}")


def test_the_structural_roles_are_each_resolved_to_exactly_one_relation(
) -> None:
    """The derivation has to actually discriminate, not merely run.

    A rule that matched two relations as the hierarchy, or none, would render
    a different graph than the one the corpus holds — and it would do it
    quietly. So the test is that each role resolves, and that the roles are
    disjoint.
    """
    roles = atlas.Roles()

    assert len(roles.hierarchy) == 1, (
        f"the hierarchy must resolve to exactly one relation, got "
        f"{roles.hierarchy}")
    assert len(roles.provenance) == 1, (
        f"provenance must resolve to exactly one relation, got "
        f"{roles.provenance}")
    assert roles.evidence, "no relation was found to carry signed weight"
    assert not (set(roles.hierarchy) & set(roles.provenance))
    assert not (set(roles.evidence) & set(roles.tree)), (
        "an evidence relation drawn as nesting would hide the sign of the "
        "evidence, which is the one thing the reader must not lose")
    assert roles.root_group, "no endpoint group was found for family roots"


# ═════════════════════ WHAT ONLY A CONCURRENT ROUND BREAKS


def test_the_shared_index_is_safe_to_build_from_several_threads() -> None:
    """A round runs its independent agents in parallel over one read.

    `Knowledge._index` is lazy, and the attribute its guard tests used to be
    assigned FIRST — before the adjacency maps existed. So a second thread
    could see the guard satisfied, conclude the index was ready, and die on
    an attribute that had not been created yet. An `AttributeError` out of the
    middle of a paid agent turn, on a schedule nobody can reproduce.

    Driven hard and from many threads, because the window is narrow; the
    point is that there is no window at all.
    """
    know = _graph()
    handles = [str(r["id"]) for r in know.records]

    def hammer(_n: int) -> int:
        return sum(len(know.out_of(h)) + len(know.into(h))
                   + bool(know.record(h)) for h in handles)

    with ThreadPoolExecutor(max_workers=16) as pool:
        seen = list(pool.map(hammer, range(200)))

    assert len(set(seen)) == 1, (
        "concurrent readers disagreed about the same immutable graph, so the "
        f"index was observed half-built: {sorted(set(seen))[:4]}")


def test_a_reads_identity_comes_from_its_content() -> None:
    """Caches key on this, and `id()` would have been wrong.

    CPython reuses an address as soon as the object at it is collected, and a
    round now builds a scoped read per front per wave — short-lived
    allocations, which is exactly the pattern that makes reuse ordinary. A
    collision serves one front's cached work to another as its own.

    So identity is a digest of content: equal for two reads of the same
    graph, which is what makes a cache useful, and never equal for two
    different reads, which is what makes it safe.
    """
    know = _graph()
    handles = [str(r["id"]) for r in know.records]

    assert know.fingerprint() == know.fingerprint(), "not stable"

    part = know.within(handles[:1], "one record")
    assert part.fingerprint() != know.fingerprint(), (
        "a narrowed read and the whole corpus are different inputs and must "
        "not share a cache key")
    assert part.fingerprint() == know.within(
        handles[:1], "one record").fingerprint(), (
        "two equal reads must key the same or the cache never hits")


def test_a_scoped_read_keeps_the_complete_corpus_reachable(tmp_path) -> None:
    """Scoping narrows the RENDER and never the agent's reach.

    `corpus_instructions()` returns nothing at all when no corpus path is
    set, so a scoped read that did not carry one handed its agent a region
    with no traversal commands — no families, no walk, no path, no history.
    The agents that most need to traverse deeply are precisely the per-front
    ones, and they were the only ones silently denied the tool for it.
    Nothing failed; the commands were absent, and an agent cannot ask for a
    tool it was never told about.
    """
    know = _graph()
    know.materialize(tmp_path)
    handles = [str(r["id"]) for r in know.records]

    part = know.within(handles[:1], "one record")

    assert part.corpus_path == know.corpus_path, (
        "the materialised corpus is the whole graph and stays authoritative; "
        "that is what makes a narrow render safe to hand out")
    assert part.corpus_instructions(), (
        "a scoped agent with no traversal commands cannot resolve any handle "
        "its own render shows it")
    assert part.scoped, (
        "a read that does not say what it excluded will have its exclusions "
        "reported back as gaps in the field")
