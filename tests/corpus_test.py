from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from types import SimpleNamespace

from lab import corpus


class _Legend:
    def model_dump(self, *, mode: str) -> dict:
        return {"direction": "child to parent"}


def _knowledge(records: int = 4, edges: int = 4) -> SimpleNamespace:
    rows = [{"kind": "Belief", "id": f"Belief#{i}", "claim": f"claim {i}"}
            for i in range(1, records + 1)]
    links = [{"from_id": f"Belief#{i}", "to_id": f"Belief#{i + 1}",
              "edge_kind": "proves", "valence": 0.5}
             for i in range(1, min(edges, records - 1) + 1)]
    seen = {(link["from_id"], link["to_id"]) for link in links}
    candidate = 1
    while len(links) < edges:
        start = (candidate * 37) % records + 1
        end = (candidate * 91) % records + 1
        candidate += 1
        pair = (f"Belief#{start}", f"Belief#{end}")
        if start == end or pair in seen:
            continue
        seen.add(pair)
        links.append({"from_id": pair[0], "to_id": pair[1],
                      "edge_kind": "proves", "valence": 0.5})
    return SimpleNamespace(
        records=rows, edges=links, history={}, series={}, legend=_Legend(),
        source="fixture", at="2026-11-27T00:00:00Z", narrowed=[], scoped="",
        truncated=[], withheld_sessions=0)


def _family_knowledge() -> SimpleNamespace:
    rows = [
        {"kind": "Issue", "id": "Issue#1",
         "created": "2026-01-01T00:00:00.000001Z"},
        {"kind": "Issue", "id": "Issue#2",
         "created": "2026-01-01T00:00:00.000002Z"},
        {"kind": "Issue", "id": "Issue#3",
         "created": "2026-01-02T00:00:00Z"},
        {"kind": "Issue", "id": "Issue#4",
         "created": "2026-01-05T00:00:00Z"},
        {"kind": "Issue", "id": "Issue#9",
         "created": "2026-01-07T00:00:00Z"},
        {"kind": "Issue", "id": "Issue#10",
         "created": "2026-01-08T00:00:00Z"},
        {"kind": "Issue", "id": "Issue#11",
         "created": "2026-01-09T00:00:00Z"},
        {"kind": "Issue", "id": "Issue#12",
         "created": "2026-01-10T00:00:00Z"},
        {"kind": "Issue", "id": "Issue#13",
         "created": "2026-01-06T00:00:00Z"},
        {"kind": "Belief", "id": "Belief#6",
         "created": "2026-01-03T00:00:00Z"},
        {"kind": "Belief", "id": "Belief#7",
         "created": "2026-01-04T00:00:00Z"},
        {"kind": "Belief", "id": "Belief#8",
         "created": "2026-01-11T00:00:00Z"},
    ]
    edges = [
        {"from_id": "Issue#3", "to_id": "Issue#1", "edge_kind": "narrows"},
        {"from_id": "Issue#4", "to_id": "Issue#2", "edge_kind": "narrows"},
        {"from_id": "Belief#6", "to_id": "Issue#3",
         "edge_kind": "produced_by"},
        {"from_id": "Belief#6", "to_id": "Issue#4",
         "edge_kind": "produced_by"},
        {"from_id": "Belief#7", "to_id": "Issue#3",
         "edge_kind": "produced_by"},
        {"from_id": "Issue#13", "to_id": "Issue#4",
         "edge_kind": "narrows"},
        {"from_id": "Belief#7", "to_id": "Issue#13",
         "edge_kind": "produced_by"},
        {"from_id": "Issue#13", "to_id": "Issue#1",
         "edge_kind": "produced_by"},
        {"from_id": "Issue#13", "to_id": "Issue#1",
         "edge_kind": "requires"},
        {"from_id": "Issue#11", "to_id": "Issue#1",
         "edge_kind": "requires"},
        {"from_id": "Issue#9", "to_id": "Issue#10", "edge_kind": "narrows"},
        {"from_id": "Issue#10", "to_id": "Issue#9", "edge_kind": "narrows"},
        {"from_id": "Belief#8", "to_id": "Issue#1",
         "edge_kind": "proves"},
        {"from_id": "Missing#1", "to_id": "Issue#1",
         "edge_kind": "narrows"},
    ]
    return SimpleNamespace(
        records=rows, edges=edges, history={}, series={}, legend=_Legend(),
        source="fixture", at="2026-11-27T00:00:00Z", narrowed=[], scoped="",
        truncated=[], withheld_sessions=0)


def test_families_match_the_ui_root_semantics(tmp_path) -> None:
    data = corpus._load(corpus.materialize(_family_knowledge(), tmp_path))
    families = corpus._families(data)
    groups = {group["key"]: group for group in families["groups"]}

    assert list(groups) == ["Issue#2", "Issue#1", "unrooted"]
    assert groups["Issue#1"]["members"] == [
        "Issue#1", "Issue#3", "Belief#6", "Belief#7"]
    assert groups["Issue#2"]["members"] == [
        "Issue#2", "Issue#4", "Belief#6", "Issue#13", "Belief#7"]
    assert groups["Issue#1"]["kinds"] == {"Issue": 2, "Belief": 2}
    assert groups["Issue#2"]["kinds"] == {"Issue": 3, "Belief": 2}
    assert groups["Issue#2"]["newest"] == "2026-01-06T00:00:00Z"

    assert families["under"]["Belief#6"] == ["Issue#2", "Issue#1"]
    assert families["home"]["Belief#6"] == "Issue#2"
    assert families["under"]["Belief#7"] == ["Issue#1", "Issue#2"]
    assert families["home"]["Belief#7"] == "Issue#1"
    assert families["under"]["Issue#13"] == ["Issue#2"]
    assert groups["unrooted"]["members"] == [
        "Belief#8", "Issue#10", "Issue#11", "Issue#12", "Issue#9"]
    assert families["home"]["Issue#9"] == "unrooted"
    assert "membership is not evidence" in families["purpose"]


def test_family_ordering_preserves_microseconds(tmp_path) -> None:
    knowledge = _family_knowledge()
    knowledge.records = [row for row in knowledge.records
                         if row["id"] in ("Issue#1", "Issue#2", "Belief#6")]
    knowledge.edges = [
        {"from_id": "Belief#6", "to_id": "Issue#1",
         "edge_kind": "produced_by"},
        {"from_id": "Belief#6", "to_id": "Issue#2",
         "edge_kind": "produced_by"},
    ]
    data = corpus._load(corpus.materialize(knowledge, tmp_path))
    families = corpus._families(data)
    assert [group["key"] for group in families["groups"]] == [
        "Issue#2", "Issue#1"]
    assert families["home"]["Belief#6"] == "Issue#2"


def test_snapshot_preserves_every_row_and_repairs_corruption(tmp_path) -> None:
    knowledge = _knowledge(records=5151, edges=7722)
    root = corpus.materialize(knowledge, tmp_path)
    assert corpus._check(root, corpus._load(root))["ok"]
    counts = json.loads((root / "manifest.json").read_text())["counts"]
    assert counts["records"] == 5151
    assert counts["edges"] == 7722

    (root / "records.jsonl").write_text("corrupt\n")
    assert corpus.materialize(knowledge, tmp_path) == root
    assert corpus._check(root, corpus._load(root))["ok"]


def test_snapshot_has_no_markdown_guide(tmp_path) -> None:
    root = corpus.materialize(_knowledge(), tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())

    assert not list(root.glob("*.md"))
    assert "reading.md" not in manifest["files"]
    assert "orientation_files" not in manifest

    refused = subprocess.run(
        [sys.executable, str(root / "graph.py"), "guide"],
        capture_output=True, text=True)
    assert refused.returncode != 0


def test_bfs_dfs_and_bounded_backtracking(tmp_path) -> None:
    knowledge = _knowledge(records=5, edges=0)
    knowledge.edges = [
        {"from_id": "Belief#1", "to_id": "Belief#2", "edge_kind": "proves"},
        {"from_id": "Belief#1", "to_id": "Belief#3", "edge_kind": "proves"},
        {"from_id": "Belief#2", "to_id": "Belief#4", "edge_kind": "proves"},
        {"from_id": "Belief#3", "to_id": "Belief#4", "edge_kind": "proves"},
        {"from_id": "Belief#1", "to_id": "Belief#4", "edge_kind": "proves"},
    ]
    data = corpus._load(corpus.materialize(knowledge, tmp_path))
    bfs, _ = corpus._traverse(data, "Belief#1", 2, "out", "bfs")
    dfs, _ = corpus._traverse(data, "Belief#1", 2, "out", "dfs")
    assert bfs == ["Belief#1", "Belief#2", "Belief#3", "Belief#4"]
    assert dfs == ["Belief#1", "Belief#2", "Belief#4", "Belief#3"]

    found, truncated = corpus._simple_paths(
        data, "Belief#1", "Belief#4", "out", 2, 2)
    assert len(found) == 2 and truncated
    assert all(path["path"][0] == "Belief#1" and
               path["path"][-1] == "Belief#4" for path in found)


def test_undirected_path_reports_the_stored_edge(tmp_path) -> None:
    knowledge = _knowledge(records=2, edges=0)
    knowledge.edges = [{"from_id": "Belief#2", "to_id": "Belief#1",
                        "edge_kind": "proves", "valence": -0.5}]
    data = corpus._load(corpus.materialize(knowledge, tmp_path))
    path = corpus._path(data, "Belief#1", "Belief#2", "both")
    assert path == ["Belief#1", "Belief#2"]
    assert corpus._path_edges(data, path, "both") == knowledge.edges


def test_pages_use_one_key_for_records_edges_and_search() -> None:
    page = corpus._page([{"id": "Belief#1"}], 0, 10, False)
    assert page["items"] == [{"id": "Belief#1"}]
    assert "records" not in page


def test_neighbours_only_returns_edges_in_the_requested_direction(tmp_path) -> None:
    knowledge = _knowledge(records=3, edges=0)
    knowledge.edges = [
        {"from_id": "Belief#2", "to_id": "Belief#1", "edge_kind": "proves"},
        {"from_id": "Belief#1", "to_id": "Belief#3", "edge_kind": "proves"},
    ]
    data = corpus._load(corpus.materialize(knowledge, tmp_path))
    outgoing = corpus._neighbours_result(
        data, Namespace(handle="Belief#1", direction="out"))
    incoming = corpus._neighbours_result(
        data, Namespace(handle="Belief#1", direction="in"))
    assert outgoing["edges"] == [knowledge.edges[1]]
    assert incoming["edges"] == [knowledge.edges[0]]


def test_snapshot_cli_traverses_and_reports_malformed_json(tmp_path) -> None:
    knowledge = _knowledge(records=4, edges=3)
    root = corpus.materialize(knowledge, tmp_path)
    tool = str(root / "graph.py")

    walked = subprocess.run(
        [sys.executable, tool, "walk", "Belief#1", "--depth", "3",
         "--direction", "out", "--order", "dfs"],
        check=True, capture_output=True, text=True)
    assert [row["id"] for row in json.loads(walked.stdout)["records"]] == [
        "Belief#1", "Belief#2", "Belief#3", "Belief#4"]

    paths = subprocess.run(
        [sys.executable, tool, "paths", "Belief#1", "Belief#4",
         "--direction", "out", "--max-depth", "3"],
        check=True, capture_output=True, text=True)
    assert json.loads(paths.stdout)["total"] == 1

    families = subprocess.run(
        [sys.executable, tool, "families"],
        check=True, capture_output=True, text=True)
    family_result = json.loads(families.stdout)
    assert family_result["groups"][-1]["key"] == "unrooted"
    assert family_result["groups"][-1]["members"] == [
        "Belief#1", "Belief#2", "Belief#3", "Belief#4"]

    (root / "records.jsonl").write_text("not json\n")
    broken = subprocess.run(
        [sys.executable, tool, "check"], capture_output=True, text=True)
    assert broken.returncode == 1
    result = json.loads(broken.stdout)
    assert not result["ok"]
    assert any("could not load snapshot" in problem
               for problem in result["problems"])


def _runtime_graph(records, edges, **over):
    values = dict(history={}, series={}, source="fixture",
                  at="2026-11-27T00:00:00Z", narrowed=(), scoped="",
                  truncated=())
    values.update(over)
    return SimpleNamespace(records=records, edges=edges, **values)


def test_runtime_clusters_are_derived_components_with_full_bfs_and_dfs() -> None:
    graph = _runtime_graph(
        [{"id": handle, "kind": "Alpha", "body": f"body {handle}"}
         for handle in ("node-a", "node-b", "node-c", "node-d", "node-x")],
        [{"from_id": "node-a", "to_id": "node-b", "edge_kind": "depends"},
         {"from_id": "node-a", "to_id": "node-c", "edge_kind": "depends"},
         {"from_id": "node-b", "to_id": "node-d", "edge_kind": "depends"}])
    reading = corpus.read_clusters(graph)

    assert reading["complete"] and reading["parallel"]
    assert reading["coverage"]["clusters"] == 2
    assert [view["key"] for view in reading["clusters"]] == ["node-a", "node-x"]
    assert all(view["complete"] and view["flow_complete"]
               for view in reading["clusters"])

    dfs = corpus.read_cluster(graph, "component:node-a", "dfs")
    bfs = corpus.read_cluster(graph, "component:node-a", "bfs")
    assert dfs["dfs"] == ["node-a", "node-b", "node-d", "node-c"]
    assert bfs["bfs"] == ["node-a", "node-b", "node-c", "node-d"]
    assert dfs["edges"] == graph.edges
    assert dfs["flow"] == dfs["dfs"]
    assert dfs["flow_edges"] == graph.edges
    assert dfs["flow_direction"] == "both"


def test_runtime_families_keep_boundaries_and_split_rootless_components() -> None:
    graph = _family_knowledge()
    graph.edges = [edge for edge in graph.edges
                   if edge["from_id"] != "Missing#1"]
    reading = corpus.read_clusters(graph)
    groups = {group["key"]: group for group in reading["clusters"]}

    assert reading["complete"]
    assert reading["coverage"]["rootless_records"] == 5
    assert "unrooted" not in groups
    assert groups["Issue#1"]["root"] == "Issue#1"
    assert groups["Issue#10"]["root"] is None
    assert groups["Issue#10"]["size"] == 2
    rootless = corpus.read_cluster(graph, "family:Issue#10")
    assert {row["id"] for row in rootless["records"]} == {"Issue#9", "Issue#10"}

    detail = corpus.read_cluster(graph, "family:Issue#1")
    assert detail["complete"] and detail["flow_complete"]
    assert detail["flow_direction"] == "in"
    assert detail["flow"][0] == "Issue#1"
    assert detail["boundary_edges"]
    assert all(edge in graph.edges for edge in detail["edges"])
    assert all(edge in graph.edges for edge in detail["boundary_edges"])


def test_runtime_completeness_fails_closed_on_bad_inputs_and_scoped_boundaries() -> None:
    row = {"id": "a", "kind": "Alpha"}
    duplicate = _runtime_graph([row, dict(row)], [])
    dangling = _runtime_graph([row], [
        {"from_id": "a", "to_id": "outside", "edge_kind": "depends"}])
    truncated = _runtime_graph([row], [], truncated=("body",))
    scoped = _runtime_graph([row], [
        {"from_id": "a", "to_id": "outside", "edge_kind": "depends",
         "peer_outside_read": True}], scoped="one record")

    assert corpus.read_clusters(duplicate)["coverage"]["duplicate_records"] == 1
    assert not corpus.read_clusters(duplicate)["complete"]
    assert corpus.read_clusters(dangling)["coverage"]["unresolved_edges"] == 1
    assert not corpus.read_clusters(dangling)["complete"]
    assert corpus.read_clusters(truncated)["coverage"]["source_truncated"]
    assert not corpus.read_clusters(truncated)["complete"]
    assert corpus.read_clusters(scoped)["complete"]
    assert corpus.read_clusters(scoped)["coverage"]["boundary_edges"] == 1


def test_runtime_cluster_traversals_actually_overlap(monkeypatch) -> None:
    import threading

    graph = _runtime_graph(
        [{"id": handle, "kind": "Alpha"} for handle in ("a", "b")], [])
    original = corpus._cluster_view
    barrier = threading.Barrier(2)

    def concurrent(*args, **kwargs):
        barrier.wait(timeout=2)
        return original(*args, **kwargs)

    monkeypatch.setattr(corpus, "_cluster_view", concurrent)
    reading = corpus.read_clusters(graph)
    assert reading["parallel"] and reading["workers"] == 2
    assert reading["complete"]


def test_runtime_cli_returns_cluster_content_and_fails_on_incomplete_coverage(
        tmp_path) -> None:
    graph = _knowledge(records=3, edges=2)
    root = corpus.materialize(graph, tmp_path)
    tool = str(root / "graph.py")

    reading = subprocess.run(
        [sys.executable, tool, "clusters", "--order", "dfs"],
        check=True, capture_output=True, text=True)
    assert json.loads(reading.stdout)["complete"]

    detail = subprocess.run(
        [sys.executable, tool, "cluster", "component:Belief#1"],
        check=True, capture_output=True, text=True)
    assert len(json.loads(detail.stdout)["records"]) == 3

    with (root / "records.jsonl").open("a") as stream:
        stream.write(json.dumps(graph.records[0]) + "\n")
    broken = subprocess.run(
        [sys.executable, tool, "clusters"], capture_output=True, text=True)
    assert broken.returncode == 1
    assert json.loads(broken.stdout)["coverage"]["duplicate_records"] == 1


def test_runtime_cli_honours_snapshot_truncation(tmp_path) -> None:
    graph = _knowledge(records=2, edges=1)
    graph.truncated = ("description",)
    root = corpus.materialize(graph, tmp_path)
    result = subprocess.run(
        [sys.executable, str(root / "graph.py"), "clusters"],
        capture_output=True, text=True)
    assert result.returncode == 1
    assert json.loads(result.stdout)["coverage"]["source_truncated"]


def test_runtime_cli_clusters_summary_and_limit(tmp_path) -> None:
    graph = _knowledge(records=4, edges=2)
    root = corpus.materialize(graph, tmp_path)
    res = subprocess.run(
        [sys.executable, str(root / "graph.py"), "clusters",
         "--summary", "--limit", "1", "--order", "dfs"],
        check=True, capture_output=True, text=True)
    payload = json.loads(res.stdout)
    assert payload["complete"]
    assert payload["total_clusters"] == 2
    assert len(payload["clusters"]) == 1
    view = payload["clusters"][0]
    assert "preview_records" not in view and "shared" not in view
    brief = subprocess.run(
        [sys.executable, str(root / "graph.py"), "clusters",
         "--brief", "--order", "dfs"],
        check=True, capture_output=True, text=True)
    assert "COMPLETE=True" in brief.stdout and "clusters=2" in brief.stdout

    first_key = f"{view['partition']}:{view['key']}"
    cbrief = subprocess.run(
        [sys.executable, str(root / "graph.py"), "cluster", first_key,
         "--brief", "--order", "dfs"],
        check=True, capture_output=True, text=True)
    assert f"CLUSTER {first_key}" in cbrief.stdout
    assert "RECORDS (" in cbrief.stdout and "BOUNDARY EDGES (" in cbrief.stdout


def test_runtime_cli_clusters_brief_lists_islands_first(tmp_path) -> None:
    from lab.reader import Knowledge, LEGEND

    graph = Knowledge(
        records=[
            {"id": "Issue#1", "kind": "Issue", "status": "active", "title": "Root A"},
            {"id": "Belief#1", "kind": "Belief", "status": "active", "title": "Child A"},
        ],
        edges=[
            {"from_id": "Belief#1", "to_id": "Issue#1", "edge_kind": "produced_by", "valence": 0.0},
        ],
        source="fixture",
        at="2026-11-27T00:00:00Z",
        per_kind={"Issue": 1, "Belief": 1},
        legend=LEGEND,
    )
    root = corpus.materialize(graph, tmp_path)
    brief = subprocess.run(
        [sys.executable, str(root / "graph.py"), "clusters", "--brief", "--order", "dfs"],
        check=True, capture_output=True, text=True)
    body_lines = [ln for ln in brief.stdout.splitlines()[1:] if ln.strip()]
    assert body_lines[0].startswith("island:")


def test_runtime_cli_rejects_bulk_records_and_edges(tmp_path) -> None:
    graph = _knowledge(records=2, edges=1)
    root = corpus.materialize(graph, tmp_path)
    for subcmd in ("records", "edges"):
        res = subprocess.run(
            [sys.executable, str(root / "graph.py"), subcmd],
            capture_output=True, text=True)
        assert res.returncode != 0


def test_cluster_reading_uses_stratified_interleaving_across_sizes() -> None:
    specs = [("compact1", 1), ("compact2", 2), ("med1", 3), ("med2", 4),
             ("large1", 5), ("large2", 6)]
    records, edges = [], []
    for prefix, size in specs:
        ids = [f"{prefix}-{i}" for i in range(size)]
        records.extend({"id": node_id, "kind": "Alpha", "body": node_id}
                       for node_id in ids)
        edges.extend({"from_id": ids[i], "to_id": ids[i + 1], "edge_kind": "depends"}
                     for i in range(size - 1))

    reading = corpus.read_clusters(_runtime_graph(records, edges))
    assert reading["complete"]
    assert len(reading["clusters"]) == len(specs)
    top_three_sizes = [view["size"] for view in reading["clusters"][:3]]
    assert any(size >= 5 for size in top_three_sizes)
    assert any(3 <= size <= 4 for size in top_three_sizes)
    assert any(size <= 2 for size in top_three_sizes)
