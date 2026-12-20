"""Tests for parallel cluster-by-cluster DFS comprehension."""

from __future__ import annotations

from lab import corpus, explorer, reader, scientist
from lab.tools import Bench, Session


def _two_island_graph():
    records = [
        {"id": "Issue#1", "kind": "Issue", "seq": 1, "title": "Warmup threshold",
         "created": "2026-11-01T00:00:00Z"},
        {"id": "Belief#1", "kind": "Belief", "seq": 1, "title": "Warmup prevents early spikes",
         "judgement": "proven", "confidence": 0.8, "created": "2026-11-01T00:01:00Z"},
        {"id": "Issue#2", "kind": "Issue", "seq": 2, "title": "BF16 precision loss",
         "created": "2026-11-02T00:00:00Z"},
        {"id": "Belief#2", "kind": "Belief", "seq": 2, "title": "BF16 rounding stalls small updates",
         "judgement": "unproven", "confidence": 0.5, "created": "2026-11-02T00:01:00Z"},
    ]
    edges = [
        {"from_id": "Belief#1", "to_id": "Issue#1", "edge_kind": "produced_by"},
        {"from_id": "Belief#2", "to_id": "Issue#2", "edge_kind": "produced_by"},
        {"from_id": "Belief#2", "to_id": "Belief#1", "edge_kind": "proves",
         "valence": -0.8, "note": "Inverts warmup under direct bf16 updates"},
    ]
    for idx in range(1, 30):
        e1 = f"Experiment#{idx}"
        records.append({"id": e1, "kind": "Experiment", "seq": idx,
                        "title": f"Warmup run {idx}", "created": "2026-11-01T00:02:00Z"})
        edges.append({"from_id": e1, "to_id": "Issue#1", "edge_kind": "produced_by"})
        e2 = f"Experiment#{100 + idx}"
        records.append({"id": e2, "kind": "Experiment", "seq": 100 + idx,
                        "title": f"BF16 run {idx}", "created": "2026-11-02T00:02:00Z"})
        edges.append({"from_id": e2, "to_id": "Issue#2", "edge_kind": "produced_by"})
    return reader.Knowledge(
        records=records, edges=edges, source="fixture", at="2026-11-27T00:00:00Z",
        per_kind={"Issue": 2, "Belief": 2, "Experiment": 58}, legend=reader.LEGEND)


def test_plan_batches_covers_every_record_and_every_edge(tmp_path) -> None:
    k = _two_island_graph()
    root = k.materialize(tmp_path)
    data = corpus._load(root)

    partition, batches = explorer.plan_batches(data, budget_chars=120_000)
    assert partition == "island"
    assert sum(b["record_count"] for b in batches) == len(k.records)
    joined = "\n".join(b["text"] for b in batches)
    for h in ("Issue#1", "Belief#1", "Issue#2", "Belief#2"):
        assert h in joined
    assert "CROSS-CLUSTER BOUNDARY EDGES" in joined
    assert "-0.8" in joined
    for e in data["edges"]:
        assert f"{e['from_id']} --{e['edge_kind']}" in joined


def test_plan_batches_splits_oversized_cluster_losslessly(tmp_path) -> None:
    k = _two_island_graph()
    root = k.materialize(tmp_path)
    data = corpus._load(root)

    _, batches = explorer.plan_batches(data, budget_chars=1200)
    assert len(batches) >= 2
    assert sum(b["record_count"] for b in batches) == len(k.records)


def test_cross_cluster_topology_reports_exact_pairs(tmp_path) -> None:
    k = _two_island_graph()
    root = k.materialize(tmp_path)
    data = corpus._load(root)

    summary = explorer.cross_cluster_topology(data)
    assert "GLOBAL CROSS-ISLAND CONNECTIVITY" in summary
    assert "1 cross-island edge(s) across 1 pair(s)" in summary


def test_comprehend_runs_with_same_model_caches_and_injects(tmp_path) -> None:
    k = _two_island_graph()
    k.materialize(tmp_path)
    calls = []

    class _FakeBench(Bench):
        def ask(self, role, prompt, workdir, **kwargs):
            calls.append((role, kwargs.get("model"), kwargs.get("tools")))
            return Session(
                role=role, cli=self.cli, model=kwargs.get("model") or self.model,
                cost_usd=0.05,
                structured={
                    "clusters": [{
                        "cluster": "island:Issue#1",
                        "comprehension": (
                            "Issue#1 -> Belief#1 asserts warmup prevents spikes, "
                            "contested across island:Issue#2 by Belief#2 (-0.8) "
                            "on bf16 weight-update rounding."
                        ),
                    }]
                },
            )

    bench = _FakeBench(cli="claude", model="opus")
    rendered, cost, exhausted, sessions = explorer.comprehend(bench, k, str(tmp_path))
    assert not exhausted
    assert cost == 0.05
    assert len(sessions) == 1
    assert calls == [("CLUSTER_READER", "opus", "")]
    assert "COMPLETE MULTI-CLUSTER KNOWLEDGE FLOW MAP" in rendered
    assert "Belief#2" in rendered

    rendered2, cost2, exhausted2, sessions2 = explorer.comprehend(bench, k, str(tmp_path))
    assert rendered2 == rendered
    assert cost2 == 0.0
    assert not exhausted2 and not sessions2
    assert len(calls) == 1

    k.cluster_map = rendered
    sp = scientist.prompt(k)
    assert "MULTI-CLUSTER KNOWLEDGE FLOW MAP (ALL CLUSTERS TRAVERSED):" in sp
    assert "bf16 weight-update rounding" in sp


def test_comprehend_propagates_quota_exhaustion(tmp_path) -> None:
    k = _two_island_graph()
    k.materialize(tmp_path)

    class _QuotaBench(Bench):
        def ask(self, role, prompt, workdir, **kwargs):
            return Session(
                role=role, cli=self.cli, failed=True,
                exhausted="session limit resets 5:10am",
            )

    bench = _QuotaBench(cli="claude", model="opus")
    rendered, _, exhausted, _ = explorer.comprehend(bench, k, str(tmp_path))
    assert rendered == ""
    assert "5:10am" in exhausted


def test_comprehend_reuses_sibling_cache_across_materialize_timestamps(tmp_path) -> None:
    import json
    from pathlib import Path
    k = _two_island_graph()
    k.materialize(tmp_path)
    first_dir = Path(k.corpus_path)
    (first_dir / "cluster_map.json").write_text(
        json.dumps({"rendered": "CACHED MAP", "batches": 1, "clusters": 2}),
        encoding="utf-8",
    )
    second_dir = first_dir.parent / "different_digest_dir"
    second_dir.mkdir()
    for name in ("records.jsonl", "edges.jsonl", "manifest.json", "legend.json", "history.jsonl", "series.jsonl", "graph.py"):
        (second_dir / name).write_bytes((first_dir / name).read_bytes())
    k.corpus_path = str(second_dir)

    class _NoCallBench(Bench):
        def ask(self, role, prompt, workdir, **kwargs):
            raise AssertionError("should reuse sibling cluster_map.json without calling LLM")

    rendered, cost, exhausted, sessions = explorer.comprehend(_NoCallBench(cli="claude", model="opus"), k, str(tmp_path))
    assert rendered == "CACHED MAP"
    assert cost == 0.0
    assert not exhausted and not sessions
    assert (second_dir / "cluster_map.json").is_file()


def test_comprehend_renders_shared_threads_across_unlinked_clusters(tmp_path) -> None:
    k = _two_island_graph()
    k.materialize(tmp_path)

    class _SharedThreadBench(Bench):
        def ask(self, role, prompt, workdir, **kwargs):
            return Session(
                role=role, cli=self.cli, model=self.model, cost_usd=0.02,
                structured={
                    "clusters": [
                        {"cluster": "island:Issue#1", "comprehension": "Warmup line Issue#1 -> Belief#1."},
                        {"cluster": "island:Issue#2", "comprehension": "BF16 line Issue#2 -> Belief#2."},
                    ],
                    "shared_threads": [
                        "Unlinked gradient/precision threshold parallels across Belief#1 and Belief#2."
                    ],
                },
            )

    rendered, _, exhausted, _ = explorer.comprehend(_SharedThreadBench(cli="claude", model="opus"), k, str(tmp_path))
    assert not exhausted
    assert "UNLINKED KNOWLEDGE FLOWS (INTERNAL & MULTI-CLUSTER):" in rendered
    assert "Unlinked gradient/precision threshold parallels" in rendered
    assert "not the full boundary of knowledge flow" in rendered
