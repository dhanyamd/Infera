"""Tests for the lab CLI runner (__main__)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch


from lab import __main__ as lab_main


def test_parse_args_defaults() -> None:
    args = lab_main.parse_args([])
    assert args.rounds == 3
    assert args.turns == 24
    assert args.cli == "claude"
    assert args.autonomy == "sandboxed"
    assert args.graph == ""
    assert args.task == ""


def test_parse_args_custom() -> None:
    args = lab_main.parse_args([
        "--graph", "test.json",
        "--rounds", "5",
        "--turns", "10",
        "--cli", "gemini",
        "--task", "Investigate variance",
        "--autonomy", "ask",
    ])
    assert args.graph == "test.json"
    assert args.rounds == 5
    assert args.turns == 10
    assert args.cli == "gemini"
    assert args.task == "Investigate variance"
    assert args.autonomy == "ask"


def test_build_snapshot_from_file(tmp_path: Path) -> None:
    fake_graph = tmp_path / "fake_graph.json"
    fake_graph.write_text('{"records": [], "edges": []}')
    args = lab_main.parse_args(["--graph", str(fake_graph)])
    with patch("lab.reader.read_file") as mock_read_file:
        mock_read_file.return_value = "MOCK_KNOWLEDGE"
        snapshot = lab_main.build_snapshot(args)
        result = snapshot()
        assert result == "MOCK_KNOWLEDGE"
        mock_read_file.assert_called_once_with(fake_graph.resolve())
