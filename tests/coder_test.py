from __future__ import annotations

from lab import coder
from lab.tools import Session


class _Knowledge:
    corpus_path = "/tmp/corpus"

    def render(self) -> str:
        return "THE CORPUS"


class _Bench:
    def __init__(self, drafts: list[str]) -> None:
        self.drafts = list(drafts)
        self.calls: list[tuple[str, str]] = []

    def ask(self, role: str, material: str, workdir: str, **kwargs) -> Session:
        self.calls.append((role, material))
        if role == "CODER:draft":
            return Session(role=role, cli="fake", answer=self.drafts.pop(0),
                           cost_usd=0.2, seconds=1.0, turns=1)
        return Session(role=role, cli="fake", answer="built", cost_usd=0.3,
                       seconds=2.0, turns=1,
                       structured={"role": "CODER", "thought": "t", "done": True})


def test_routed_coder_runs_preflight_and_retains_cost_and_output(tmp_path) -> None:
    bench = _Bench(["print('{\"value\": 1}')"])
    session = coder.run(bench, _Knowledge(), str(tmp_path), task="compute Z")
    assert [role for role, _ in bench.calls] == ["CODER:draft", "CODER"]
    assert session.cost_usd == 0.5
    assert session.seconds == 3.0
    assert any(move.kind == "SandboxRun" and '"value": 1' in move.text
               for move in session.moves)
    assert "ALREADY DRAFTED AND RUN" in bench.calls[1][1]
    assert "isolation   NONE" in bench.calls[1][1]


def test_report_repair_reuses_preflight(tmp_path) -> None:
    bench = _Bench(["print('checked')"])
    coder.run(bench, _Knowledge(), str(tmp_path), task="compute Z")
    coder.run(bench, _Knowledge(), str(tmp_path),
              task="compute Z\n\nYOUR PREVIOUS ANSWER WAS REFUSED.\n\nbad report")
    assert [role for role, _ in bench.calls] == [
        "CODER:draft", "CODER", "CODER"]
    assert "ALREADY DRAFTED AND RUN" in bench.calls[2][1]


def test_crashed_preflight_changes_the_instruction(tmp_path) -> None:
    bench = _Bench(["raise ValueError('broken input')"])
    coder.run(bench, _Knowledge(), str(tmp_path), task="compute Z")
    assert "This crashed, so do not reuse this logic" in bench.calls[1][1]
    assert "broken input" in bench.calls[1][1]


def test_missing_preflight_is_not_silent(tmp_path) -> None:
    bench = _Bench([""])
    session = coder.run(bench, _Knowledge(), str(tmp_path), task="compute Z")
    assert "WAS NOT DRAFTED OR RUN" in bench.calls[1][1]
    assert not any(move.kind == "SandboxRun" for move in session.moves)


def test_the_observed_result_gets_one_critic_review_before_integration() -> None:
    """The Coder does not become a review pipeline. One independent reading
    of the executed work is enough; Scientist integration follows clearance."""
    c = coder.CHARTER
    assert "ask the Critic for one independent review" in c
    assert "this front's code and observed result" in c
    assert "the Scientist integrates only what survives" in c


def test_draft_uses_minimal_no_tool_charter_and_skips_simulated_tool_xml(tmp_path) -> None:
    seen_kw: list[dict] = []

    class _RecordingBench:
        thinking = 12000

        def ask(self, role: str, material: str, workdir: str, **kwargs) -> Session:
            seen_kw.append({"role": role, **kwargs})
            if role == "CODER:draft":
                return Session(
                    role=role, cli="fake",
                    answer='<invoke name="Bash"><parameter name="command">ls</parameter></invoke>',
                )
            return Session(
                role=role, cli="fake", answer="built",
                structured={"role": "CODER", "thought": "t", "done": True},
            )

    sess = coder.run(_RecordingBench(), _Knowledge(), str(tmp_path), task="compute Z")
    draft_kw = seen_kw[0]
    assert draft_kw["role"] == "CODER:draft"
    assert draft_kw["tools"] == ""
    assert draft_kw["thinking"] == 1024
    assert "NEVER emit <invoke>" in draft_kw["charter"]
    assert not any(m.kind == "SandboxRun" for m in sess.moves)
