"""The promises the sandbox makes, held to.

Every test here corresponds to a sentence in `sandbox.py`'s own docstring.
That is deliberate: the module argues at length for why it is shaped the way
it is, and the partial-output argument turned out to be false in practice for
a reason three lines from where it was written. A design argument nothing
checks is a design intention.
"""

from __future__ import annotations

import tempfile

from lab.sandbox import Sandbox


def _box() -> Sandbox:
    return Sandbox(image="", root=tempfile.mkdtemp())


def test_a_killed_run_still_returns_what_it_printed() -> None:
    """The module's headline claim, which did not hold.

    `sandbox.py` argues against a blocking `subprocess.run(..., timeout=N)`
    on the grounds that it "throws away the work" — that an experiment which
    printed nine useful rows and hung on the tenth should not yield nothing,
    because a long experiment's partial result is frequently the finding.

    It yielded nothing. `stdout=PIPE` means the child's stdout is not a
    terminal, so Python block-buffers at around 8KB, and the kill is SIGKILL
    which gives no opportunity to flush. Everything printed before the hang
    died in the child's buffer.

    This is the regression test for that, and it is written against the
    OBSERVABLE promise rather than against the fix, so it keeps holding
    however the flushing is arranged later.
    """
    run = _box().exec(
        "print('row 1')\nprint('row 2')\nimport time; time.sleep(30)",
        name="partial", seconds=2)

    assert run.killed, "a 30s sleep under a 2s budget must be killed"
    report = run.report()
    assert "row 1" in report and "row 2" in report, (
        "a killed run returned none of what it printed, so an experiment "
        "that produced real rows and then hung reports as having produced "
        "nothing — which is the exact failure this module exists to avoid")


def test_a_crash_is_reported_rather_than_raised() -> None:
    """An experiment that dies must not take the round with it.

    The agent's code is the least trustworthy thing in the system and it is
    the thing most likely to fail. A failure is a fact about the experiment
    and the round is entitled to read it, so it comes back as a `Run` with a
    non-zero exit and the traceback in the output.
    """
    run = _box().exec("x = 1 / 0", name="boom")

    assert run.exit_code != 0
    assert not run.killed, (
        "this failed on its own rather than being killed, and the two call "
        "for different readings — one is a bug and the other is a budget")
    assert "ZeroDivisionError" in run.report(), (
        "the traceback is what lets the agent diagnose its own failure; "
        "an exit code alone sends it guessing")


def test_a_hard_exit_does_not_escape_the_sandbox() -> None:
    """`os._exit` skips every cleanup path there is, and must still be contained."""
    run = _box().exec("import os; os._exit(9)", name="hard")

    assert run.exit_code == 9
    assert not run.killed


def test_the_budget_is_reported_as_the_reason() -> None:
    """A run that exceeded its budget and one that failed are different facts.

    Conflating them is how a round concludes an approach cannot work when
    what actually happened was that it needed more wall-clock, and asking for
    a bigger budget while being wrong about which of the two it was costs the
    round twice.
    """
    run = _box().exec("import time; time.sleep(30)", name="hang", seconds=2)

    assert run.killed
    assert "KILLED" in run.report() or "killed" in run.report().lower(), (
        "a killed run must say so, since the agent reads this to decide "
        "whether its computation is too slow or does not terminate")


def test_the_degraded_mode_admits_what_it_is() -> None:
    """With no image there is no container, and the agent must be told.

    An agent that believes it is sealed writes code expecting no network and
    reads a success as evidence it was isolated. An agent told plainly that
    nothing is contained can at least report the caveat on whatever it
    concludes.
    """
    described = _box().describe()

    assert "NONE" in described, (
        "an unconfigured sandbox provides no isolation and saying otherwise "
        "would be the one lie the agent cannot check")
    assert "OUT" in described, (
        "the agent cannot use the durable output directory it was never "
        "told about"
    )


def test_large_output_does_not_deadlock_pipe() -> None:
    """Output past the 64KB OS pipe buffer must not stall wait()."""
    run = _box().exec(
        "for i in range(2000):\n    print(f'line {i:04d} ' + 'x' * 80)",
        name="chatty", seconds=5)

    assert run.exit_code == 0
    assert not run.killed
    assert "line 1999" in run.printed

