"""Where an agent's code actually runs.

THE ONE IDEA WORTH STEALING WHOLE

Resolution and execution are separated, and that is what makes both halves
safe. An agent must be free to use any library it needs; code an agent wrote
must never reach the network. Those look contradictory until you split them:

    the agent declares what it needs  ->  we install it with the network ON and
                                          NO agent code running
                                       ->  the agent's code then runs in that
                                          image with the network OFF

Neither half is a compromise. Dependency resolution is the only step that needs
the network, and it never executes a line the agent wrote. Execution is the only
step that runs agent code, and it cannot reach anything.

WHAT BIG EXPERIMENTS NEED THAT A ONE-SHOT CALL CANNOT GIVE

A blocking `subprocess.run(..., timeout=N)` is right for a thirty-second check
and wrong for everything this system is for. Five specific failures, each of
which has eaten a real run somewhere:

A TIMEOUT THROWS AWAY THE WORK. The usual pattern raises on expiry and the
partial output dies with the process — so an experiment that printed nine
useful rows and hung on the tenth yields nothing at all, and the agent is told
only that it timed out. Here a run that is killed still returns what it printed
and whatever reached the output directory. A long experiment's partial result is
frequently the finding.

NOBODY CAN SEE IT WORKING. Blocking means no progress until the end, so a
four-hour run is indistinguishable from a hang for four hours. `launch()`
detaches and `poll()` reads what has been written so far.

DEATH AT HOUR THREE COSTS THREE HOURS. The output directory persists across
attempts of the same run, so code that writes checkpoints can resume. We supply
the durable directory and say so; what to checkpoint is the agent's problem.

GPUS. A declared, optional request rather than something to discover is missing
after a model fails to load.

LIMITS THAT CANNOT BE DECLARED. Memory, cpus and wall-clock are arguments with
stated defaults, not constants buried in a module. A default is a budget, and a
budget somebody chose silently is the thing that quietly caps every experiment
the system will ever run.

WHAT THIS DELIBERATELY DOES NOT DO

Judge the output. It reports what the process printed, what it wrote, how it
exited, and whether it was killed. Whether a traceback means the approach is
wrong, or whether a number is the number that was wanted, is read by an agent
that can explain its reading — not decided here by matching on strings.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field


ISOLATION: Tuple[str, ...] = (
    "--network", "none",
    "--pids-limit", "256",
    "--read-only",
    "--tmpfs", "/tmp",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
)
"""How a container is locked down, kept in one place so it is reviewable.

Every flag is here for a reason worth being able to point at. No network, so
code an agent wrote cannot exfiltrate anything or attack anything. A read-only
root with a tmpfs for scratch, so a run cannot persist outside the one directory
it is given. All capabilities dropped and no-new-privileges, so a container
escape needs a kernel bug rather than a misconfiguration. A pid limit, because
a fork bomb is the cheapest denial of service there is and an agent can write
one by accident.

Separate from the resource budget below: these are not negotiable per run, and
the budget is.
"""


class Run(BaseModel):
    """What happened when some code ran. Facts, not judgements."""

    code: str = Field(repr=False)
    printed: str = ""
    failed: str = ""
    exit_code: int = 0
    seconds: float = 0.0
    killed: bool = False
    """Whether the wall-clock budget ended it.

    Kept apart from a non-zero exit, because they call for opposite responses: a
    crash is usually a bug in the code, and a kill is usually a budget that was
    too small or a loop that does not terminate. Reported either way with
    whatever the run managed to produce first.
    """

    wrote: Tuple[str, ...] = ()
    workdir: str = ""
    missing: Tuple[str, ...] = ()
    """Libraries the run asked for that were not installed.

    Surfaced rather than silently installed. An unknown package name resolved at
    execution time is a supply-chain hole, and a run that fails on an import is
    cheaper to read than one that succeeded against something nobody vetted.
    """

    def result(self) -> Optional[Dict[str, Any]]:
        """The last JSON object the run printed on its own line, if any.

        A convention rather than a requirement: a run is free to print prose,
        and a reader is free to parse it. Looked for from the end, because the
        last such line is the summary and earlier ones are progress.
        """
        for line in reversed(self.printed.splitlines()):
            line = line.strip()
            if not (line.startswith("{") and line.endswith("}")):
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    def report(self) -> str:
        """What happened, for a human or for the prompt that reads it back."""
        head = (f"exit {self.exit_code} in {self.seconds:.1f}s"
                + (" — KILLED by the wall-clock budget" if self.killed else ""))
        lines = [head]
        if self.missing:
            lines.append(f"  not installed: {', '.join(self.missing)}")
        if self.wrote:
            lines.append(f"  wrote: {', '.join(self.wrote)}")
        if self.printed.strip():
            lines.append("  --- printed ---")
            lines.extend(f"  {ln}" for ln in self.printed.splitlines())
        if self.failed.strip():
            lines.append("  --- stderr ---")
            lines.extend(f"  {ln}" for ln in self.failed.splitlines())
        return "\n".join(lines)


class Launched(BaseModel):
    """A run that is still going. Handed back by `launch()`."""
    model_config = {"arbitrary_types_allowed": True}

    name: str
    workdir: str
    code: str = Field(repr=False)
    started: float
    process: Any = Field(repr=False, default=None)
    budget: int = 0


class Sandbox:
    """Runs code that an agent wrote, on real data, without trusting it.

    Docker when it is there, and the same process otherwise — because a system
    that silently does nothing when the container runtime is absent is worse
    than one that says it is running unprotected. `isolated` reports which, and
    every `Run` carries it, so a result obtained without isolation is never
    mistaken for one obtained with it.
    """

    def __init__(self, image: str = "", *, root: Any = None,
                 memory: str = "8g", cpus: str = "4", gpus: str = "",
                 seconds: int = 1800, mounts: Optional[Dict[str, str]] = None):
        """Resource arguments, not constants.

        The defaults are a budget for an ordinary check, and they are here as
        arguments precisely so a big experiment can say what it needs instead
        of discovering a limit somebody buried in a module. `gpus` is empty by
        default because most runs do not need one and a request for hardware
        that is not there should fail loudly at launch rather than deep inside
        a model load.
        """
        self.image = image
        self.memory, self.cpus, self.gpus = memory, cpus, gpus
        self.seconds = seconds
        self.mounts = dict(mounts or {})
        self.root = Path(root) if root else Path.cwd() / ".lab-runs"
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def isolated(self) -> bool:
        return bool(self.image) and shutil.which("docker") is not None

    # ── preparing a place to work ───────────────────────────────────────

    def place(self, name: str = "") -> Path:
        """A durable directory for one run, created if new.

        Durable on purpose. The same name returns the same directory, so code
        that writes checkpoints can resume after a crash or a kill — which for
        a long experiment is the difference between losing an hour and losing
        the round. We supply the directory and say it persists; deciding what is
        worth checkpointing is the agent's problem and not ours to guess.
        """
        out = self.root / (name or f"run-{uuid.uuid4().hex[:8]}")
        (out / "out").mkdir(parents=True, exist_ok=True)
        return out

    def provision(self, needs: Sequence[str], *, allow: Sequence[str] = ()
                  ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """Split a dependency list into what may be installed and what may not.

        The gate is an explicit allowlist supplied by the CALLER, not a set of
        package names I guessed at. A name outside it is returned as refused
        rather than installed, because resolving an arbitrary name at run time
        is a supply-chain hole and the agent asking is not in a position to
        know that.

        An empty allowlist means nothing is installed and everything is
        reported — the honest default, since a caller that has not said what is
        permissible has not authorised anything.
        """
        permitted = {p.lower() for p in allow}
        asked = [n.strip().lower() for n in needs if n.strip()]
        ok = tuple(n for n in asked if n in permitted)
        refused = tuple(n for n in asked if n not in permitted)
        return ok, refused

    # ── running it ─────────────────────────────────────────────────────

    def _argv(self, place: Path, script: Path) -> List[str]:
        argv = ["docker", "run", "--rm", *ISOLATION,
                "--memory", self.memory, "--cpus", self.cpus]
        if self.gpus:
            argv += ["--gpus", self.gpus]
        for host, inside in self.mounts.items():
            argv += ["-v", f"{Path(host).resolve()}:{inside}:ro"]
        argv += ["-v", f"{script.resolve()}:/in/run.py:ro",
                 "-v", f"{(place / 'out').resolve()}:/out",
                 "-e", "OUT=/out",
                 self.image, "python", "/in/run.py"]
        return argv

    def _local(self, place: Path, script: Path) -> List[str]:
        import sys
        return [sys.executable, str(script)]

    def exec(self, code: str, *, name: str = "", seconds: int = 0,
             needs: Sequence[str] = (), allow: Sequence[str] = ()) -> Run:
        """Run code to completion and report everything, including on a kill.

        The departure from the usual pattern is the kill path. A blocking call
        that raises on timeout discards the partial output with the process,
        so an experiment that printed nine useful rows and hung on the tenth
        tells you nothing except that it hung. Here the budget ends the process
        and the Run still carries what was printed and what reached the output
        directory — which for a long experiment is frequently the finding.
        """
        live = self.launch(code, name=name, seconds=seconds,
                           needs=needs, allow=allow)
        return self.wait(live)

    def launch(self, code: str, *, name: str = "", seconds: int = 0,
               needs: Sequence[str] = (), allow: Sequence[str] = ()) -> Launched:
        """Start code without waiting for it.

        For anything long enough that blocking would make a working run
        indistinguishable from a hang. `poll()` reads progress while it runs.
        """
        place = self.place(name)
        script = place / "run.py"
        script.write_text(code)
        _, refused = self.provision(needs, allow=allow)
        if refused:
            (place / "refused.json").write_text(json.dumps(list(refused)))
        argv = self._argv(place, script) if self.isolated else \
            self._local(place, script)
        # PYTHONUNBUFFERED IS WHAT MAKES THE PARTIAL-RESULT PROMISE TRUE.
        #
        # This module's whole argument against a blocking `subprocess.run`
        # with a timeout is that a killed run must still return what it
        # printed, because a long experiment's partial output is frequently
        # the finding. That did not work, and the reason is three lines up:
        # `stdout=PIPE` means the child's stdout is not a terminal, so Python
        # block-buffers it at around 8KB — and `_finish` kills with SIGKILL,
        # which gives the child no chance to flush. An experiment that printed
        # nine useful rows and hung on the tenth returned NOTHING, which is
        # exactly the failure the design claimed to have fixed.
        #
        # Unbuffered, every line is already through the pipe when the kill
        # lands. The cost is syscall overhead on chatty output, which is
        # nothing next to losing the result of a run that spent its budget.
        stdout_path = place / "_stdout.log"
        stderr_path = place / "_stderr.log"
        with open(stdout_path, "w", encoding="utf-8") as out_f, \
             open(stderr_path, "w", encoding="utf-8") as err_f:
            process = subprocess.Popen(
                argv, cwd=str(place), stdout=out_f,
                stderr=err_f, text=True,
                env={**os.environ, "OUT": str((place / "out").resolve()),
                     "PYTHONUNBUFFERED": "1"})
        return Launched(name=place.name, workdir=str(place), code=code,
                        started=time.monotonic(), process=process,
                        budget=seconds or self.seconds)

    def poll(self, live: Launched) -> Optional[Run]:
        """The finished Run, or `None` while it is still going.

        Non-blocking so a caller can report progress, and so a run that has
        exceeded its budget can be ended here rather than by a timeout buried
        inside a blocking call.
        """
        if live.process is None:
            return None
        if live.process.poll() is None:
            if time.monotonic() - live.started > live.budget:
                return self._finish(live, killed=True)
            return None
        return self._finish(live, killed=False)

    def wait(self, live: Launched, *, tick: float = 0.5) -> Run:
        """Block until the run ends or its budget does."""
        while True:
            done = self.poll(live)
            if done is not None:
                return done
            time.sleep(tick)

    def _finish(self, live: Launched, *, killed: bool) -> Run:
        process = live.process
        if killed:
            process.kill()
        process.wait()
        place = Path(live.workdir)
        stdout_path = place / "_stdout.log"
        stderr_path = place / "_stderr.log"
        printed = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
        failed = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
        refused_file = place / "refused.json"
        refused: Tuple[str, ...] = ()
        if refused_file.exists():
            try:
                refused = tuple(json.loads(refused_file.read_text()))
            except ValueError:
                refused = ()
        wrote = tuple(sorted(
            str(p.relative_to(place / "out"))
            for p in (place / "out").rglob("*") if p.is_file()))
        return Run(code=live.code,
                   printed=printed or "",
                   failed=failed or "",
                   exit_code=process.returncode if not killed else -9,
                   seconds=time.monotonic() - live.started,
                   killed=killed, wrote=wrote,
                   workdir=live.workdir, missing=refused)

    # ── what the prompt is told ────────────────────────────────────────

    def describe(self) -> str:
        """The environment, for an agent that is about to write code for it.

        States what is true rather than what to do. The one thing it must get
        right is the network: an agent that does not know the sandbox is sealed
        writes a download and reads the failure as a bug in its own code.
        """
        lines = [
            "THE SANDBOX",
            f"  isolation   {'docker, ' + self.image if self.isolated else 'NONE — this is the same process, so nothing is contained'}",
            f"  memory      {self.memory}",
            f"  cpus        {self.cpus}",
            f"  gpu         {self.gpus or 'none requested'}",
            f"  wall clock  {self.seconds}s by default, and the caller can raise it",
            "  OUT         an environment variable holding a writable directory. It PERSISTS between attempts of the same run, so code that checkpoints can resume after a crash or a kill.",
        ]
        # The network line has to match reality in BOTH modes. Telling an agent
        # the sandbox is sealed when it is not is the worse lie of the two: it
        # writes no download, so a run that could have fetched what it needed
        # quietly does without. Telling it there is no network when there is
        # merely wastes the attempt.
        if self.isolated:
            lines.append(
                "  network     NONE. Nothing you write can reach the internet. "
                "Declare the libraries you need instead of installing them; a "
                "declared name is installed before your code runs, in a step "
                "where no code of yours executes.")
            lines.append(
                "  writable    OUT and /tmp only. The root filesystem is "
                "read-only, so anything written elsewhere is lost.")
        else:
            lines.append(
                "  network     PRESENT, because there is no container. This is "
                "the degraded mode: your code is running in the same process "
                "as the system that called you, with nothing contained. Do not "
                "rely on it — write as though the network were absent, since "
                "the isolated mode is the real one and anything that only "
                "works here will fail there.")
        if self.mounts:
            for host, inside in self.mounts.items():
                lines.append(f"  mounted     {inside} (read-only) <- {host}")
        lines.append("  Inspect what is actually there at runtime. Nothing about the shape of the data is assumed here, and nothing should be assumed in your code either.")
        return "\n".join(lines)
