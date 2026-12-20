"""Domain-agnostic Modal GPU execution bridge for ``lab`` compute tasks.

Provides parallel ``map_tasks`` (``Modal`` ``.map()`` across multiple CUDA
containers) and single-container ``run_script`` helpers without baking any
experiment-specific logic into the runner. Users authenticate once with
``modal setup`` / ``modal profile activate`` and pass ``--gpu modal`` to
``python -m lab``.
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence


DEFAULT_PACKAGES: tuple[str, ...] = ("torch", "numpy")
DEFAULT_IGNORE: tuple[str, ...] = (
    "__pycache__",
    ".git",
    ".venv",
    "corpora",
    "out",
    "*.pyc",
)


def _base_image(packages: Sequence[str] = DEFAULT_PACKAGES):
    import modal

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (
        modal.Image.debian_slim(python_version=py_ver)
        .uv_pip_install(*packages)
    )


def map_tasks(
    work_dir: str | Path,
    module_name: str,
    fn_name: str,
    items: Iterable[Any],
    *,
    gpu: str = "T4",
    max_containers: int = 16,
    timeout: int = 600,
    packages: Sequence[str] = DEFAULT_PACKAGES,
    app_name: str = "trackinizer-lab-gpu",
) -> List[Any]:
    """Execute ``module_name.fn_name(item)`` in parallel across Modal CUDA GPUs.

    Mounts ``work_dir`` read-only at ``/work`` (runtime mount, preserving base
    image cache) and runs ``items`` across up to ``max_containers`` workers.
    """
    import modal

    root = Path(work_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"work_dir does not exist: {root}")
    item_list = list(items)
    if not item_list:
        return []

    image = _base_image(packages).add_local_dir(
        str(root), remote_path="/work", copy=False, ignore=list(DEFAULT_IGNORE)
    )
    app = modal.App(app_name)

    @app.function(
        image=image,
        gpu=gpu,
        timeout=timeout,
        max_containers=max_containers,
        serialized=True,
    )
    def _remote_worker(item: Any) -> Any:
        if "/work" not in sys.path:
            sys.path.insert(0, "/work")
        os.chdir("/work")
        mod = importlib.import_module(module_name)
        fn = getattr(mod, fn_name)
        return fn(item)

    with modal.enable_output():
        with app.run():
            return list(_remote_worker.map(item_list, return_exceptions=False))


def run_script(
    work_dir: str | Path,
    command: Sequence[str] | str,
    *,
    gpu: str = "T4",
    timeout: int = 1200,
    packages: Sequence[str] = DEFAULT_PACKAGES,
    app_name: str = "trackinizer-lab-gpu",
) -> dict[str, Any]:
    """Run one shell/Python command in a Modal GPU container with ``work_dir`` mounted."""
    import modal

    root = Path(work_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"work_dir does not exist: {root}")

    image = _base_image(packages).add_local_dir(
        str(root), remote_path="/work", copy=False, ignore=list(DEFAULT_IGNORE)
    )
    app = modal.App(app_name)

    @app.function(
        image=image,
        gpu=gpu,
        timeout=timeout,
        serialized=True,
    )
    def _remote_cmd(cmd: Sequence[str] | str) -> dict[str, Any]:
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(
            cmd,
            shell=isinstance(cmd, str),
            cwd="/work",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        out_lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            out_lines.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        stderr_txt = proc.stderr.read() if proc.stderr is not None else ""
        returncode = proc.wait()
        return {
            "returncode": returncode,
            "stdout": "".join(out_lines),
            "stderr": stderr_txt,
        }

    with modal.enable_output():
        with app.run():
            return _remote_cmd.remote(command)


def smoke_test(gpu: str = "T4") -> dict[str, Any]:
    """Verify Modal auth, image build, and CUDA device availability."""
    import modal

    app = modal.App("trackinizer-lab-gpu-smoke")
    image = _base_image()

    @app.function(image=image, gpu=gpu, timeout=300, serialized=True)
    def _probe() -> dict[str, Any]:
        import torch

        return {
            "cuda": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "torch": torch.__version__,
        }

    with modal.enable_output():
        with app.run():
            return _probe.remote()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Modal GPU bridge for lab")
    parser.add_argument("--smoke-test", action="store_true", help="Verify Modal CUDA connectivity")
    parser.add_argument("--gpu", default="T4", help="Modal GPU type (default: T4)")
    args = parser.parse_args(argv)
    if args.smoke_test:
        print(smoke_test(gpu=args.gpu))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
