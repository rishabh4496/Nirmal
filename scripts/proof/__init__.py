"""Independent restoration-verification proof gate (Phase 2 lane P2-6).

Hard rule: nothing under ``scripts/proof/`` may import the ``nirmal`` package.
The gate judges restored media using only numpy, scipy, Pillow, PyAV and the
ffmpeg/ffprobe command-line tools, so a pass can never be produced by the code
under test grading itself.

Windows rules for every subprocess started from this package:
  * ``stdin=subprocess.DEVNULL`` (no inherited console input)
  * ``encoding="utf-8", errors="replace"`` for text output
  * ``CREATE_NO_WINDOW`` so no console windows flash up
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Sequence

PROOF_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROOF_ROOT.parents[1]
DEFAULT_WORK_ROOT = REPO_ROOT / ".temp" / "proof"

FFMPEG = os.environ.get("NIRMAL_PROOF_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("NIRMAL_PROOF_FFPROBE", "ffprobe")

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def run_command(
    argv: Sequence[str],
    *,
    binary_stdout: bool = False,
    timeout: float | None = 600,
) -> subprocess.CompletedProcess:
    """Run a child process with the lane's Windows-safe defaults.

    Returns a ``CompletedProcess`` whose ``stdout`` is ``str`` (text mode) or
    ``bytes`` (``binary_stdout=True``) and whose ``stderr`` is always ``str``.
    """
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": timeout,
        "creationflags": _CREATE_NO_WINDOW if os.name == "nt" else 0,
    }
    if not binary_stdout:
        kwargs["encoding"] = "utf-8"
        kwargs["errors"] = "replace"
    proc = subprocess.run(list(argv), **kwargs)
    if isinstance(proc.stderr, bytes):
        proc.stderr = proc.stderr.decode("utf-8", errors="replace")
    return proc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()
