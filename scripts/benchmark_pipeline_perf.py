#!/usr/bin/env python
r"""P2-F: 10 Hz GPU/CPU/VRAM Before-vs-After pipeline benchmark with quality coupling.

Measures
  * A long-lived ``nvidia-smi -lms 100`` sampler with a background reader thread.
    ``effective_hz`` and ``max_gap_ms`` are measured from timestamps, never assumed.
    NVML utilization is averaged over a 1/6 s to 1 s window, so 10 Hz rows do not
    add time resolution finer than that window.
  * One Windows Job Object per arm. Job CPU time includes exited children, and
    ``PeakJobMemoryUsed`` covers the whole process tree. The job is created with
    KILL_ON_JOB_CLOSE, so closing it tears down the full tree.
  * Per-stage wall clock from ``NIRMAL_STAGE_START:<name>`` and
    ``NIRMAL_STAGE_END:<name>[ frames=<n>]`` lines on the arm's stdout or stderr.
    CPU is snapshotted from the job at each marker.
  * Before-vs-After comparison against live arms (``--arm``) or an existing
    baseline JSON (``--baseline-json``, e.g. ``temp/v1_v2_run/video1_v2_run.json``).
  * Optional quality coupling (``--run-quality-gates``): ffprobe frame counts,
    streaming libvmaf and PSNR against the ground truth, and
    ``scripts/proof/face_gate.py`` on lossless 576-frame aligned copies.

VRAM cap: ``rtx3060_simulated_cap_pass`` is ``peak_vram_delta_mb <= 5500``,
labelled ``simulated_cap``. It is measured on the local 12 GB RTX 4070, not on an RTX 3060.

Path safety: outputs go only to a fresh ``pipeline_perf_<utc>_<id>`` run directory
under ``temp/`` or an explicit ``--output-dir``. Writes into ``F:\kukkiri``,
``reference\kukkiri``, ``nirmal-core\models``, ``models``, ``F:\sample mosaic`` or
any input's folder are refused.

Exit codes:
  0  pass        1  harness error        2  usage or safe-path error        3  gates failed

Example::

    python scripts/benchmark_pipeline_perf.py \
        --baseline-json temp/v1_v2_run/video1_v2_run.json \
        --arm "after=python scripts/some_after_runner.py --input {mosaic} --output {output}" \
        --mosaic-input "F:\sample mosaic\First video mosaic revised.mp4" \
        --ground-truth "F:\sample mosaic\original 1.mp4" \
        --run-quality-gates
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FACE_GATE = REPO_ROOT / "scripts" / "proof" / "face_gate.py"
FACE_GATE_MODULE = "scripts.proof.face_gate"
MAIN_CHECKOUT = Path(r"F:\Nirmal")
KUKKIRI_ROOT = Path(r"F:\kukkiri")
SAMPLE_MOSAIC_ROOT = Path(r"F:\sample mosaic")
DEFAULT_OUTPUT_BASE = REPO_ROOT / "temp" / "pipeline-perf-bench"

SCHEMA = "nirmal.pipeline_perf_benchmark/1"
EXIT_PASS = 0
EXIT_HARNESS_ERROR = 1
EXIT_USAGE = 2
EXIT_GATES_FAILED = 3

SAMPLE_INTERVAL_MS = 100
NVSMI_QUERY = "utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks_throttle_reasons.active"
NVML_WINDOW_CAVEAT = (
    "NVML utilization.gpu/utilization.memory are averaged over a 1/6 s to 1 s sample window. "
    "10 Hz rows re-sample that window; they add no time resolution finer than the window. "
    "effective_hz and max_gap_ms are measured from timestamps."
)
SIMULATED_CAP_MB = 5500.0
CAP_MODE = "simulated_cap"
CAP_NOTE = "Simulated RTX 3060 6 GB cap evaluated on the local 12 GB RTX 4070. Not a real RTX 3060 run."
HIGH_UTIL_PCT = 70.0
PROJECTION_FRAMES = 50_000
PROJECTION_ASSUMPTIONS = (
    "linear projection: hours = measured_wall_s / measured_frames * 50000 / 3600",
    "assumes per-frame cost stays at the measured average (no warm-up amortization, no content or resolution change)",
    "assumes the same GPU, driver, thermal state and model set as the measured run",
    "a projection, not a measurement of a 50k-frame run",
)
ORPHAN_SETTLE_S = 2.0
POST_RELEASE_SETTLE_S = 0.5  # default --settle-s: wait after the arm exits so VRAM reflects the release
DEFAULT_MIN_VMAF = 50.0  # default --min-vmaf: a real floor on the pooled VMAF mean
VERDICT_BASELINE_ONLY = "BASELINE_ONLY"
JOB_ASSIGN_CAVEAT = (
    "The Job Object is assigned right after spawn. Any child the arm starts before assignment completes "
    "(a few milliseconds) is not in the job and is not counted."
)
CPU_CAVEAT = (
    "cpu_pct_of_one_core = job CPU seconds / wall seconds. cpu_pct_of_total divides that by logical CPUs. "
    "cpu_util_mean_pct is the total-scale value."
)
QUALITY_FRAME_NOTE = (
    "Ground truth is 576 frames and mosaic/restored are 577. Common frames are 0..N-1 with offset 0. "
    "face_gate runs on lossless copies trimmed to the common count. The restored-vs-mosaic frame count "
    "check runs on the untrimmed files."
)
MARKER_RE = re.compile(r"^NIRMAL_STAGE_(START|END):([A-Za-z0-9_.\-]+)(?:\s+frames=(\d+))?$")
ARM_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,48}$")
URI_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]{1,31}://")
THROTTLE_BITS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}
NA_TOKENS = frozenset({"", "[N/A]", "N/A", "[Not Supported]", "Not Supported", "[Unknown Error]",
                       "[Insufficient Permissions]"})
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
_ERROR_MORE_DATA = 234
FFMPEG = os.environ.get("NIRMAL_PROOF_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("NIRMAL_PROOF_FFPROBE", "ffprobe")


class HarnessError(RuntimeError):
    """A tool, sensor, or pipeline precondition failed (exit 1)."""


class UsageError(ValueError):
    """CLI argument validation failed (exit 2)."""


class SafePathError(UsageError):
    """A path resolves inside a forbidden write root (exit 2)."""


# ---------------------------------------------------------------------------
# Safe paths and atomic writes
# ---------------------------------------------------------------------------


def _canonical(path: str | Path) -> str:
    try:
        resolved = Path(path).expanduser().resolve(strict=False)
    except OSError:
        resolved = Path(os.path.abspath(str(path)))
    return os.path.normcase(os.path.abspath(str(resolved)))


def is_path_within(candidate: str | Path, root: str | Path) -> bool:
    cand = _canonical(candidate)
    base = _canonical(root)
    try:
        return os.path.commonpath([cand, base]) == base
    except ValueError:
        return False


def forbidden_write_roots(repo_root: Path = REPO_ROOT, extra: Sequence[Path] = ()) -> tuple[Path, ...]:
    roots: list[Path] = [
        KUKKIRI_ROOT,
        SAMPLE_MOSAIC_ROOT,
        repo_root / "reference" / "kukkiri",
        repo_root / "nirmal-core" / "models",
        repo_root / "models",
        MAIN_CHECKOUT / "reference" / "kukkiri",
        MAIN_CHECKOUT / "nirmal-core" / "models",
        MAIN_CHECKOUT / "models",
    ]
    roots.extend(extra)
    return tuple(roots)


def validate_local_path(raw: str | Path, *, label: str) -> Path:
    text = str(raw).strip()
    if not text:
        raise SafePathError(f"{label} must not be empty.")
    if any(ch in text for ch in "\x00\r\n"):
        raise SafePathError(f"{label} contains forbidden control characters.")
    if URI_RE.match(text):
        raise SafePathError(f"{label} must be a local filesystem path, not a URI: {text!r}")
    if text.startswith(("\\\\", "//")):
        raise SafePathError(f"{label} must not be a UNC/network path: {text!r}")
    return Path(text).expanduser().resolve(strict=False)


def assert_writable(path: Path, *, label: str, roots: Sequence[Path]) -> None:
    for root in roots:
        if is_path_within(path, root):
            raise SafePathError(f"{label} ({path}) must not reside inside read-only root ({root}).")


def new_run_dir_path(base: Path) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return base / f"pipeline_perf_{stamp}_{uuid.uuid4().hex[:8]}"


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    write_text_atomic(path, json.dumps(_json_safe(payload), indent=2) + "\n")


def write_gzip_csv_atomic(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as handle:
            handle.write(",".join(header) + "\n")
            for row in rows:
                handle.write(",".join("" if v is None else str(v) for v in row) + "\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Pure math and parsing
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    vs = sorted(values)
    k = (len(vs) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return vs[lo] + (vs[hi] - vs[lo]) * (k - lo)


def _mean(values: Sequence[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def safe_div(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0:
        return None
    return num / den


def project_50k_hours(wall_s: float | None, frames: int | None) -> float | None:
    if wall_s is None or not frames or frames <= 0:
        return None
    return wall_s / frames * PROJECTION_FRAMES / 3600.0


def decode_throttle(hex_value: str) -> list[str]:
    value = int(hex_value, 16)
    names = [name for bit, name in THROTTLE_BITS.items() if value & bit]
    unknown = value & ~sum(THROTTLE_BITS)
    if unknown:
        names.append(f"unknown_0x{unknown:x}")
    return names


def _num(token: str) -> float | None:
    if token in NA_TOKENS:
        return None
    return float(token)


def parse_nvsmi_line(line: str) -> dict[str, Any]:
    """Parse one ``--format=csv,noheader,nounits`` row of NVSMI_QUERY (6 fields)."""
    fields = [f.strip() for f in line.strip().split(",")]
    if len(fields) != 6:
        raise ValueError(f"expected 6 nvidia-smi fields, got {len(fields)}: {line!r}")
    throttle = None if fields[5] in NA_TOKENS else fields[5]
    if throttle is not None and not re.fullmatch(r"0x[0-9A-Fa-f]+", throttle):
        raise ValueError(f"invalid clocks_throttle_reasons.active value: {throttle!r}")
    return {
        "util_gpu": _num(fields[0]),
        "util_mem": _num(fields[1]),
        "mem_used_mb": _num(fields[2]),
        "power_w": _num(fields[3]),
        "sm_clock_mhz": _num(fields[4]),
        "throttle_hex": throttle,
    }


def parse_marker(line: str) -> tuple[str, str, int | None] | None:
    match = MARKER_RE.match(line.strip())
    if not match:
        return None
    frames = int(match.group(3)) if match.group(3) is not None else None
    return match.group(1), match.group(2), frames


def build_arm_argv(template: str, placeholders: Mapping[str, str]) -> list[str]:
    """Split an arm template without mangling Windows backslashes, then substitute placeholders."""
    tokens = shlex.split(template, posix=False)
    if not tokens:
        raise UsageError("arm command is empty")
    argv: list[str] = []
    for token in tokens:
        if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
            token = token[1:-1]
        for key, value in placeholders.items():
            token = token.replace("{" + key + "}", value)
        argv.append(token)
    return argv


def parse_arm_specs(specs: Sequence[str]) -> list[tuple[str, str]]:
    arms: list[tuple[str, str]] = []
    seen: set[str] = set()
    for spec in specs:
        name, sep, template = spec.partition("=")
        if not sep or not template.strip():
            raise UsageError(f"--arm must look like NAME=COMMAND; got {spec!r}")
        if not ARM_NAME_RE.match(name):
            raise UsageError(f"arm name {name!r} must match {ARM_NAME_RE.pattern}")
        if name in seen:
            raise UsageError(f"duplicate arm name {name!r}")
        seen.add(name)
        arms.append((name, template))
    return arms


def pair_stages(events: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list[str]]:
    """Pair START/END markers by stage name. Return completed stages and marker problems."""
    open_stages: dict[str, Mapping[str, Any]] = {}
    stages: list[dict] = []
    problems: list[str] = []
    for ev in events:
        name = ev["stage"]
        if ev["kind"] == "START":
            if name in open_stages:
                problems.append(f"duplicate START without END: {name}")
            open_stages[name] = ev
            continue
        start = open_stages.pop(name, None)
        if start is None:
            problems.append(f"END without START: {name}")
            continue
        frames = ev["frames"] if ev["frames"] is not None else start["frames"]
        stages.append({
            "name": name,
            "t_start": start["t"],
            "t_end": ev["t"],
            "frames": frames,
            "cpu_start": start["cpu_s"],
            "cpu_end": ev["cpu_s"],
        })
    problems.extend(f"START without END: {name}" for name in open_stages)
    return stages, problems


def apply_stage_marker(stack: list[str], kind: str, stage: str) -> str:
    """Update the open-stage stack from one marker and return the innermost open stage ("" if none).

    An END closes the most recent matching START, so ending an inner stage restores the enclosing
    stage's name instead of clearing it. An END with no matching START leaves the stack unchanged.
    """
    if kind == "START":
        stack.append(stage)
    else:
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] == stage:
                del stack[i]
                break
    return stack[-1] if stack else ""


def verdict_for(*, passed: bool, baseline_only: bool) -> str:
    """A baseline-only run that passes is reported as BASELINE_ONLY, never PASS (no live arm was measured)."""
    if not passed:
        return "FAIL"
    return VERDICT_BASELINE_ONLY if baseline_only else "PASS"


def describe_output(path: Path) -> dict[str, Any]:
    """Whether a live arm's restored output exists and decodes, and how many frames it holds."""
    info: dict[str, Any] = {"path": str(path), "exists": path.is_file(), "frames": None, "probe": None,
                            "probe_error": None}
    if not info["exists"]:
        info["probe_error"] = "restored output missing"
        return info
    try:
        probe = probe_video(path)
    except (HarnessError, OSError, ValueError, KeyError, IndexError) as exc:
        info["probe_error"] = str(exc)[:400]
        return info
    info["probe"] = probe
    info["frames"] = probe["frames"]
    return info


def reconcile_arm_frames(arm: dict[str, Any], output: Mapping[str, Any]) -> None:
    """Credit frames to a live arm only from its own evidence: stage markers first, then its decoded output.

    The mosaic input's frame count is never credited to a live arm.
    """
    if arm.get("frames") is not None:
        return
    if output.get("exists") and output.get("frames"):
        arm["frames"] = output["frames"]
        arm["frames_source"] = "restored output decoded frame count (no stage frames= markers)"


def baseline_input_matches_mosaic(baseline: Mapping[str, Any], mosaic: Path) -> dict[str, Any]:
    """Name must match. Size and SHA-256 are compared whenever the baseline JSON recorded them."""
    name_ok = baseline.get("input_basename") == mosaic.name
    actual_size = mosaic.stat().st_size
    recorded_size = baseline.get("input_size_bytes")
    recorded_sha = baseline.get("input_sha256")
    size_ok = None if recorded_size is None else int(recorded_size) == actual_size
    sha_ok = None
    if recorded_sha is not None:
        sha_ok = str(recorded_sha).lower() == sha256_file(mosaic)
    return {
        "pass": bool(name_ok and size_ok is not False and sha_ok is not False),
        "baseline_input": baseline.get("input_basename"),
        "mosaic_input": mosaic.name,
        "name_match": bool(name_ok),
        "size_match": size_ok,
        "sha256_match": sha_ok,
        "size_sha_checked": size_ok is not None or sha_ok is not None,
        "mosaic_size_bytes": actual_size,
    }


@dataclass(frozen=True)
class GpuSample:
    t: float
    arm: str
    stage: str
    util_gpu: float | None
    util_mem: float | None
    mem_used_mb: float | None
    power_w: float | None
    sm_clock_mhz: float | None
    throttle_hex: str | None
    cpu_s: float | None


def window_stats(samples: Sequence[GpuSample], t0: float, t1: float, *, idle_vram_mb: float | None,
                 cpu_s: float | None, elapsed_s: float, ncpu: int, after_t: float | None = None) -> dict[str, Any]:
    """``after_t`` is when the post-release VRAM is read (defaults to ``t1``, the moment the arm exited)."""
    win = [s for s in samples if t0 <= s.t <= t1]
    gpu = [s.util_gpu for s in win if s.util_gpu is not None]
    vram = [s.mem_used_mb for s in win if s.mem_used_mb is not None]
    clocks = [s.sm_clock_mhz for s in win if s.sm_clock_mhz is not None]
    hexes = sorted({s.throttle_hex for s in win if s.throttle_hex})
    peak = max(vram) if vram else None
    delta = (peak - idle_vram_mb) if (peak is not None and idle_vram_mb is not None) else None
    release_t = t1 if after_t is None else after_t
    after = next((s.mem_used_mb for s in samples if s.t >= release_t and s.mem_used_mb is not None), None)
    one_core = (cpu_s / elapsed_s * 100.0) if (cpu_s is not None and elapsed_s > 0) else None
    total = (one_core / ncpu) if one_core is not None else None
    return {
        "sample_count": len(win),
        "gpu_util_mean_pct": _mean(gpu),
        "gpu_util_p10_pct": percentile(gpu, 10),
        "gpu_util_p50_pct": percentile(gpu, 50),
        "gpu_util_p90_pct": percentile(gpu, 90),
        "gpu_pct_time_above_70": (100.0 * sum(1 for g in gpu if g > HIGH_UTIL_PCT) / len(gpu)) if gpu else None,
        "clocks_sm_mean_mhz": _mean(clocks),
        "throttle_reasons": decoded_throttle_names(hexes),
        "throttle_hex": hexes,
        "peak_vram_mb": peak,
        "peak_vram_delta_mb": delta,
        "rtx3060_simulated_cap_pass": (delta <= SIMULATED_CAP_MB) if delta is not None else None,
        "cap_mode": CAP_MODE,
        "vram_after_release_mb": after,
        "cpu_seconds": cpu_s,
        "cpu_pct_of_one_core": one_core,
        "cpu_pct_of_total": total,
        "cpu_util_mean_pct": total,
    }


def decoded_throttle_names(hexes: Sequence[str]) -> list[str]:
    names: set[str] = set()
    for hx in hexes:
        names.update(decode_throttle(hx))
    return sorted(names)


def idle_vram_from(samples: Sequence[GpuSample], t0: float, t1: float) -> float | None:
    values = [s.mem_used_mb for s in samples if t0 <= s.t <= t1 and s.mem_used_mb is not None]
    return statistics.median(values) if values else None


def compare_runs(base: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Before-vs-After table for one pair of runs. Times are wall seconds."""
    bw = base.get("wall_time_s")
    aw = after.get("wall_time_s")
    after_stages = {s["name"]: s for s in after.get("stages", [])}
    stage_rows = []
    for bs in base.get("stages", []):
        a = after_stages.get(bs["name"])
        b_el = bs.get("elapsed_s")
        a_el = a.get("elapsed_s") if a else None
        stage_rows.append({
            "name": bs["name"],
            "baseline_elapsed_s": b_el,
            "after_elapsed_s": a_el,
            "speedup_x": safe_div(b_el, a_el),
            "wall_time_saved_s": (b_el - a_el) if (b_el is not None and a_el is not None) else None,
        })
    bf = base.get("frames")
    af = after.get("frames")
    baseline_fps = safe_div(bf, bw)
    after_fps = safe_div(af, aw)
    # Different frame counts mean the wall times are not comparable, so no speedup is reported.
    # fps_ratio normalises by frame count and equals speedup_x whenever the frame counts match.
    mismatch = (bf is not None and af is not None and bf != af)
    return {
        "baseline": base.get("name", "baseline"),
        "after": after.get("name"),
        "baseline_wall_time_s": bw,
        "after_wall_time_s": aw,
        "speedup_x": None if mismatch else safe_div(bw, aw),
        "frame_count_mismatch": bool(mismatch),
        "fps_ratio": safe_div(after_fps, baseline_fps),
        "wall_time_saved_s": (bw - aw) if (bw is not None and aw is not None) else None,
        "baseline_fps": baseline_fps,
        "after_fps": after_fps,
        "projected_50k_restored_hours": {
            "label": "linear_projection",
            "baseline": project_50k_hours(bw, bf),
            "after": project_50k_hours(aw, af),
            "assumptions": list(PROJECTION_ASSUMPTIONS),
        },
        "stages": stage_rows,
    }


def load_baseline_json(path: Path) -> dict[str, Any]:
    """Adapt an existing run JSON (e.g. video1_v2_run.json) into the common run shape."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UsageError(f"baseline JSON unreadable: {path}: {exc}") from exc
    stages = []
    for st in data.get("stages", []):
        stages.append({
            "name": st.get("name"),
            "elapsed_s": st.get("elapsed_seconds"),
            "fps": st.get("fps"),
            "frames": st.get("frames_processed"),
            "peak_vram_mb_self_reported": (st.get("peak_vram_bytes") or 0) / (1024 * 1024),
        })
    scan = data.get("scan_elapsed_s")
    restore = data.get("restore_elapsed_s")
    if scan is not None and restore is not None:
        wall = float(scan) + float(restore)
        wall_source = "scan_elapsed_s + restore_elapsed_s"
    else:
        elapsed = [s["elapsed_s"] for s in stages if s["elapsed_s"] is not None]
        wall = float(sum(elapsed)) if elapsed else None
        wall_source = "sum(stages.elapsed_seconds)"
    frames = data.get("frame_count")
    if frames is None and stages:
        frames = stages[0].get("frames")
    return {
        "name": "baseline_json",
        "source": "baseline_json",
        "path": str(path),
        "sha256": sha256_file(path),
        "input_basename": Path(str(data.get("input", ""))).name or None,
        "input_size_bytes": data.get("input_size_bytes"),
        "input_sha256": data.get("input_sha256"),
        "wall_time_s": wall,
        "wall_time_source": wall_source,
        "frames": int(frames) if frames is not None else None,
        "stages": stages,
        "telemetry_available": False,
        "peak_vram_mb_self_reported": data.get("peak_vram_mb"),
    }


# ---------------------------------------------------------------------------
# Windows Job Object accounting
# ---------------------------------------------------------------------------

_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_BASIC_ACCOUNTING = 1
_JOB_OBJECT_BASIC_PROCESS_ID_LIST = 3
_JOB_OBJECT_EXTENDED_LIMIT = 9


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_longlong),
        ("TotalKernelTime", ctypes.c_longlong),
        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class _BASIC_PROCESS_ID_LIST(ctypes.Structure):
    _fields_ = [
        ("NumberOfAssignedProcesses", wintypes.DWORD),
        ("NumberOfProcessIdsInList", wintypes.DWORD),
        ("ProcessIdList", ctypes.c_size_t * 256),
    ]


_kernel32_cache: Any = None


def _kernel32() -> Any:
    global _kernel32_cache
    if _kernel32_cache is None:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = wintypes.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.CreateJobObjectW.restype = handle
        k.SetInformationJobObject.argtypes = [handle, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.SetInformationJobObject.restype = wintypes.BOOL
        k.QueryInformationJobObject.argtypes = [handle, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                ctypes.POINTER(wintypes.DWORD)]
        k.QueryInformationJobObject.restype = wintypes.BOOL
        k.AssignProcessToJobObject.argtypes = [handle, handle]
        k.AssignProcessToJobObject.restype = wintypes.BOOL
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.OpenProcess.restype = handle
        k.CloseHandle.argtypes = [handle]
        k.CloseHandle.restype = wintypes.BOOL
        _kernel32_cache = k
    return _kernel32_cache


class JobObject:
    """Kill-on-close Windows Job Object that accounts CPU and memory for a whole process tree."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise HarnessError("Windows Job Object accounting requires Windows.")
        self._k = _kernel32()
        self._closed = True
        handle = self._k.CreateJobObjectW(None, None)
        if not handle:
            raise HarnessError(f"CreateJobObjectW failed: {ctypes.WinError(ctypes.get_last_error())}")
        self._handle = handle
        self._closed = False
        info = _EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = self._k.SetInformationJobObject(handle, _JOB_OBJECT_EXTENDED_LIMIT, ctypes.byref(info),
                                             ctypes.sizeof(info))
        if not ok:
            self.close()
            raise HarnessError(f"SetInformationJobObject failed: {ctypes.WinError(ctypes.get_last_error())}")

    def assign_pid(self, pid: int) -> None:
        proc = self._k.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
        if not proc:
            raise HarnessError(f"OpenProcess({pid}) failed: {ctypes.WinError(ctypes.get_last_error())}")
        try:
            if not self._k.AssignProcessToJobObject(self._handle, proc):
                raise HarnessError(f"AssignProcessToJobObject({pid}) failed: "
                                   f"{ctypes.WinError(ctypes.get_last_error())}")
        finally:
            self._k.CloseHandle(proc)

    def cpu_seconds(self) -> float:
        """User plus kernel CPU for every process ever in the job, including exited children."""
        info = _BASIC_ACCOUNTING_INFORMATION()
        ok = self._k.QueryInformationJobObject(self._handle, _JOB_OBJECT_BASIC_ACCOUNTING, ctypes.byref(info),
                                               ctypes.sizeof(info), None)
        if not ok:
            raise HarnessError(f"QueryInformationJobObject(accounting) failed: "
                               f"{ctypes.WinError(ctypes.get_last_error())}")
        return (info.TotalUserTime + info.TotalKernelTime) / 1e7

    def peak_memory_bytes(self) -> int:
        info = _EXTENDED_LIMIT_INFORMATION()
        ok = self._k.QueryInformationJobObject(self._handle, _JOB_OBJECT_EXTENDED_LIMIT, ctypes.byref(info),
                                               ctypes.sizeof(info), None)
        if not ok:
            raise HarnessError(f"QueryInformationJobObject(extended) failed: "
                               f"{ctypes.WinError(ctypes.get_last_error())}")
        return int(info.PeakJobMemoryUsed)

    def active_process_count(self) -> int:
        plist = _BASIC_PROCESS_ID_LIST()
        ok = self._k.QueryInformationJobObject(self._handle, _JOB_OBJECT_BASIC_PROCESS_ID_LIST,
                                               ctypes.byref(plist), ctypes.sizeof(plist), None)
        if not ok and ctypes.get_last_error() != _ERROR_MORE_DATA:
            raise HarnessError(f"QueryInformationJobObject(pid list) failed: "
                               f"{ctypes.WinError(ctypes.get_last_error())}")
        return int(plist.NumberOfAssignedProcesses)

    def close(self) -> None:
        """Closing the handle kills every process still in the job (KILL_ON_JOB_CLOSE)."""
        if not self._closed:
            self._k.CloseHandle(self._handle)
            self._closed = True


# ---------------------------------------------------------------------------
# 10 Hz telemetry sampler
# ---------------------------------------------------------------------------


def find_nvidia_smi() -> str:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    fallback = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
    if fallback.is_file():
        return str(fallback)
    raise HarnessError("nvidia-smi was not found on PATH; the GPU telemetry sampler cannot run.")


def sampler_command(nvsmi: str | None = None, *, gpu_index: int = 0) -> list[str]:
    """Sampler pinned to one GPU with ``-i`` so a multi-GPU host never mixes readings from another card."""
    return [nvsmi or find_nvidia_smi(), "-i", str(gpu_index), f"--query-gpu={NVSMI_QUERY}",
            "--format=csv,noheader,nounits", "-lms", str(SAMPLE_INTERVAL_MS)]


def query_gpu_identity(*, gpu_index: int = 0) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [find_nvidia_smi(), "-i", str(gpu_index), "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            encoding="utf-8", errors="replace", creationflags=_CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"name": None, "error": str(exc), "index": gpu_index}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"name": None, "error": (proc.stderr or "no output").strip()[:300], "index": gpu_index}
    line = proc.stdout.strip().splitlines()[0]
    fields = [p.strip() for p in line.split(",")]
    if len(fields) < 3:
        return {"name": None, "error": f"unexpected nvidia-smi identity row: {line[:200]!r}", "index": gpu_index}
    try:
        memory_total = _num(fields[1])
    except ValueError:
        return {"name": None, "error": f"non-numeric memory.total: {fields[1]!r}", "index": gpu_index}
    return {"name": None if fields[0] in NA_TOKENS else fields[0], "memory_total_mb": memory_total,
            "driver_version": None if fields[2] in NA_TOKENS else fields[2], "index": gpu_index}


class TelemetrySampler:
    """Long-lived nvidia-smi reader thread. Each row is timestamped on arrival."""

    def __init__(self, command: Sequence[str], *, clock: Callable[[], float] = time.perf_counter) -> None:
        self._command = list(command)
        self._clock = clock
        self._lock = threading.Lock()
        self._samples: list[GpuSample] = []
        self._label: tuple[str, str] = ("", "")
        self._job: JobObject | None = None
        self._parse_errors = 0
        self._stderr_tail: list[str] = []
        self._proc: subprocess.Popen | None = None
        self._threads: list[threading.Thread] = []
        self._stopped_by_harness = False

    def start(self) -> None:
        self._proc = subprocess.Popen(self._command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, creationflags=_CREATE_NO_WINDOW)
        self._threads = [threading.Thread(target=self._read_stdout, daemon=True),
                         threading.Thread(target=self._read_stderr, daemon=True)]
        for th in self._threads:
            th.start()

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def set_label(self, arm: str, stage: str) -> None:
        with self._lock:
            self._label = (arm, stage)

    def attach_job(self, job: JobObject | None) -> None:
        with self._lock:
            self._job = job

    def mark(self) -> float:
        return self._clock()

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for raw in iter(self._proc.stdout.readline, b""):
            t = self._clock()
            text = raw.decode("utf-8", "replace").strip()
            if not text:
                continue
            try:
                fields = parse_nvsmi_line(text)
            except ValueError:
                with self._lock:
                    self._parse_errors += 1
                continue
            with self._lock:
                job = self._job
                arm, stage = self._label
            cpu: float | None = None
            if job is not None:
                try:
                    cpu = job.cpu_seconds()
                except HarnessError:
                    cpu = None
            with self._lock:
                self._samples.append(GpuSample(t=t, arm=arm, stage=stage, cpu_s=cpu, **fields))

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw in iter(self._proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            with self._lock:
                self._stderr_tail = (self._stderr_tail + [line])[-20:]

    def samples(self) -> list[GpuSample]:
        with self._lock:
            return list(self._samples)

    def stop(self) -> dict[str, Any]:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._stopped_by_harness = True
                self._proc.kill()
            self._proc.wait(timeout=15)
            for th in self._threads:
                th.join(timeout=15)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        samples = self.samples()
        ts = [s.t for s in samples]
        effective_hz = None
        max_gap_ms = None
        if len(ts) >= 2 and ts[-1] > ts[0]:
            effective_hz = (len(ts) - 1) / (ts[-1] - ts[0])
            max_gap_ms = max(b - a for a, b in zip(ts, ts[1:])) * 1000.0
        with self._lock:
            stderr_tail = list(self._stderr_tail)
            parse_errors = self._parse_errors
        return {
            "command": Path(self._command[0]).name,
            "query": NVSMI_QUERY,
            "requested_interval_ms": SAMPLE_INTERVAL_MS,
            "sample_count": len(samples),
            "parse_errors": parse_errors,
            "effective_hz": effective_hz,
            "max_gap_ms": max_gap_ms,
            "nvml_window_caveat": NVML_WINDOW_CAVEAT,
            "returncode": self._proc.returncode if self._proc is not None else None,
            "stopped_by_harness": self._stopped_by_harness,
            "stderr_tail": stderr_tail,
        }


# ---------------------------------------------------------------------------
# Live arm runner
# ---------------------------------------------------------------------------


def _settle_job(job: JobObject, grace_s: float = ORPHAN_SETTLE_S) -> int:
    """Count processes still in the job after the leader exits.

    ``wait()`` can return before the kernel drops exited members from the job list, so
    poll for ``grace_s``. Real stragglers persist past the window and are still reported.
    """
    deadline = time.monotonic() + grace_s
    count = job.active_process_count()
    while count and time.monotonic() < deadline:
        time.sleep(0.05)
        count = job.active_process_count()
    return count


def run_arm(*, name: str, template: str, placeholders: Mapping[str, str], sampler: TelemetrySampler,
            arm_dir: Path, timeout_s: float, settle_s: float = POST_RELEASE_SETTLE_S) -> dict[str, Any]:
    argv = build_arm_argv(template, placeholders)
    arm_dir.mkdir(parents=True, exist_ok=False)
    job = JobObject()
    events: list[dict[str, Any]] = []
    lock = threading.Lock()
    open_stages: list[str] = []  # nested START/END: the label is the innermost open stage
    logs = {
        "stdout": (arm_dir / "stdout.log").open("w", encoding="utf-8", errors="replace"),
        "stderr": (arm_dir / "stderr.log").open("w", encoding="utf-8", errors="replace"),
    }
    try:
        sampler.attach_job(job)
        sampler.set_label(name, "")
        t_spawn = sampler.mark()
        proc = subprocess.Popen(argv, cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, creationflags=_CREATE_NO_WINDOW)
        try:
            job.assign_pid(proc.pid)
        except HarnessError:
            proc.kill()
            proc.wait(timeout=15)
            raise

        def pump(stream: Any, stream_name: str) -> None:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                logs[stream_name].write(line + "\n")
                parsed = parse_marker(line)
                if parsed is None:
                    continue
                kind, stage, frames = parsed
                t = sampler.mark()
                try:
                    cpu: float | None = job.cpu_seconds()
                except HarnessError:  # the job handle is gone after a timeout; the marker is still recorded
                    cpu = None
                with lock:
                    events.append({"kind": kind, "stage": stage, "frames": frames, "t": t, "cpu_s": cpu,
                                   "stream": stream_name})
                    sampler.set_label(name, apply_stage_marker(open_stages, kind, stage))

        readers = [threading.Thread(target=pump, args=(proc.stdout, "stdout"), daemon=True),
                   threading.Thread(target=pump, args=(proc.stderr, "stderr"), daemon=True)]
        for th in readers:
            th.start()
        try:
            returncode = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            job.close()  # KILL_ON_JOB_CLOSE reaps the whole tree, including FFmpeg and inference workers
            proc.wait(timeout=30)
            for th in readers:
                th.join(timeout=5)
            raise HarnessError(f"arm {name!r} exceeded timeout of {timeout_s} s; process tree killed") from exc
        t_exit = sampler.mark()
        for th in readers:
            th.join(timeout=60)
        orphans = _settle_job(job)
        cpu_total = job.cpu_seconds()
        peak_job_bytes = job.peak_memory_bytes()
        job.close()
        # Let the driver release VRAM before the post-release sample is taken; the sampler keeps running.
        if settle_s > 0:
            time.sleep(settle_s)
        t_settled = sampler.mark()
    finally:
        sampler.attach_job(None)
        sampler.set_label("", "")
        for handle in logs.values():
            handle.close()
        job.close()

    stages, problems = pair_stages(events)
    return {
        "name": name,
        "argv": argv,
        "exit_code": returncode,
        "t_spawn": t_spawn,
        "t_exit": t_exit,
        "t_settled": t_settled,
        "post_release_settle_s": settle_s,
        "wall_time_s": t_exit - t_spawn,
        "cpu_seconds_total": cpu_total,
        "job_peak_memory_mb": peak_job_bytes / (1024 * 1024),
        "orphan_processes_at_exit": orphans,
        "stages_raw": stages,
        "marker_problems": problems,
        "marker_event_count": len(events),
        "stdout_log": str(arm_dir / "stdout.log"),
        "stderr_log": str(arm_dir / "stderr.log"),
    }


def build_arm_summary(arm_raw: Mapping[str, Any], samples: Sequence[GpuSample], idle_vram_mb: float | None,
                      ncpu: int) -> dict[str, Any]:
    wall = arm_raw["wall_time_s"]
    stage_rows = []
    for st in arm_raw["stages_raw"]:
        elapsed = st["t_end"] - st["t_start"]
        cpu_delta = None
        if st["cpu_start"] is not None and st["cpu_end"] is not None:
            cpu_delta = st["cpu_end"] - st["cpu_start"]
        stats = window_stats(samples, st["t_start"], st["t_end"], idle_vram_mb=idle_vram_mb,
                             cpu_s=cpu_delta, elapsed_s=elapsed, ncpu=ncpu)
        stage_rows.append({"name": st["name"], "elapsed_s": elapsed, "frames": st["frames"],
                           "fps": safe_div(st["frames"], elapsed), **stats})
    whole = window_stats(samples, arm_raw["t_spawn"], arm_raw["t_exit"], idle_vram_mb=idle_vram_mb,
                         cpu_s=arm_raw["cpu_seconds_total"], elapsed_s=wall, ncpu=ncpu,
                         after_t=arm_raw["t_settled"])
    whole["job_peak_memory_mb"] = arm_raw["job_peak_memory_mb"]
    whole["post_release_settle_s"] = arm_raw["post_release_settle_s"]
    frames = [st["frames"] for st in stage_rows if st["frames"]]
    return {
        "name": arm_raw["name"],
        "source": "live_arm",
        "argv": arm_raw["argv"],
        "exit_code": arm_raw["exit_code"],
        "wall_time_s": wall,
        "frames": max(frames) if frames else None,
        "frames_source": "max stage END frames=<n>" if frames else None,
        "stages": stage_rows,
        "telemetry": whole,
        "markers": {"event_count": arm_raw["marker_event_count"], "problems": arm_raw["marker_problems"],
                    "paired": not arm_raw["marker_problems"]},
        "orphan_processes_at_exit": arm_raw["orphan_processes_at_exit"],
        "stdout_log": arm_raw["stdout_log"],
        "stderr_log": arm_raw["stderr_log"],
    }


# ---------------------------------------------------------------------------
# Quality coupling (ffprobe, libvmaf, psnr, face_gate)
# ---------------------------------------------------------------------------

_COLOR_FLAGS = (("color_space", "-colorspace"), ("color_primaries", "-color_primaries"),
                ("color_transfer", "-color_trc"), ("color_range", "-color_range"))


def _run(argv: Sequence[str], *, cwd: Path | None = None, timeout: float = 7200) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), cwd=str(cwd) if cwd else None, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
                          encoding="utf-8", errors="replace", creationflags=_CREATE_NO_WINDOW)


def probe_video(path: Path) -> dict[str, Any]:
    """Decoded frame count plus stream properties. Counts by decoding, not container metadata."""
    proc = _run([FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height,pix_fmt,color_space,color_primaries,color_transfer,color_range,nb_read_frames",
                 "-of", "json", str(path)])
    if proc.returncode != 0:
        raise HarnessError(f"ffprobe failed for {path}: {proc.stderr.strip()[-300:]}")
    stream = json.loads(proc.stdout)["streams"][0]
    return {
        "path": str(path),
        "frames": int(stream["nb_read_frames"]),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "pix_fmt": stream.get("pix_fmt"),
        "color": {k: stream.get(k) for k in ("color_space", "color_primaries", "color_transfer", "color_range")},
    }


def _vmaf_lavfi(frames: int, threads: int) -> str:
    return (f"[0:v]trim=end_frame={frames},setpts=PTS-STARTPTS[d];"
            f"[1:v]trim=end_frame={frames},setpts=PTS-STARTPTS[r];"
            f"[d][r]libvmaf=log_fmt=json:log_path=vmaf.json:n_threads={threads}")


def compute_vmaf(distorted: Path, reference: Path, frames: int, workdir: Path, threads: int) -> dict[str, Any]:
    """Streaming libvmaf over the first ``frames`` frames. ``mean`` is None on any failure."""
    argv = [FFMPEG, "-hide_banner", "-nostats", "-loglevel", "error", "-y", "-i", str(distorted), "-i",
            str(reference), "-lavfi", _vmaf_lavfi(frames, threads), "-f", "null", "-"]
    proc = _run(argv, cwd=workdir)
    if proc.returncode != 0:
        return {"mean": None, "frames": None, "error": proc.stderr.strip()[-400:] or f"exit {proc.returncode}"}
    log = workdir / "vmaf.json"
    if not log.is_file():
        return {"mean": None, "frames": None, "error": "libvmaf wrote no log"}
    data = json.loads(log.read_text(encoding="utf-8"))
    mean = data.get("pooled_metrics", {}).get("vmaf", {}).get("mean")
    return {"mean": float(mean) if mean is not None else None, "frames": len(data.get("frames", [])),
            "error": None if mean is not None else "pooled vmaf mean missing"}


_PSNR_RE = re.compile(r"psnr_avg:(inf|-?[0-9.]+)")


def parse_psnr_stats(text: str) -> dict[str, Any]:
    values = [m.group(1) for m in _PSNR_RE.finditer(text)]
    finite = [float(v) for v in values if v != "inf"]
    return {"psnr_avg_mean": _mean(finite), "inf_frames": sum(1 for v in values if v == "inf"),
            "frames": len(values), "error": None if values else "no psnr rows"}


def compute_psnr(distorted: Path, reference: Path, frames: int, workdir: Path) -> dict[str, Any]:
    lavfi = (f"[0:v]trim=end_frame={frames},setpts=PTS-STARTPTS[d];"
             f"[1:v]trim=end_frame={frames},setpts=PTS-STARTPTS[r];"
             f"[d][r]psnr=stats_file=psnr.txt")
    argv = [FFMPEG, "-hide_banner", "-nostats", "-loglevel", "error", "-y", "-i", str(distorted), "-i",
            str(reference), "-lavfi", lavfi, "-f", "null", "-"]
    proc = _run(argv, cwd=workdir)
    if proc.returncode != 0:
        return {"psnr_avg_mean": None, "inf_frames": None, "frames": None, "error": proc.stderr.strip()[-400:]}
    stats = workdir / "psnr.txt"
    if not stats.is_file():
        return {"psnr_avg_mean": None, "inf_frames": None, "frames": None, "error": "psnr wrote no stats"}
    return parse_psnr_stats(stats.read_text(encoding="utf-8"))


def _lossless_trim(src: Path, dst: Path, frames: int, probe: Mapping[str, Any]) -> dict[str, Any]:
    """Lossless (qp 0) trim to ``frames`` video frames. Pixels are preserved; colour tags are copied."""
    # -fps_mode passthrough keeps every decoded frame on VFR sources instead of duplicating or dropping frames.
    argv = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0",
            "-frames:v", str(frames), "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast",
            "-qp", "0"]
    if probe.get("pix_fmt"):
        argv += ["-pix_fmt", probe["pix_fmt"]]
    for key, flag in _COLOR_FLAGS:
        value = probe["color"].get(key)
        if value and value not in ("unknown", "unspecified"):
            argv += [flag, value]
    argv.append(str(dst))
    proc = _run(argv)
    if proc.returncode != 0:
        raise HarnessError(f"lossless trim failed for {src.name}: {proc.stderr.strip()[-300:]}")
    got = probe_video(dst)["frames"]
    if got != frames:
        raise HarnessError(f"lossless trim of {src.name} produced {got} frames, expected {frames}")
    return {"path": str(dst), "frames": got}


def build_face_gate_argv(original: Path, mosaic: Path, restored: Path, out_dir: Path, *,
                         yunet: str | None = None, embedder: str | None = None,
                         python: str | None = None) -> list[str]:
    # face_gate uses package-relative imports, so it must run as a module from the repo root.
    argv = [python or sys.executable, "-m", FACE_GATE_MODULE, "--original", str(original),
            "--mosaic", str(mosaic), "--restored", str(restored), "--out-dir", str(out_dir), "--seams", ""]
    if yunet:
        argv += ["--yunet", yunet]
    if embedder:
        argv += ["--embedder", embedder]
    return argv


def run_face_gate(argv: Sequence[str], out_dir: Path) -> dict[str, Any]:
    """Exit 0 = pass, 1 = gate fail (both print JSON). Any other exit is a harness error."""
    proc = _run(argv, cwd=REPO_ROOT)
    if proc.returncode not in (0, 1):
        raise HarnessError(f"face_gate harness error (exit {proc.returncode}): "
                           f"{proc.stdout[-300:]} {proc.stderr[-300:]}")
    try:
        printed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise HarnessError(f"face_gate printed no JSON verdict: {exc}") from exc
    return {
        "exit_code": proc.returncode,
        "pass": proc.returncode == 0,
        "verdict": printed.get("verdict"),
        "failed_checks": printed.get("failed_checks"),
        "frames_evaluated": printed.get("frames_evaluated"),
        "identity_model": printed.get("identity_model"),
        "report": printed.get("report"),
        "out_dir": str(out_dir),
    }


def run_quality(*, output: Path, ground_truth: Path, mosaic: Path, qdir: Path, yunet: str | None,
                embedder: str | None, vmaf_threads: int, min_vmaf: float = DEFAULT_MIN_VMAF) -> dict[str, Any]:
    qdir.mkdir(parents=True, exist_ok=False)
    if not output.is_file():
        return {"enabled": True, "pass": False, "error": f"restored output missing: {output}", "min_vmaf": min_vmaf,
                "gates": {"restored_frames_equal_mosaic": False, "vmaf_not_none": False,
                          "vmaf_mean_at_least_min": False, "face_gate_pass": False}}
    p_gt = probe_video(ground_truth)
    p_mos = probe_video(mosaic)
    p_res = probe_video(output)
    common = min(p_gt["frames"], p_mos["frames"], p_res["frames"])
    frame_gate = p_res["frames"] == p_mos["frames"] and p_mos["frames"] > 0
    vmaf = compute_vmaf(output, ground_truth, common, qdir, vmaf_threads)
    psnr = compute_psnr(output, ground_truth, common, qdir)
    vmaf_gate = vmaf["mean"] is not None and vmaf.get("frames") == common
    # A real floor: a 0.0 mean is a measured failure, not a pass, and a missing mean never passes.
    vmaf_floor_gate = vmaf["mean"] is not None and float(vmaf["mean"]) >= min_vmaf

    aligned: dict[str, Path] = {}
    for key, src, probe in (("original", ground_truth, p_gt), ("mosaic", mosaic, p_mos),
                            ("restored", output, p_res)):
        if probe["frames"] == common:
            aligned[key] = src
        else:
            dst = qdir / f"aligned_{key}_{common}f.mp4"
            _lossless_trim(src, dst, common, probe)
            aligned[key] = dst
    face = run_face_gate(build_face_gate_argv(aligned["original"], aligned["mosaic"], aligned["restored"],
                                              qdir / "face_gate", yunet=yunet, embedder=embedder),
                         qdir / "face_gate")
    gates = {
        "restored_frames_equal_mosaic": frame_gate,
        "vmaf_not_none": vmaf_gate,
        "vmaf_mean_at_least_min": vmaf_floor_gate,
        "face_gate_pass": face["pass"],
    }
    return {
        "enabled": True,
        "frame_note": QUALITY_FRAME_NOTE,
        "ground_truth": {"path": str(ground_truth), "frames": p_gt["frames"]},
        "mosaic": {"path": str(mosaic), "frames": p_mos["frames"]},
        "restored": {"path": str(output), "frames": p_res["frames"]},
        "common_frames": common,
        "offset": 0,
        "min_vmaf": min_vmaf,
        "vmaf": vmaf,
        "psnr": psnr,
        "face_gate": face,
        "gates": gates,
        "pass": all(gates.values()),
    }


# ---------------------------------------------------------------------------
# Orchestration, gates, outputs
# ---------------------------------------------------------------------------


def _gate(name: str, scope: str, passed: bool, detail: Any = None) -> dict[str, Any]:
    return {"name": name, "scope": scope, "pass": bool(passed), "detail": detail}


def evaluate_gates(arms: Sequence[Mapping[str, Any]], baseline_check: Mapping[str, Any] | None, *,
                   allow_no_stage_markers: bool = False) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    for arm in arms:
        tel = arm["telemetry"]
        gates.append(_gate("arm_exit_code_zero", arm["name"], arm["exit_code"] == 0, arm["exit_code"]))
        # Zero markers means nothing was proven about stages, so it fails unless explicitly allowed.
        event_count = arm["markers"].get("event_count", 0)
        markers_ok = bool(arm["markers"]["paired"]) and (event_count > 0 or allow_no_stage_markers)
        gates.append(_gate("stage_markers_paired", arm["name"], markers_ok,
                           {"problems": arm["markers"]["problems"], "event_count": event_count,
                            "allow_no_stage_markers": allow_no_stage_markers}))
        out = arm.get("output") or {}
        output_ok = out.get("exists") is True and bool(out.get("frames"))
        gates.append(_gate("restored_output_valid", arm["name"], output_ok,
                           {"exists": out.get("exists"), "frames": out.get("frames"),
                            "probe_error": out.get("probe_error")}))
        gates.append(_gate("no_orphan_processes_at_exit", arm["name"], arm["orphan_processes_at_exit"] == 0,
                           arm["orphan_processes_at_exit"]))
        cap = tel.get("rtx3060_simulated_cap_pass")
        gates.append(_gate("rtx3060_simulated_cap", arm["name"], cap is True,
                           {"peak_vram_delta_mb": tel.get("peak_vram_delta_mb"), "limit_mb": SIMULATED_CAP_MB,
                            "cap_mode": CAP_MODE}))
        q = arm.get("quality")
        if q is not None:
            if q.get("error"):
                gates.append(_gate("quality_ran", arm["name"], False, q["error"]))
            for gate_name, passed in q.get("gates", {}).items():
                gates.append(_gate(gate_name, arm["name"], passed))
    if baseline_check is not None:
        gates.append(_gate("baseline_input_matches_mosaic", "baseline", baseline_check["pass"], baseline_check))
    return gates


def _fmt(value: Any, nd: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{nd}f}"
    return str(value)


def build_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# Pipeline performance benchmark: {report['label']}",
        "",
        f"Verdict: **{report['verdict']}** (exit {report['exit_code']}). Schema `{SCHEMA}`.",
        "",
        "## Before vs After",
        "",
        "| Comparison | Baseline wall s | After wall s | Speedup x | Wall saved s | Baseline fps | After fps | "
        "Projected 50k h (baseline) | Projected 50k h (after) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cmp_ in report["comparisons"]:
        proj = cmp_["projected_50k_restored_hours"]
        lines.append(
            f"| {cmp_['baseline']} vs {cmp_['after']} | {_fmt(cmp_['baseline_wall_time_s'])} | "
            f"{_fmt(cmp_['after_wall_time_s'])} | {_fmt(cmp_['speedup_x'], 3)} | "
            f"{_fmt(cmp_['wall_time_saved_s'])} | {_fmt(cmp_['baseline_fps'], 3)} | "
            f"{_fmt(cmp_['after_fps'], 3)} | {_fmt(proj['baseline'])} | {_fmt(proj['after'])} |")
    lines += ["", "Projected 50k hours is a linear projection, not a measurement. See `assumptions` in the JSON.", "",
              "## Per-stage (live arms)", "",
              "| Arm | Stage | Elapsed s | FPS | GPU mean % | GPU p10/p50/p90 % | Time >70% | CPU % of total | "
              "Peak VRAM MB | Delta MB | VRAM after release MB | SM MHz mean | Throttle |",
              "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm in report["arms"]:
        for st in arm["stages"]:
            lines.append(
                f"| {arm['name']} | {st['name']} | {_fmt(st['elapsed_s'])} | {_fmt(st['fps'], 3)} | "
                f"{_fmt(st['gpu_util_mean_pct'], 1)} | "
                f"{_fmt(st['gpu_util_p10_pct'], 1)}/{_fmt(st['gpu_util_p50_pct'], 1)}/"
                f"{_fmt(st['gpu_util_p90_pct'], 1)} | {_fmt(st['gpu_pct_time_above_70'], 1)} | "
                f"{_fmt(st['cpu_util_mean_pct'], 1)} | {_fmt(st['peak_vram_mb'], 0)} | "
                f"{_fmt(st['peak_vram_delta_mb'], 0)} | {_fmt(st['vram_after_release_mb'], 0)} | "
                f"{_fmt(st['clocks_sm_mean_mhz'], 0)} | {', '.join(st['throttle_reasons']) or 'none'} |")
    baseline = report.get("baseline") or {}
    if baseline.get("source") == "baseline_json":
        lines += ["", "## Baseline JSON stages (no GPU telemetry in source)", "",
                  "| Stage | Elapsed s | FPS | Frames |", "|---|---:|---:|---:|"]
        for st in baseline.get("stages", []):
            lines.append(f"| {st['name']} | {_fmt(st['elapsed_s'])} | {_fmt(st['fps'], 3)} | "
                         f"{_fmt(st['frames'], 0)} |")
    lines += ["", "## Gates", "", "| Scope | Gate | Result |", "|---|---|---|"]
    for g in report["gates"]:
        lines.append(f"| {g['scope']} | {g['name']} | {'PASS' if g['pass'] else 'FAIL'} |")
    lines += ["", "## Caveats", ""]
    lines += [f"- {c}" for c in report["caveats"]]
    return "\n".join(lines) + "\n"


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Validate every CLI input and safe path before any run directory or GPU work."""
    arms = parse_arm_specs(args.arm or [])
    inputs: dict[str, Path | None] = {"mosaic": None, "ground_truth": None, "baseline_json": None}
    for key, raw in (("mosaic", args.mosaic_input), ("ground_truth", args.ground_truth),
                     ("baseline_json", args.baseline_json)):
        if raw is None:
            continue
        path = validate_local_path(raw, label=f"--{key.replace('_', '-')}")
        if not path.is_file():
            raise UsageError(f"input file not found: {path}")
        inputs[key] = path
    if not arms and inputs["baseline_json"] is None:
        raise UsageError("provide at least one --arm NAME=COMMAND or a --baseline-json")
    if not arms and not args.baseline_only:
        raise UsageError("a --baseline-json with zero --arm arguments is refused; pass --baseline-only to report "
                         "the baseline alone (verdict BASELINE_ONLY, never PASS)")
    if args.baseline_only and arms:
        raise UsageError("--baseline-only takes no --arm arguments")
    if args.baseline_only and inputs["baseline_json"] is None:
        raise UsageError("--baseline-only requires --baseline-json")
    if args.baseline_only and args.run_quality_gates:
        raise UsageError("--baseline-only has no live arm, so --run-quality-gates does not apply")
    if args.run_quality_gates and (inputs["ground_truth"] is None or inputs["mosaic"] is None):
        raise UsageError("--run-quality-gates requires --ground-truth and --mosaic-input")
    if args.baseline_arm and args.baseline_arm not in {n for n, _ in arms}:
        raise UsageError(f"--baseline-arm {args.baseline_arm!r} is not one of the --arm names")
    if args.idle_seconds < 0 or args.arm_timeout_s <= 0 or args.vmaf_threads < 1:
        raise UsageError("--idle-seconds must be >= 0, --arm-timeout-s > 0, --vmaf-threads >= 1")
    if args.settle_s < 0:
        raise UsageError("--settle-s must be >= 0")
    if args.gpu_index < 0:
        raise UsageError("--gpu-index must be >= 0")
    if not math.isfinite(args.min_vmaf) or not 0.0 <= args.min_vmaf <= 100.0:
        raise UsageError("--min-vmaf must be a finite value in [0, 100]")
    input_parents = tuple(p.parent for p in inputs.values() if p is not None)
    write_roots = forbidden_write_roots(extra=input_parents)
    base = validate_local_path(args.output_dir or DEFAULT_OUTPUT_BASE, label="--output-dir")
    assert_writable(base, label="output base", roots=write_roots)
    return {"arms": arms, "inputs": inputs, "write_roots": write_roots, "base": base}


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if os.name != "nt":
        raise HarnessError("pipeline performance benchmark must run on Windows (Job Object and nvidia-smi).")
    prep = prepare(args)
    inputs = prep["inputs"]
    run_dir = new_run_dir_path(prep["base"])
    assert_writable(run_dir, label="run dir", roots=prep["write_roots"])
    run_dir.mkdir(parents=True, exist_ok=False)
    ncpu = os.cpu_count() or 1
    created = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    sampler = TelemetrySampler(sampler_command(gpu_index=args.gpu_index))
    try:
        gpu = query_gpu_identity(gpu_index=args.gpu_index)
        mosaic_probe = probe_video(inputs["mosaic"]) if inputs["mosaic"] else None
        gt_probe = probe_video(inputs["ground_truth"]) if inputs["ground_truth"] else None
        sampler.start()
        idle_t0 = sampler.mark()
        time.sleep(args.idle_seconds)
        idle_t1 = sampler.mark()
        idle_samples = [s for s in sampler.samples() if idle_t0 <= s.t <= idle_t1]
        idle_vram = idle_vram_from(sampler.samples(), idle_t0, idle_t1)
        if not idle_samples or idle_vram is None:
            raise HarnessError("nvidia-smi produced no VRAM samples during the idle window; "
                               f"stderr tail: {sampler.summary()['stderr_tail']}")
        arm_raws: list[dict[str, Any]] = []
        for name, template in prep["arms"]:
            output = run_dir / name / f"{name}.restored.mp4"
            placeholders = {"run_dir": str(run_dir), "output": str(output)}
            if inputs["mosaic"] is not None:
                placeholders["mosaic"] = str(inputs["mosaic"])
            if inputs["ground_truth"] is not None:
                placeholders["ground_truth"] = str(inputs["ground_truth"])
            arm_raws.append(run_arm(name=name, template=template, placeholders=placeholders, sampler=sampler,
                                    arm_dir=run_dir / name, timeout_s=args.arm_timeout_s,
                                    settle_s=args.settle_s))
        sampler_summary = sampler.stop()
    finally:
        if sampler.running:
            sampler.stop()

    samples = sampler.samples()
    idle_summary = {"idle_vram_mb": idle_vram, "idle_window_s": args.idle_seconds,
                    "idle_sample_count": len(idle_samples)}
    arms = [build_arm_summary(raw, samples, idle_vram, ncpu) for raw in arm_raws]
    for arm in arms:
        # Each live arm must prove its own output decodes; its frames come from its markers or its output only.
        output = run_dir / arm["name"] / f"{arm['name']}.restored.mp4"
        arm["output"] = describe_output(output)
        reconcile_arm_frames(arm, arm["output"])

    baseline_check = None
    baseline: dict[str, Any] | None = None
    if inputs["baseline_json"] is not None:
        baseline = load_baseline_json(inputs["baseline_json"])
        if inputs["mosaic"] is not None:
            baseline_check = baseline_input_matches_mosaic(baseline, inputs["mosaic"])
    comparisons: list[dict[str, Any]] = []
    if baseline is not None:
        comparisons = [compare_runs(baseline, arm) for arm in arms]
    elif arms:
        before_name = args.baseline_arm or arms[0]["name"]
        before = next(a for a in arms if a["name"] == before_name)
        baseline = {**before, "source": "live_arm"}
        comparisons = [compare_runs(before, arm) for arm in arms if arm["name"] != before_name]

    if args.run_quality_gates:
        for arm in arms:
            arm["quality"] = run_quality(
                output=run_dir / arm["name"] / f"{arm['name']}.restored.mp4",
                ground_truth=inputs["ground_truth"], mosaic=inputs["mosaic"],
                qdir=run_dir / arm["name"] / "quality", yunet=args.yunet, embedder=args.embedder,
                vmaf_threads=args.vmaf_threads, min_vmaf=args.min_vmaf)

    gates = evaluate_gates(arms, baseline_check, allow_no_stage_markers=args.allow_no_stage_markers)
    passed = all(g["pass"] for g in gates)
    verdict = verdict_for(passed=passed, baseline_only=args.baseline_only)
    caveats = [NVML_WINDOW_CAVEAT, JOB_ASSIGN_CAVEAT, CPU_CAVEAT, f"{CAP_MODE}: {CAP_NOTE}",
               "Projection is linear: " + "; ".join(PROJECTION_ASSUMPTIONS[1:3]) + "."]
    if args.run_quality_gates:
        caveats.append(QUALITY_FRAME_NOTE)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "label": args.label or run_dir.name,
        "created_utc": created,
        "run_dir": str(run_dir),
        "host": {"platform": sys.platform, "gpu": gpu, "logical_cpus": ncpu, "python": sys.version.split()[0]},
        "sampler": sampler_summary,
        "idle": idle_summary,
        "inputs": {k: ({"path": str(v), "sha256": sha256_file(v)} if v else None) for k, v in inputs.items()},
        "mosaic_probe": mosaic_probe,
        "ground_truth_probe": gt_probe,
        "baseline": baseline,
        "arms": arms,
        "comparisons": comparisons,
        "gates": gates,
        "verdict": verdict,
        "exit_code": EXIT_PASS if passed else EXIT_GATES_FAILED,
        "caveats": caveats,
    }
    csv_header = ["t_s", "arm", "stage", "util_gpu_pct", "util_mem_pct", "mem_used_mb", "power_w",
                  "sm_clock_mhz", "throttle_hex", "job_cpu_s"]
    csv_rows = [[round(s.t - idle_t0, 4), s.arm, s.stage, s.util_gpu, s.util_mem, s.mem_used_mb, s.power_w,
                 s.sm_clock_mhz, s.throttle_hex, None if s.cpu_s is None else round(s.cpu_s, 4)] for s in samples]
    csv_path = run_dir / "telemetry_10hz.csv.gz"
    json_path = run_dir / "pipeline_perf.json"
    md_path = run_dir / "pipeline_perf.md"
    report["report_paths"] = {"json": str(json_path), "markdown": str(md_path), "telemetry_csv_gz": str(csv_path)}
    write_gzip_csv_atomic(csv_path, csv_header, csv_rows)
    write_json_atomic(json_path, report)
    write_text_atomic(md_path, build_markdown(report))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P2-F 10 Hz GPU/CPU/VRAM Before-vs-After benchmark with quality gates.")
    parser.add_argument("--arm", action="append", metavar="NAME=COMMAND",
                        help="live arm. Placeholders: {mosaic} {ground_truth} {output} {run_dir}. Repeatable.")
    parser.add_argument("--baseline-arm", default=None,
                        help="arm name to use as Before when no --baseline-json is given (default: first --arm)")
    parser.add_argument("--baseline-json", default=None, help="existing run JSON to use as Before")
    parser.add_argument("--baseline-only", action="store_true",
                        help="required when --baseline-json has no --arm: reports the baseline alone, "
                             "verdict BASELINE_ONLY (never PASS)")
    parser.add_argument("--allow-no-stage-markers", action="store_true",
                        help="let an arm with zero NIRMAL_STAGE markers pass stage_markers_paired")
    parser.add_argument("--gpu-index", type=int, default=0, help="nvidia-smi GPU index (passed as -i)")
    parser.add_argument("--min-vmaf", type=float, default=DEFAULT_MIN_VMAF,
                        help=f"VMAF pooled-mean floor for --run-quality-gates (default {DEFAULT_MIN_VMAF})")
    parser.add_argument("--settle-s", type=float, default=POST_RELEASE_SETTLE_S,
                        help="seconds to wait after each arm exits before the post-release VRAM sample")
    parser.add_argument("--mosaic-input", dest="mosaic_input", default=None, help="degraded input video")
    parser.add_argument("--ground-truth", dest="ground_truth", default=None, help="clean reference video")
    parser.add_argument("--run-quality-gates", action="store_true",
                        help="per live arm: frame-count check, streaming VMAF/PSNR and scripts/proof/face_gate.py")
    parser.add_argument("--output-dir", default=None,
                        help=f"base directory for a unique run dir (default: {DEFAULT_OUTPUT_BASE})")
    parser.add_argument("--label", default=None, help="label stored in the report")
    parser.add_argument("--idle-seconds", type=float, default=2.0, help="idle VRAM window before arms")
    parser.add_argument("--arm-timeout-s", type=float, default=7200.0, help="per-arm wall-clock limit")
    parser.add_argument("--vmaf-threads", type=int, default=4)
    parser.add_argument("--yunet", default=None, help="passed to face_gate.py --yunet")
    parser.add_argument("--embedder", default=None, help="passed to face_gate.py --embedder")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    try:
        report = run_benchmark(args)
    except UsageError as exc:
        print(json.dumps({"error": {"code": "usage", "message": str(exc)}}, indent=2))
        return EXIT_USAGE
    except HarnessError as exc:
        print(json.dumps({"error": {"code": "harness", "message": str(exc)}}, indent=2))
        return EXIT_HARNESS_ERROR
    except Exception as exc:  # noqa: BLE001 - every unexpected failure is a harness error, reported with its type
        print(json.dumps({"error": {"code": "unexpected", "type": type(exc).__name__, "message": str(exc)}},
                         indent=2))
        return EXIT_HARNESS_ERROR
    print(json.dumps({
        "verdict": report["verdict"],
        "exit_code": report["exit_code"],
        "failed_gates": [f"{g['scope']}:{g['name']}" for g in report["gates"] if not g["pass"]],
        "report": report["report_paths"],
    }, indent=2))
    return report["exit_code"]


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
