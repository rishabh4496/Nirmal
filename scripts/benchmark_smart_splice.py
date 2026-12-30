"""Real-media speedup and memory benchmark: smart GOP splice vs full re-encode.

Synthesizes a real closed-GOP 1080p 24 fps clip (H.264 by default, optionally
HEVC in MP4 and MKV) with a real AAC 48 kHz stereo track. Dirty GOPs are picked
evenly across the clip (12 of 50 GOPs by default, 288 of 1200 frames). Each dirty
frame gets a deterministic synthetic replacement frame. Both arms run through the
real ``nirmal.muxer.frame_mux.mux_video_with_replacements`` with a bounded
``ReplacementFrameStore``:

  baseline  ``splice_mode="full_reencode"`` (when the muxer supports it)
  smart     ``splice_mode="smart_gop"``     (when the muxer supports it)

Each arm runs one cold run plus N warm runs. The report gives the warm median
and the ratio ``baseline_warm_median_s / smart_warm_median_s``. Nothing is mocked.
Outputs are verified with ffprobe, PyAV packet inspection, and a full FFmpeg
decode (the seam decode gate). If this worktree's ``FrameMuxConfig`` has no
``splice_mode`` field, the smart arm is recorded as ``unsupported`` and the
overall gate fails. The smart arm is never faked.

Exit codes:
  0  Report written. Read ``overall`` for the gate verdict (PASSED / FAILED).
  1  Harness error (missing tool, fixture or mux crash, unexpected exception).
  2  CLI or safe-path validation error.

Read-only guards: ``--output-json`` and ``--work-dir`` must not resolve inside
``F:\\kukkiri``, ``nirmal-core\\models``, or ``models``.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import datetime as dt
import hashlib
import json
import multiprocessing
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = REPO_ROOT / "nirmal-core"
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

import av  # noqa: E402
import numpy as np  # noqa: E402
from nirmal.muxer.frame_mux import (  # noqa: E402
    FrameMuxConfig,
    FrameMuxStatus,
    ReplacementFrameStore,
    mux_video_with_replacements,
)

SCHEMA = "nirmal.smart_splice_benchmark/1"
GOP_SIZE = 24
FPS = 24
DEFAULT_FRAMES = 1200
DEFAULT_DIRTY_GOPS = 12
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_RUNS = 3
ENCODERS = ("libx264", "h264_nvenc")
HEVC_ENCODER_FOR = {"libx264": "libx265", "h264_nvenc": "hevc_nvenc"}
ENCODER_OPTIONS = {
    "libx264": (("preset", "medium"), ("crf", "16")),
    "libx265": (("preset", "medium"), ("crf", "16")),
    "h264_nvenc": (("preset", "p5"), ("rc", "constqp"), ("qp", "16")),
    "hevc_nvenc": (("preset", "p5"), ("rc", "constqp"), ("qp", "16")),
}
VARIANTS = {"h264_mp4": ("h264", "mp4"), "hevc_mp4": ("hevc", "mp4"), "hevc_mkv": ("hevc", "mkv")}
# One AAC frame is 1024 samples, which is 0.02133 s at 48 kHz.
AUDIO_VIDEO_DELTA_MAX_S = 0.02133
REPLACEMENT_CACHE_FRAMES = 16
EXIT_PASS = 0
EXIT_HARNESS_ERROR = 1
EXIT_USAGE = 2
RUN_DIR_PREFIX = "smart_splice_"
DEFAULT_WORK_BASE = REPO_ROOT / "temp" / "smart-splice-bench"
DEFAULT_KUKKIRI_ROOT = Path(r"F:\kukkiri")
UNSUPPORTED_REASON = "smart_splice_unsupported: this worktree's FrameMuxConfig has no splice_mode field"
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]{1,31}://")
_START_CODE_RE = re.compile(rb"\x00\x00\x01")
_H264_STRIP_TYPES = frozenset({6, 7, 8, 9, 12})  # SEI, SPS, PPS, AUD, filler
_HEVC_STRIP_TYPES = frozenset({32, 33, 34, 35, 38, 39, 40})  # VPS, SPS, PPS, AUD, FD, SEI
_GATE_KEYS = ("frame_count", "audio", "packet_identity", "seam_decode")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class SafePathError(ValueError):
    """Raised when a CLI path resolves inside a forbidden read-only root."""


class HarnessError(RuntimeError):
    """Raised when a fixture or environment precondition fails."""


# ---------------------------------------------------------------------------
# CLI and run-config validation
# ---------------------------------------------------------------------------


def total_gops(frames: int) -> int:
    return frames // GOP_SIZE


def validate_run_config(*, frames: int, dirty_gops: int, width: int, height: int, runs: int) -> None:
    if frames <= 0 or frames % GOP_SIZE != 0:
        raise ValueError(f"frames must be a positive multiple of {GOP_SIZE} (whole GOPs); got {frames}")
    total = total_gops(frames)
    if not 1 <= dirty_gops <= total:
        raise ValueError(f"dirty_gops must be between 1 and {total}; got {dirty_gops}")
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError(f"width and height must be positive even integers; got {width}x{height}")
    if runs < 1:
        raise ValueError(f"runs must be at least 1 (the cold run); got {runs}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smart GOP splice vs full re-encode benchmark.")
    parser.add_argument("--output-json", required=True, help="Atomic JSON report path (must end in .json).")
    parser.add_argument("--work-dir", default=None, help="Parent for the per-run work directory.")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="Total frames (multiple of 24).")
    parser.add_argument("--dirty-gops", type=int, default=DEFAULT_DIRTY_GOPS, help="Evenly spaced dirty GOPs.")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Warm runs per arm (plus one cold run).")
    parser.add_argument("--encoder", choices=ENCODERS, default="libx264")
    parser.add_argument("--include-hevc", action="store_true", help="Also benchmark closed-GOP HEVC MP4 and MKV.")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep generated clips for inspection.")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_run_config(
            frames=args.frames,
            dirty_gops=args.dirty_gops,
            width=args.width,
            height=args.height,
            runs=args.runs,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return args


# ---------------------------------------------------------------------------
# Evenly spaced dirty GOPs and clean/dirty frame bookkeeping
# ---------------------------------------------------------------------------


def select_dirty_gops(total: int, dirty: int) -> list[int]:
    """Return ``dirty`` GOP indices spread evenly across ``total`` GOPs."""
    if not 1 <= dirty <= total:
        raise ValueError(f"dirty_gops must be between 1 and {total}; got {dirty}")
    return [(i * total) // dirty for i in range(dirty)]


def dirty_frame_indices(dirty_gops: Sequence[int], frames: int) -> list[int]:
    indices: list[int] = []
    for gop in dirty_gops:
        indices.extend(range(gop * GOP_SIZE, min((gop + 1) * GOP_SIZE, frames)))
    return sorted(indices)


def clean_frame_ranges(frames: int, dirty_gops: Sequence[int]) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` ranges of clean frames, with adjacent GOPs merged."""
    dirty = set(dirty_gops)
    ranges: list[tuple[int, int]] = []
    for gop in range(total_gops(frames)):
        if gop in dirty:
            continue
        start, end = gop * GOP_SIZE, (gop + 1) * GOP_SIZE - 1
        if ranges and ranges[-1][1] + 1 == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
    return ranges


# ---------------------------------------------------------------------------
# Safe paths (read-only F:\kukkiri and model directories)
# ---------------------------------------------------------------------------


def _canonical_path_str(path: str | Path) -> str:
    try:
        resolved = Path(path).expanduser().resolve(strict=False)
    except OSError:
        resolved = Path(os.path.abspath(str(path)))
    return os.path.normcase(os.path.abspath(str(resolved)))


def is_path_within(candidate: str | Path, root: str | Path) -> bool:
    cand = _canonical_path_str(candidate)
    base = _canonical_path_str(root)
    try:
        return os.path.commonpath([cand, base]) == base
    except ValueError:
        return False


def default_forbidden_roots(repo_root: Path = REPO_ROOT) -> tuple[Path, ...]:
    return (
        DEFAULT_KUKKIRI_ROOT,
        repo_root / "nirmal-core" / "models",
        repo_root / "models",
        repo_root / "reference" / "kukkiri",
    )


def _validate_local_path(raw: str | Path, *, label: str, forbidden_roots: Sequence[str | Path]) -> Path:
    text = str(raw).strip()
    if not text:
        raise SafePathError(f"{label} must not be empty.")
    if "\x00" in text or "\n" in text or "\r" in text:
        raise SafePathError(f"{label} contains forbidden control characters.")
    if _URI_SCHEME_RE.match(text):
        raise SafePathError(f"{label} must be a local filesystem path, not a URI: {text!r}")
    if text.startswith(("\\\\", "//")):
        raise SafePathError(f"{label} must not be a UNC/network path: {text!r}")
    resolved = Path(text).expanduser().resolve(strict=False)
    for root in forbidden_roots:
        if root is None or not str(root).strip():
            continue
        if is_path_within(resolved, root):
            raise SafePathError(f"{label} ({resolved}) must not reside inside read-only root ({root}).")
    return resolved


def validate_output_json_path(raw: str | Path, *, forbidden_roots: Sequence[str | Path] = ()) -> Path:
    resolved = _validate_local_path(raw, label="output_json", forbidden_roots=forbidden_roots)
    if resolved.suffix.casefold() != ".json":
        raise SafePathError(f"output_json must end with '.json'; got {resolved.name!r}")
    if resolved.exists() and resolved.is_dir():
        raise SafePathError(f"output_json points to an existing directory: {resolved}")
    return resolved


def validate_work_dir(raw: str | Path, *, forbidden_roots: Sequence[str | Path] = ()) -> Path:
    resolved = _validate_local_path(raw, label="work_dir", forbidden_roots=forbidden_roots)
    if resolved.exists() and not resolved.is_dir():
        raise SafePathError(f"work_dir points to an existing file: {resolved}")
    return resolved


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    encoded = json.dumps(payload, indent=2) + "\n"
    try:
        tmp_path.write_text(encoded, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Medians, warm/cold summary, speedup
# ---------------------------------------------------------------------------


def median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("median requires at least one value")
    return float(statistics.median(values))


def speedup_ratio(baseline_s: float, smart_s: float) -> float:
    if baseline_s <= 0 or smart_s <= 0:
        raise ValueError("speedup_ratio requires positive durations")
    return baseline_s / smart_s


def summarize_arm(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise ValueError("summarize_arm requires at least the cold run")
    warm = [dict(r) for r in runs[1:]]
    warm_median = median([float(r["wall_seconds"]) for r in warm]) if warm else None
    return {"cold": dict(runs[0]), "warm": warm, "warm_median_s": warm_median}


# ---------------------------------------------------------------------------
# NAL normalization (H.264 / HEVC) and packet digests
# ---------------------------------------------------------------------------


def _split_annexb(data: bytes) -> list[bytes]:
    matches = list(_START_CODE_RE.finditer(data))
    nals: list[bytes] = []
    for position, match in enumerate(matches):
        start = match.end()
        end = matches[position + 1].start() if position + 1 < len(matches) else len(data)
        nal = data[start:end].rstrip(b"\x00")
        if nal:
            nals.append(nal)
    return nals


def _split_length_prefixed(data: bytes, length_size: int) -> list[bytes]:
    nals: list[bytes] = []
    pos = 0
    while pos < len(data):
        if pos + length_size > len(data):
            raise ValueError("truncated NAL length prefix")
        size = int.from_bytes(data[pos : pos + length_size], "big")
        pos += length_size
        if size == 0 or pos + size > len(data):
            raise ValueError("invalid NAL unit length")
        nals.append(data[pos : pos + size])
        pos += size
    return nals


def _nal_units(packet: bytes, length_size: int) -> list[bytes]:
    if packet.startswith(b"\x00\x00\x01") or packet.startswith(b"\x00\x00\x00\x01"):
        return _split_annexb(packet)
    return _split_length_prefixed(packet, length_size)


def _nal_type(nal: bytes, codec: str) -> int:
    return (nal[0] & 0x1F) if codec == "h264" else ((nal[0] >> 1) & 0x3F)


def kept_nal_units(packet: bytes, *, codec: str, length_size: int = 4) -> list[bytes]:
    """Return the NAL units of one packet after dropping SPS/PPS/SEI/AUD (and VPS for HEVC)."""
    if codec not in ("h264", "hevc"):
        raise ValueError(f"unsupported codec for NAL normalization: {codec!r}")
    strip = _H264_STRIP_TYPES if codec == "h264" else _HEVC_STRIP_TYPES
    return [nal for nal in _nal_units(packet, length_size) if _nal_type(nal, codec) not in strip]


def raw_digest(packet: bytes) -> str:
    return hashlib.sha256(packet).hexdigest()


def normalized_digest(packet: bytes, *, codec: str, length_size: int = 4) -> str:
    digest = hashlib.sha256()
    for nal in kept_nal_units(packet, codec=codec, length_size=length_size):
        digest.update(len(nal).to_bytes(4, "big"))
        digest.update(nal)
    return digest.hexdigest()


def length_size_from_extradata(extradata: bytes | None, codec: str) -> int:
    """NAL length-prefix size from avcC (H.264) or hvcC (HEVC); 4 when unknown."""
    if not extradata:
        return 4
    if codec == "h264" and len(extradata) >= 5 and extradata[0] == 1:
        return (extradata[4] & 0x03) + 1
    if codec == "hevc" and len(extradata) >= 22 and extradata[0] == 1:
        return (extradata[21] & 0x03) + 1
    return 4


def packet_match_ratio(source: Mapping[int, str], output: Mapping[int, str], *, clean_frames: Sequence[int]) -> float:
    if not clean_frames:
        raise ValueError("packet_match_ratio requires at least one clean frame")
    matches = sum(1 for frame in clean_frames if frame in output and output[frame] == source.get(frame))
    return matches / len(clean_frames)


# ---------------------------------------------------------------------------
# Deterministic synthetic mosaic-replacement frames
# ---------------------------------------------------------------------------


def synthetic_mosaic_frame(frame_index: int, height: int, width: int) -> np.ndarray:
    """Deterministic RGB24 mosaic-style frame: seeded 16 px blocks, upscaled and cropped."""
    rng = np.random.default_rng(0x5EED0000 + int(frame_index))
    cell = 16
    grid_h, grid_w = -(-height // cell), -(-width // cell)
    blocks = rng.integers(0, 256, size=(grid_h, grid_w, 3), dtype=np.uint8)
    upscaled = np.repeat(np.repeat(blocks, cell, axis=0), cell, axis=1)[:height, :width]
    return np.ascontiguousarray(upscaled, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Overall gate and report schema
# ---------------------------------------------------------------------------


def compute_overall(*, smart_supported: bool, arms_ok: bool, verification: Mapping[str, Any]) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not smart_supported:
        reasons.append(UNSUPPORTED_REASON)
    if not arms_ok:
        reasons.append("a benchmark run did not complete")
    if verification.get("status") == "not_run":
        if smart_supported:  # when unsupported, the reason above already explains it
            reasons.append(f"verification not run: {verification.get('reason', 'unknown')}")
    else:
        for key in _GATE_KEYS:
            gate = verification.get(key)
            if not isinstance(gate, Mapping) or not gate.get("passed"):
                reasons.append(f"{key} gate failed")
    return ("PASSED" if not reasons else "FAILED"), reasons


def assess(
    *,
    baseline: Mapping[str, Any],
    smart: Mapping[str, Any],
    smart_supported: bool,
    verification: Mapping[str, Any],
    arms_ok: bool,
) -> dict[str, Any]:
    overall, reasons = compute_overall(smart_supported=smart_supported, arms_ok=arms_ok, verification=verification)
    speedup = None
    if smart_supported and baseline.get("warm_median_s") and smart.get("warm_median_s"):
        speedup = speedup_ratio(float(baseline["warm_median_s"]), float(smart["warm_median_s"]))
    return {"speedup_ratio": speedup, "overall": overall, "overall_reasons": reasons}


def build_report(
    *,
    config: Mapping[str, Any],
    environment: Mapping[str, Any],
    baseline: Mapping[str, Any],
    smart: Mapping[str, Any],
    smart_supported: bool,
    verification: Mapping[str, Any],
    arms_ok: bool,
    extra_variants: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    primary = assess(
        baseline=baseline,
        smart=smart,
        smart_supported=smart_supported,
        verification=verification,
        arms_ok=arms_ok,
    )
    overall, reasons = primary["overall"], list(primary["overall_reasons"])
    variants: dict[str, Any] = {}
    for name, variant in (extra_variants or {}).items():
        result = assess(
            baseline=variant["baseline"],
            smart=variant["smart"],
            smart_supported=bool(variant["smart_splice_supported"]),
            verification=variant["verification"],
            arms_ok=bool(variant["arms_ok"]),
        )
        variants[name] = {**variant, **result}
        if result["overall"] != "PASSED":
            overall = "FAILED"
            reasons.extend(f"{name}: {reason}" for reason in result["overall_reasons"])

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config": dict(config),
        "environment": dict(environment),
        "smart_splice_supported": bool(smart_supported),
        "arms_ok": bool(arms_ok),
        "speedup_ratio": primary["speedup_ratio"],
        "baseline": dict(baseline),
        "smart": dict(smart),
        "verification": dict(verification),
        "overall": overall,
        "overall_reasons": reasons,
    }
    if variants:
        report["hevc_variants"] = variants
    return report


_REQUIRED_REPORT_KEYS = (
    "schema",
    "generated_at",
    "config",
    "environment",
    "smart_splice_supported",
    "arms_ok",
    "speedup_ratio",
    "baseline",
    "smart",
    "verification",
    "overall",
    "overall_reasons",
)


def validate_report_schema(report: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in _REQUIRED_REPORT_KEYS:
        if key not in report:
            errors.append(f"missing key: {key}")
    if report.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}")
    if report.get("overall") not in ("PASSED", "FAILED"):
        errors.append("overall must be PASSED or FAILED")
    baseline = report.get("baseline")
    if isinstance(baseline, Mapping) and not {"cold", "warm", "warm_median_s"} <= set(baseline):
        errors.append("baseline must carry cold, warm, and warm_median_s")
    smart = report.get("smart")
    if isinstance(smart, Mapping):
        if smart.get("status") == "unsupported":
            if not smart.get("reason"):
                errors.append("unsupported smart arm must carry a reason")
        elif not {"cold", "warm", "warm_median_s"} <= set(smart):
            errors.append("smart arm must carry cold, warm, and warm_median_s")
    return errors


# ---------------------------------------------------------------------------
# Windows process-tree RAM and nvidia-smi VRAM sampling (ctypes, no psutil)
# ---------------------------------------------------------------------------


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


_TH32CS_SNAPPROCESS = 0x00000002
_PROCESS_QUERY_INFORMATION = 0x0400
_PROCESS_VM_READ = 0x0010


def _kernel32() -> Any:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _process_table() -> dict[int, int] | None:
    """Return ``{pid: parent_pid}`` for all processes, or None when not on Windows."""
    if os.name != "nt":
        return None
    kernel32 = _kernel32()
    snapshot = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snapshot in (None, 0, ctypes.c_void_p(-1).value):
        return None
    table: dict[int, int] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            table[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    return table


def _process_tree(root_pid: int, table: Mapping[int, int]) -> list[int]:
    tree = [root_pid]
    frontier = [root_pid]
    while frontier:
        parent = frontier.pop()
        for pid, ppid in table.items():
            if ppid == parent and pid not in tree:
                tree.append(pid)
                frontier.append(pid)
    return tree


def _memory_counters(pid: int) -> _PROCESS_MEMORY_COUNTERS_EX | None:
    if os.name != "nt":
        return None
    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(_PROCESS_QUERY_INFORMATION | _PROCESS_VM_READ, False, pid)
    if not handle:
        return None
    try:
        counters = _PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return counters
    finally:
        kernel32.CloseHandle(handle)


def _tree_working_set_bytes(root_pid: int) -> int | None:
    table = _process_table()
    if table is None:
        return None
    total = 0
    for pid in _process_tree(root_pid, table):
        counters = _memory_counters(pid)
        if counters is not None:
            total += int(counters.WorkingSetSize)
    return total


def _self_peak_working_set_mb() -> float | None:
    counters = _memory_counters(os.getpid())
    return None if counters is None else round(counters.PeakWorkingSetSize / (1024 * 1024), 3)


def _nvidia_smi_used_mb(exe: str | None) -> float | None:
    if exe is None:
        return None
    try:
        completed = subprocess.run(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            timeout=10,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    values = []
    for line in completed.stdout.decode("utf-8", errors="replace").splitlines():
        text = line.strip()
        if text.replace(".", "", 1).isdigit():
            values.append(float(text))
    return max(values) if values else None


class ResourceSampler:
    """Background sampler: peak process-tree working set and peak device VRAM in use."""

    def __init__(self, root_pid: int, *, interval_s: float = 0.05, vram_interval_s: float = 0.5) -> None:
        self._root_pid = root_pid
        self._interval_s = interval_s
        self._vram_interval_s = vram_interval_s
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="smart-splice-sampler", daemon=True)
        self._peak_ram_bytes = 0
        self._ram_samples = 0
        self._peak_vram_mb: float | None = None
        self._vram_samples = 0

    def start(self) -> "ResourceSampler":
        self._thread.start()
        return self

    def _loop(self) -> None:
        next_vram = 0.0
        while True:
            now = time.monotonic()
            tree_bytes = _tree_working_set_bytes(self._root_pid)
            if tree_bytes is not None:
                self._peak_ram_bytes = max(self._peak_ram_bytes, tree_bytes)
                self._ram_samples += 1
            if now >= next_vram:
                used = _nvidia_smi_used_mb(self._nvidia_smi)
                if used is not None:
                    self._peak_vram_mb = used if self._peak_vram_mb is None else max(self._peak_vram_mb, used)
                    self._vram_samples += 1
                next_vram = now + self._vram_interval_s
            if self._stop_event.wait(self._interval_s):
                break

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        self._thread.join(timeout=30)
        return {
            "peak_ram_mb": round(self._peak_ram_bytes / (1024 * 1024), 3) if self._ram_samples else None,
            "ram_samples": self._ram_samples,
            "peak_vram_mb": self._peak_vram_mb,
            "vram_samples": self._vram_samples,
        }


# ---------------------------------------------------------------------------
# Subprocess helpers, fixtures, and environment
# ---------------------------------------------------------------------------


def _require_executable(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise HarnessError(f"Required executable {name!r} was not found on PATH.")
    return found


def _run(command: Sequence[str], *, timeout: float = 600.0) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        list(command),
        capture_output=True,
        timeout=timeout,
        check=False,
        creationflags=_NO_WINDOW,
    )


def _first_line(completed: subprocess.CompletedProcess[bytes]) -> str:
    text = completed.stdout.decode("utf-8", errors="replace").strip()
    return text.splitlines()[0] if text else ""


def build_fixture_command(
    ffmpeg: str, output: Path, *, codec: str, container: str, width: int, height: int, frames: int
) -> list[str]:
    duration = f"{frames / FPS:.6f}"
    gop = ["-g", str(GOP_SIZE), "-keyint_min", str(GOP_SIZE), "-sc_threshold", "0", "-bf", "2"]
    if codec == "h264":
        video = [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            *gop, "-x264-params", "open-gop=0",
        ]
    else:
        video = [
            "-c:v", "libx265", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            *gop, "-x265-params",
            f"keyint={GOP_SIZE}:min-keyint={GOP_SIZE}:scenecut=0:bframes=2:open-gop=0:log-level=error",
        ]
        if container == "mp4":
            video += ["-tag:v", "hvc1"]
    return [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={FPS}:duration={duration}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-frames:v", str(frames),
        *video,
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-t", duration,
        str(output),
    ]


def generate_fixture(
    ffmpeg: str, output: Path, *, codec: str, container: str, width: int, height: int, frames: int
) -> None:
    completed = _run(
        build_fixture_command(
            ffmpeg, output, codec=codec, container=container, width=width, height=height, frames=frames
        ),
        timeout=1800,
    )
    if completed.returncode != 0 or not output.exists():
        detail = completed.stderr.decode("utf-8", errors="replace").strip()[-800:]
        raise HarnessError(f"fixture generation failed for {output.name} (exit {completed.returncode}): {detail}")


def count_video_frames(ffprobe: str, path: Path) -> int:
    completed = _run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        timeout=1800,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise HarnessError(f"ffprobe frame count failed on {path.name}: {detail}")
    text = completed.stdout.decode("utf-8", errors="replace").strip().rstrip(",")
    return int(text)


def seam_decode_gate(ffmpeg: str, output: Path) -> dict[str, Any]:
    completed = _run([ffmpeg, "-v", "error", "-xerror", "-i", str(output), "-f", "null", "-"], timeout=1800)
    stderr = completed.stderr.decode("utf-8", errors="replace").strip()
    return {
        "exit_code": completed.returncode,
        "stderr": stderr,
        "passed": completed.returncode == 0 and stderr == "",
    }


def _nvidia_smi_inventory() -> list[dict[str, str]] | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    completed = _run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], timeout=30)
    if completed.returncode != 0:
        return None
    gpus = []
    for line in completed.stdout.decode("utf-8", errors="replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            gpus.append({"name": parts[0], "driver_version": parts[1], "memory_total": parts[2]})
    return gpus or None


def collect_environment(ffmpeg: str, ffprobe: str, *, smart_supported: bool) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "av_version": av.__version__,
        "numpy_version": np.__version__,
        "ffmpeg_path": ffmpeg,
        "ffmpeg_version": _first_line(_run([ffmpeg, "-version"], timeout=60)),
        "ffprobe_path": ffprobe,
        "smart_splice_supported": bool(smart_supported),
        "frame_mux_config_fields": sorted(f.name for f in dataclasses.fields(FrameMuxConfig)),
        "gpus": _nvidia_smi_inventory(),
        "self_peak_working_set_mb_lifetime": _self_peak_working_set_mb(),
    }


# ---------------------------------------------------------------------------
# Muxing arms (real muxer, real replacement store, measured per run)
# ---------------------------------------------------------------------------


def smart_splice_supported() -> bool:
    return "splice_mode" in {f.name for f in dataclasses.fields(FrameMuxConfig)}


def build_mux_config(*, encoder: str, clean_ranges: Sequence[tuple[int, int]], splice_mode: str | None) -> FrameMuxConfig:
    kwargs: dict[str, Any] = {
        "video_codec": encoder,
        "codec_options": ENCODER_OPTIONS[encoder],
        "expected_clean_ranges": tuple((int(s), int(e)) for s, e in clean_ranges),
    }
    if splice_mode is not None:
        if not smart_splice_supported():
            raise HarnessError("splice_mode requested but FrameMuxConfig has no splice_mode field")
        kwargs["splice_mode"] = splice_mode
    return FrameMuxConfig(**kwargs)


def build_replacement_store(
    dirty_frames: Sequence[int], *, frames: int, width: int, height: int, spill_dir: Path
) -> ReplacementFrameStore:
    store = ReplacementFrameStore(
        expected_hw=(height, width),
        expected_frame_count=frames,
        max_memory_frames=REPLACEMENT_CACHE_FRAMES,
        spill_dir=spill_dir,
    )
    try:
        for index in dirty_frames:
            store.frame_sink(index, synthetic_mosaic_frame(index, height, width))
    except Exception:
        store.close()
        raise
    return store


def run_mux_once(
    *,
    source: Path,
    output: Path,
    store: ReplacementFrameStore,
    config: FrameMuxConfig,
    run_kind: str,
) -> dict[str, Any]:
    sampler = ResourceSampler(os.getpid()).start()
    started = time.perf_counter()
    error: Exception | None = None
    result = None
    try:
        result = mux_video_with_replacements(
            source_path=source,
            output_path=output,
            replacements=store,
            config=config,
        )
    except Exception as exc:  # recorded as a failed arm; the harness keeps the report
        error = exc
    finally:
        wall_seconds = time.perf_counter() - started
        resources = sampler.stop()

    record: dict[str, Any] = {
        "run_kind": run_kind,
        "wall_seconds": round(wall_seconds, 6),
        "peak_ram_mb": resources["peak_ram_mb"],
        "peak_vram_mb": resources["peak_vram_mb"],
        "resource_samples": {"ram": resources["ram_samples"], "vram": resources["vram_samples"]},
        "output_path": str(output),
        "output_bytes": output.stat().st_size if output.exists() else 0,
    }
    if result is None:
        record.update(
            status="exception",
            error_code=type(error).__name__ if error else None,
            error_message=str(error) if error else "mux returned no result",
            output_frame_count=None,
            replaced_frame_count=None,
            packet_copied_frame_count=0,
            reencoded_frame_count=0,
            clean_passthrough_packet_copied=False,
            fallback_reasons=[],
            video_reencoded=None,
        )
        return record

    details = dict(result.details or {})
    total = int(result.total_video_frames)
    top_copied = getattr(result, "packet_copied_frame_count", None)
    top_reencoded = getattr(result, "reencoded_frame_count", None)
    top_reasons = getattr(result, "fallback_reasons", None)
    reasons_raw = list(top_reasons) if top_reasons else list(details.get("fallback_reasons", []))
    record.update(
        status="completed" if result.status is FrameMuxStatus.COMPLETED else result.status.value,
        error_code=result.error_code,
        error_message=result.error_message,
        output_frame_count=total,
        replaced_frame_count=int(result.replaced_frame_count),
        packet_copied_frame_count=int(top_copied if top_copied is not None else details.get("packet_copied_frame_count", 0)),
        reencoded_frame_count=int(top_reencoded if top_reencoded is not None else details.get("reencoded_frame_count", total if result.video_reencoded else 0)),
        clean_passthrough_packet_copied=bool(result.clean_passthrough_packet_copied),
        fallback_reasons=[str(r) for r in reasons_raw],
        video_reencoded=bool(result.video_reencoded),
    )
    return record


def run_arm(
    *,
    arm: str,
    variant: str,
    source: Path,
    run_dir: Path,
    container: str,
    encoder: str,
    splice_mode: str | None,
    frames: int,
    width: int,
    height: int,
    dirty_frames: Sequence[int],
    clean_ranges: Sequence[tuple[int, int]],
    runs: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index in range(runs + 1):
        stem = f"{variant}_{arm}_{index}"
        output = run_dir / f"{stem}.{container}"
        config = build_mux_config(encoder=encoder, clean_ranges=clean_ranges, splice_mode=splice_mode)
        store = build_replacement_store(
            dirty_frames,
            frames=frames,
            width=width,
            height=height,
            spill_dir=run_dir / "spill" / stem,
        )
        try:
            record = run_mux_once(
                source=source,
                output=output,
                store=store,
                config=config,
                run_kind="cold" if index == 0 else "warm",
            )
        finally:
            store.close()
        records.append(record)
        if record["status"] != "completed":
            break
    return records


# ---------------------------------------------------------------------------
# Output verification (ffprobe frame count, PyAV packet identity and audio)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _PacketStat:
    frame: int  # video presentation frame index; -1 for audio
    time_s: float
    end_s: float
    raw: str
    normalized: str


def scan_packets(path: Path, *, video_codec: str) -> dict[str, list[_PacketStat]]:
    """Demux once. Video frame index = round(pts seconds * FPS). Audio raw digests stay bit-exact."""
    video: list[_PacketStat] = []
    audio: list[_PacketStat] = []
    with av.open(str(path)) as container:
        video_streams = list(container.streams.video[:1])
        audio_streams = list(container.streams.audio[:1])
        length_size = (
            length_size_from_extradata(video_streams[0].codec_context.extradata, video_codec) if video_streams else 4
        )
        for packet in container.demux(*(video_streams + audio_streams)):
            if packet.size == 0 or packet.pts is None:
                continue  # flush packets carry no payload
            data = bytes(packet)
            time_base = packet.time_base
            time_s = float(packet.pts * time_base)
            dur_s = float(packet.duration * time_base) if packet.duration else (1.0 / FPS if packet.stream.type == "video" else 0.0)
            end_s = time_s + dur_s
            if packet.stream.type == "video":
                normalized = normalized_digest(data, codec=video_codec, length_size=length_size)
                video.append(_PacketStat(round(time_s * FPS), time_s, end_s, raw_digest(data), normalized))
            elif packet.stream.type == "audio":
                raw = raw_digest(data)
                audio.append(_PacketStat(-1, time_s, end_s, raw, raw))
    return {"video": video, "audio": audio}


def verify_av(*, ffprobe: str, reference: Path, output: Path, video_codec: str, frames: int) -> dict[str, Any]:
    output_frames = count_video_frames(ffprobe, output)
    ref_audio = scan_packets(reference, video_codec=video_codec)["audio"]
    out = scan_packets(output, video_codec=video_codec)
    out_audio = out["audio"]
    bit_exact = len(ref_audio) == len(out_audio) and all(a.raw == b.raw for a, b in zip(ref_audio, out_audio))
    video_end = max((p.end_s for p in out["video"]), default=0.0)
    audio_end = max((p.end_s for p in out_audio), default=0.0)
    delta = abs(video_end - audio_end)
    return {
        "frame_count": {"expected": frames, "output": output_frames, "passed": output_frames == frames},
        "audio": {
            "source_packet_count": len(ref_audio),
            "output_packet_count": len(out_audio),
            "bit_exact_packets": bool(bit_exact),
            "video_end_s": round(video_end, 6),
            "audio_end_s": round(audio_end, 6),
            "av_duration_delta_s": round(delta, 6),
            "max_allowed_delta_s": AUDIO_VIDEO_DELTA_MAX_S,
            "passed": bool(bit_exact and delta <= AUDIO_VIDEO_DELTA_MAX_S),
        },
    }


def verify_clean_packets(*, reference: Path, output: Path, video_codec: str, clean_frames: Sequence[int]) -> dict[str, Any]:
    ref = {p.frame: p for p in scan_packets(reference, video_codec=video_codec)["video"]}
    out = {p.frame: p for p in scan_packets(output, video_codec=video_codec)["video"]}
    raw = packet_match_ratio(
        {k: v.raw for k, v in ref.items()}, {k: v.raw for k, v in out.items()}, clean_frames=clean_frames
    )
    normalized = packet_match_ratio(
        {k: v.normalized for k, v in ref.items()},
        {k: v.normalized for k, v in out.items()},
        clean_frames=clean_frames,
    )
    return {
        "clean_frame_count": len(clean_frames),
        "raw_clean_packet_match_ratio": round(raw, 6),
        "normalized_clean_packet_match_ratio": round(normalized, 6),
        "passed": normalized == 1.0,
    }


def _last_completed_output(records: Sequence[Mapping[str, Any]]) -> Path | None:
    completed = [r for r in records if r.get("status") == "completed"]
    return Path(completed[-1]["output_path"]) if completed else None


# ---------------------------------------------------------------------------
# Benchmark orchestration
# ---------------------------------------------------------------------------


def run_variant(
    *,
    name: str,
    args: argparse.Namespace,
    ffmpeg: str,
    ffprobe: str,
    run_dir: Path,
    dirty_frames: Sequence[int],
    clean_ranges: Sequence[tuple[int, int]],
    clean_frames: Sequence[int],
    smart_supported: bool,
) -> dict[str, Any]:
    codec, container = VARIANTS[name]
    encoder = args.encoder if codec == "h264" else HEVC_ENCODER_FOR[args.encoder]
    source = run_dir / f"source_{name}.{container}"
    generate_fixture(
        ffmpeg, source, codec=codec, container=container,
        width=args.width, height=args.height, frames=args.frames,
    )
    source_frames = count_video_frames(ffprobe, source)
    if source_frames != args.frames:
        raise HarnessError(f"fixture {source.name} has {source_frames} frames; expected {args.frames}")

    common = dict(
        source=source,
        run_dir=run_dir,
        container=container,
        encoder=encoder,
        frames=args.frames,
        width=args.width,
        height=args.height,
        dirty_frames=dirty_frames,
        clean_ranges=clean_ranges,
        runs=args.runs,
    )
    expected_runs = args.runs + 1
    baseline_runs = run_arm(
        arm="baseline", variant=name, splice_mode="full_reencode" if smart_supported else None, **common
    )
    baseline_ok = len(baseline_runs) == expected_runs and all(r["status"] == "completed" for r in baseline_runs)
    baseline = summarize_arm(baseline_runs)
    baseline["splice_mode_requested"] = "full_reencode" if smart_supported else None
    baseline_output = _last_completed_output(baseline_runs)
    if baseline_output is not None:
        baseline["verification"] = verify_av(
            ffprobe=ffprobe, reference=source, output=baseline_output, video_codec=codec, frames=args.frames
        )

    if not smart_supported:
        smart: dict[str, Any] = {"status": "unsupported", "reason": UNSUPPORTED_REASON}
        verification: dict[str, Any] = {"status": "not_run", "reason": UNSUPPORTED_REASON}
        smart_ok = False
    else:
        smart_runs = run_arm(arm="smart", variant=name, splice_mode="smart_gop", **common)
        smart_ok = len(smart_runs) == expected_runs and all(r["status"] == "completed" for r in smart_runs)
        smart = summarize_arm(smart_runs)
        smart["splice_mode_requested"] = "smart_gop"
        smart["status"] = "completed" if smart_ok else "failed"
        smart_output = _last_completed_output(smart_runs)
        if smart_ok and smart_output is not None:
            verification = verify_av(
                ffprobe=ffprobe, reference=source, output=smart_output, video_codec=codec, frames=args.frames
            )
            verification["packet_identity"] = verify_clean_packets(
                reference=source, output=smart_output, video_codec=codec, clean_frames=clean_frames
            )
            verification["seam_decode"] = seam_decode_gate(ffmpeg, smart_output)
        else:
            verification = {"status": "not_run", "reason": "smart arm did not complete"}

    return {
        "smart_splice_supported": bool(smart_supported),
        "baseline": baseline,
        "smart": smart,
        "verification": verification,
        "arms_ok": bool(baseline_ok and (not smart_supported or smart_ok)),
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    forbidden = default_forbidden_roots(REPO_ROOT)
    output_json = validate_output_json_path(args.output_json, forbidden_roots=forbidden)
    work_base = validate_work_dir(args.work_dir if args.work_dir else DEFAULT_WORK_BASE, forbidden_roots=forbidden)

    ffmpeg = _require_executable("ffmpeg")
    ffprobe = _require_executable("ffprobe")
    smart_supported = smart_splice_supported()

    total = total_gops(args.frames)
    dirty_gop_list = select_dirty_gops(total, args.dirty_gops)
    dirty_frames = dirty_frame_indices(dirty_gop_list, args.frames)
    clean_ranges = clean_frame_ranges(args.frames, dirty_gop_list)
    clean_frames = [i for start, end in clean_ranges for i in range(start, end + 1)]
    variant_names = ["h264_mp4"] + (["hevc_mp4", "hevc_mkv"] if args.include_hevc else [])

    work_base.mkdir(parents=True, exist_ok=True)
    run_dir = work_base / f"{RUN_DIR_PREFIX}{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "frames": args.frames,
        "gop_size": GOP_SIZE,
        "fps": FPS,
        "width": args.width,
        "height": args.height,
        "total_gops": total,
        "dirty_gops": args.dirty_gops,
        "dirty_gop_indices": dirty_gop_list,
        "dirty_frame_count": len(dirty_frames),
        "clean_frame_count": len(clean_frames),
        "clean_ranges": [list(r) for r in clean_ranges],
        "runs": args.runs,
        "encoder": args.encoder,
        "variants": variant_names,
        "keep_artifacts": bool(args.keep_artifacts),
        "run_dir": str(run_dir) if args.keep_artifacts else None,
    }
    try:
        results = {
            name: run_variant(
                name=name,
                args=args,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                run_dir=run_dir,
                dirty_frames=dirty_frames,
                clean_ranges=clean_ranges,
                clean_frames=clean_frames,
                smart_supported=smart_supported,
            )
            for name in variant_names
        }
        primary = results.pop("h264_mp4")
        report = build_report(
            config=config,
            environment=collect_environment(ffmpeg, ffprobe, smart_supported=smart_supported),
            baseline=primary["baseline"],
            smart=primary["smart"],
            smart_supported=primary["smart_splice_supported"],
            verification=primary["verification"],
            arms_ok=primary["arms_ok"],
            extra_variants=results or None,
        )
        write_json_atomic(output_json, report)
        return report
    finally:
        if not args.keep_artifacts and run_dir.name.startswith(RUN_DIR_PREFIX):
            shutil.rmtree(run_dir, ignore_errors=True)


def _print_summary(report: Mapping[str, Any]) -> None:
    speedup = report.get("speedup_ratio")
    speedup_text = f"{speedup:.3f}x" if isinstance(speedup, (int, float)) else "n/a"
    print(
        f"[benchmark_smart_splice] overall={report['overall']} speedup={speedup_text} "
        f"smart_splice_supported={report['smart_splice_supported']}",
        file=sys.stdout,
    )
    for reason in report.get("overall_reasons", []):
        print(f"[benchmark_smart_splice]   - {reason}", file=sys.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE
    try:
        report = run_benchmark(args)
    except SafePathError as exc:
        print(f"[benchmark_smart_splice] SafePathError: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:
        print(f"[benchmark_smart_splice] Fatal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_HARNESS_ERROR
    _print_summary(report)
    return EXIT_PASS


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
