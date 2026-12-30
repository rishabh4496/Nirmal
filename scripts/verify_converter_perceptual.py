"""Perceptual proof and multi-codec converter verification (real FFmpeg, no mocks).

Synthesizes a near-lossless 10-bit mezzanine (libx264 CRF 6, 24 fps, 48 kHz
stereo AAC) with fine moving texture and a dark shadow gradient ramp that
exposes 8-bit banding. For each requested encoder it finds the cheapest quality
setting whose VMAF meets ``--target-vmaf`` by a binary search over the exact
FFmpeg encoder flags used for the final encode, then measures:

  size        input/output bytes, compression ratio, size reduction
  speed       wall seconds and fps of the final encode (search time excluded)
  resources   process-tree WorkingSet peak (ctypes) and device VRAM peak (nvidia-smi)
  quality     libvmaf, xpsnr, ssim, psnr via local FFmpeg filters
  banding     dark-ramp flat-run and step analysis, source vs output
  integrity   ``ffmpeg -v error -xerror -i <out> -f null -``, frame count, strictly
              increasing PTS, codec tag, pix_fmt, audio duration, color metadata,
              and MP4 faststart (``moov`` before ``mdat``)

The equal-VMAF search and encoder flags are built in. ``nirmal.convert.encoder``
is not present in this worktree, so the built-in search is the active backend;
the report records that under ``environment.convert_backend``.

Exit codes:
  0  Report written, overall PASSED.
  1  Harness error (missing tool, fixture failure, unexpected exception).
  2  CLI, run-config, or safe-path validation error.
  3  Report written, overall FAILED (a perceptual, integrity, or banding gate failed).

Read-only guards: ``--output-json``, ``--work-dir``, and ``--save-crops-dir`` must not
resolve inside ``F:\\kukkiri``, ``nirmal-core\\models``, ``models``, or
``reference\\kukkiri``. Temp clips are removed unless ``--keep-artifacts`` is set.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import io
import json
import math
import multiprocessing
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from ctypes import wintypes
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = REPO_ROOT / "nirmal-core"
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

SCHEMA = "nirmal.converter_verify/1"
FPS = 24
AUDIO_DURATION_TOLERANCE_S = 0.02133
RESOLUTIONS: dict[str, tuple[int, int]] = {"smoke": (320, 180), "1080p": (1920, 1080), "4k": (3840, 2160)}
ENCODERS = ("libsvtav1", "av1_nvenc", "hevc_nvenc", "libx265")
QUALITY_RANGE: dict[str, tuple[int, int]] = {
    "libsvtav1": (20, 50),
    "av1_nvenc": (20, 50),
    "hevc_nvenc": (18, 40),
    "libx265": (18, 40),
}
EXPECTED_TAG = {"libsvtav1": "av01", "av1_nvenc": "av01", "hevc_nvenc": "hvc1", "libx265": "hvc1"}
DEFAULT_RESOLUTIONS = ("1080p",)
DEFAULT_DURATION_S = 6.0
DEFAULT_TARGET_VMAF = 95.0
DEFAULT_VMAF_FLOOR = 93.0
DEFAULT_WORK_DIR = REPO_ROOT / "temp" / "converter-perceptual-verify"
DEFAULT_KUKKIRI_ROOT = Path(r"F:\kukkiri")
SOURCE_PIX_FMT = "yuv420p10le"
COLOR_FLAGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
# Codec-level flags alone did not reach the VUI for libx264/libx265 here (primaries and transfer stayed
# "unknown"); the setparams filter writes the frame properties the encoders read, so both are used.
COLOR_OUTPUT_ARGS = ["-vf", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv", *COLOR_FLAGS]
EXIT_PASS = 0
EXIT_HARNESS_ERROR = 1
EXIT_USAGE = 2
EXIT_GATE_FAILED = 3
CAPTURE_TIMEOUT_S = 1800.0
ENCODE_TIMEOUT_S = 7200.0
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class SafePathError(ValueError):
    """A CLI path resolves inside a forbidden read-only root."""


class HarnessError(RuntimeError):
    """A tool, fixture, or encode precondition failed."""


# ---------------------------------------------------------------------------
# CLI and run-config validation
# ---------------------------------------------------------------------------


def _resolution_list(text: str) -> list[str]:
    return _name_list(text, allowed=tuple(RESOLUTIONS), label="resolution")


def _encoder_list(text: str) -> list[str]:
    return _name_list(text, allowed=ENCODERS, label="encoder")


def _name_list(text: str, *, allowed: Sequence[str], label: str) -> list[str]:
    items = [item.strip().lower() for item in text.split(",")]
    if any(not item for item in items):
        raise argparse.ArgumentTypeError(f"empty {label} entry in {text!r}")
    unknown = [item for item in items if item not in allowed]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown {label}(s) {unknown}; allowed: {list(allowed)}")
    if len(set(items)) != len(items):
        raise argparse.ArgumentTypeError(f"duplicate {label} entries in {text!r}")
    return items


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Converter perceptual proof and multi-codec verification.")
    parser.add_argument("--output-json", required=True, help="Report path (atomic write; must end in .json).")
    parser.add_argument("--work-dir", default=None, help=f"Temp clip directory (default {DEFAULT_WORK_DIR}).")
    parser.add_argument(
        "--resolutions",
        type=_resolution_list,
        default=list(DEFAULT_RESOLUTIONS),
        help="Comma list from: smoke (320x180), 1080p, 4k.",
    )
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S, help="Clip seconds at 24 fps.")
    parser.add_argument(
        "--encoders",
        type=_encoder_list,
        default=list(ENCODERS),
        help="Comma list from: " + ", ".join(ENCODERS) + ".",
    )
    parser.add_argument("--target-vmaf", type=float, default=DEFAULT_TARGET_VMAF, help="Equal-VMAF search target.")
    parser.add_argument("--vmaf-floor", type=float, default=DEFAULT_VMAF_FLOOR, help="Final VMAF pass floor.")
    parser.add_argument("--save-crops-dir", default=None, help="Directory for side-by-side source|output PNG crops.")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep temp clips after the run.")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(list(argv) if argv is not None else None)


def validate_run_config(*, duration: float, target_vmaf: float, vmaf_floor: float) -> None:
    if not duration > 0:
        raise ValueError(f"duration must be > 0; got {duration}")
    if not 0 < target_vmaf <= 100:
        raise ValueError(f"target_vmaf must be in (0, 100]; got {target_vmaf}")
    if vmaf_floor > target_vmaf:
        raise ValueError(f"vmaf_floor ({vmaf_floor}) must not exceed target_vmaf ({target_vmaf})")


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
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]{1,31}://", text):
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
# MP4 top-level boxes (faststart check)
# ---------------------------------------------------------------------------


def list_mp4_top_level_boxes(stream: BinaryIO) -> list[tuple[str, int, int]]:
    """Return ``(type, offset, total_size)`` for each top-level box, honoring 64-bit and size-0 boxes."""
    stream.seek(0, io.SEEK_END)
    file_size = stream.tell()
    offset = 0
    boxes: list[tuple[str, int, int]] = []
    while offset + 8 <= file_size:
        stream.seek(offset)
        header = stream.read(8)
        if len(header) < 8:
            break
        size32, kind_bytes = struct.unpack(">I4s", header)
        kind = kind_bytes.decode("latin-1")
        header_len = 8
        if size32 == 1:
            extended = stream.read(8)
            if len(extended) < 8:
                raise ValueError(f"truncated 64-bit box header for {kind!r} at offset {offset}")
            total = struct.unpack(">Q", extended)[0]
            header_len = 16
        elif size32 == 0:
            total = file_size - offset
        else:
            total = size32
        if total < header_len or offset + total > file_size:
            raise ValueError(f"invalid box size {total} for {kind!r} at offset {offset}")
        boxes.append((kind, offset, total))
        offset += total
    return boxes


def check_mp4_moov_before_mdat(source: bytes | str | Path | BinaryIO) -> bool:
    """True when a ``moov`` box exists and precedes the first ``mdat`` (faststart layout)."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return _moov_before_mdat(io.BytesIO(bytes(source)))
    if isinstance(source, (str, Path)):
        with open(source, "rb") as handle:
            return _moov_before_mdat(handle)
    return _moov_before_mdat(source)


def _moov_before_mdat(stream: BinaryIO) -> bool:
    boxes = list_mp4_top_level_boxes(stream)
    moov_index = next((i for i, (kind, _, _) in enumerate(boxes) if kind == "moov"), None)
    if moov_index is None:
        return False
    mdat_index = next((i for i, (kind, _, _) in enumerate(boxes) if kind == "mdat"), None)
    return mdat_index is not None and moov_index < mdat_index


# ---------------------------------------------------------------------------
# Dark-ramp banding check (10-bit source vs output)
# ---------------------------------------------------------------------------


def _ramp_profile(strip: np.ndarray) -> np.ndarray:
    """Column profile in code units: mean over rows (and over channels for HxWx3 input)."""
    arr = np.asarray(strip, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("ramp strip must be a non-empty HxW or HxWx3 array")
    return arr.mean(axis=0)


def _ramp_levels(profile: np.ndarray, *, margin: float = 0.75) -> np.ndarray:
    """Hysteresis quantizer: a level changes only after the profile moves ``margin`` codes away from it.

    Rounding the raw profile flips levels on sub-code jitter at every rounding
    boundary and counts that jitter as ramp steps. The wider margin keeps a real
    one-code step while ignoring noise that stays well under a code.
    """
    levels = np.empty(profile.size, dtype=np.int64)
    current = int(round(float(profile[0])))
    for index, value in enumerate(profile):
        if abs(float(value) - current) >= margin:
            current = int(round(float(value)))
        levels[index] = current
    return levels


def _flat_run_stats(levels: np.ndarray) -> tuple[float, int]:
    width = levels.size
    change = np.flatnonzero(np.diff(levels) != 0)
    bounds = np.concatenate(([-1], change, [width - 1]))
    runs = np.diff(bounds)
    return float(runs.mean()), int(change.size)


def check_dark_ramp_banding(src_strip: np.ndarray, out_strip: np.ndarray) -> dict[str, Any]:
    """Compare flat-run length and step count of the shadow ramp in source vs output.

    Inputs are the ramp strip in 10-bit code units (HxW luma, or HxWx3 averaged per
    pixel). Banding means the output has much longer flat runs (fewer distinct steps)
    than the source. Passes when the output's mean flat run is at most 2x the source's
    (or source + 4 px for very fine ramps) and it keeps at least half the source steps.
    """
    src_profile = _ramp_profile(src_strip)
    out_profile = _ramp_profile(out_strip)
    if src_profile.size != out_profile.size:
        raise ValueError("source and output ramp strips must share a width")
    src_mean, src_steps = _flat_run_stats(_ramp_levels(src_profile))
    out_mean, out_steps = _flat_run_stats(_ramp_levels(out_profile))
    flat_ok = out_mean <= max(2.0 * src_mean, src_mean + 4.0)
    steps_ok = out_steps >= 0.5 * src_steps
    return {
        "passed": bool(flat_ok and steps_ok),
        "src_mean_flat_run": round(src_mean, 3),
        "out_mean_flat_run": round(out_mean, 3),
        "src_steps": src_steps,
        "out_steps": out_steps,
        "rule": "out_mean_flat_run <= max(2*src, src+4) and out_steps >= 0.5*src_steps",
    }


# ---------------------------------------------------------------------------
# Perceptual-score parsers (FFmpeg stderr; the last summary line wins)
# ---------------------------------------------------------------------------

_VMAF_RE = re.compile(r"VMAF score:\s*([-+0-9.eEinfa]+)")
_XPSNR_RE = re.compile(r"XPSNR\s+y:\s*(\S+)\s+u:\s*\S+\s+v:\s*\S+\s+\(minimum:\s*([^)\s]+)\)")
_SSIM_RE = re.compile(r"\bAll:([-+0-9.eEinfa]+)")
_PSNR_RE = re.compile(r"PSNR y:\S+\s+u:\S+\s+v:\S+\s+average:(\S+)")


def _last_match(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None


def _finite_float(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_vmaf(stderr: str) -> float | None:
    match = _last_match(_VMAF_RE, stderr)
    return _finite_float(match.group(1)) if match else None


def parse_xpsnr(stderr: str) -> dict[str, float] | None:
    match = _last_match(_XPSNR_RE, stderr)
    if not match:
        return None
    y = _finite_float(match.group(1))
    m = _finite_float(match.group(2))
    if y is None or m is None:
        return None
    return {"xpsnr_y": y, "xpsnr_min": m}


def parse_ssim(stderr: str) -> float | None:
    match = _last_match(_SSIM_RE, stderr)
    return _finite_float(match.group(1)) if match else None


def parse_psnr(stderr: str) -> float | None:
    match = _last_match(_PSNR_RE, stderr)
    return _finite_float(match.group(1)) if match else None


# ---------------------------------------------------------------------------
# Equal-VMAF search and encoder flags
# ---------------------------------------------------------------------------


def equal_vmaf_search(
    evaluate: Callable[[int], float], *, lo: int, hi: int, target: float
) -> tuple[int, float, list[tuple[int, float]], bool]:
    """Largest quality parameter in ``[lo, hi]`` whose VMAF meets ``target``.

    Quality parameters are CRF/CQ values, so a larger value means a smaller file
    and lower VMAF. Assumes VMAF decreases monotonically with the parameter.
    Returns ``(best_q, best_vmaf, probes, target_met)``. When even ``lo`` misses
    the target, ``best_q`` is ``lo`` and ``target_met`` is False.
    """
    if lo > hi:
        raise ValueError(f"lo ({lo}) must not exceed hi ({hi})")
    cache: dict[int, float] = {}

    def score(q: int) -> float:
        if q not in cache:
            cache[q] = float(evaluate(q))
        return cache[q]

    if score(lo) < target:
        return lo, cache[lo], sorted(cache.items()), False
    low, high = lo, hi
    while low < high:
        mid = (low + high + 1) // 2
        if score(mid) >= target:
            low = mid
        else:
            high = mid - 1
    return low, score(low), sorted(cache.items()), True


def _encoder_settings_dict(encoder: str, quality: int) -> dict[str, Any]:
    if encoder == "libsvtav1":
        return {
            "preset": "custom",
            "codec": "av1",
            "bit_depth": 10,
            "rate_mode": "crf",
            "crf": int(quality),
            "encoder_preference": "cpu",
            "audio_mode": "copy",
            "faststart": True,
        }
    if encoder == "av1_nvenc":
        return {
            "preset": "custom",
            "codec": "av1",
            "bit_depth": 10,
            "rate_mode": "crf",
            "crf": int(quality),
            "encoder_preference": "nvenc",
            "audio_mode": "copy",
            "faststart": True,
        }
    if encoder == "hevc_nvenc":
        return {
            "preset": "custom",
            "codec": "hevc",
            "bit_depth": 10,
            "rate_mode": "crf",
            "crf": int(quality),
            "encoder_preference": "nvenc",
            "audio_mode": "copy",
            "faststart": True,
        }
    if encoder == "libx265":
        return {
            "preset": "custom",
            "codec": "hevc",
            "bit_depth": 10,
            "rate_mode": "crf",
            "crf": int(quality),
            "encoder_preference": "cpu",
            "audio_mode": "copy",
            "faststart": True,
        }
    raise ValueError(f"unknown encoder {encoder!r}; allowed: {list(ENCODERS)}")


def build_encoder_args(encoder: str, quality: int) -> list[str]:
    """Video encoder flags derived directly from nirmal.convert.encoder.resolve_convert_plan."""
    settings_dict = _encoder_settings_dict(encoder, quality)
    from nirmal.convert.encoder import resolve_convert_plan
    from nirmal.core.models_v2 import ConvertSettings

    plan = resolve_convert_plan(
        ConvertSettings.model_validate(settings_dict),
        available_encoders={encoder},
        available_filters=set(),
        container="mp4",
    )
    q = str(int(quality))
    return [
        "-c:v",
        plan.encoder,
        *plan.video_args,
        quality_flag(encoder),
        q,
        "-pix_fmt",
        plan.pixel_format,
        "-tag:v",
        plan.codec_tag,
    ]


def quality_flag(encoder: str) -> str:
    return "-cq" if "nvenc" in encoder else "-crf"


def compression_metrics(*, input_bytes: int, output_bytes: int) -> dict[str, float]:
    ratio = input_bytes / output_bytes if output_bytes else float("inf")
    reduction = (1.0 - output_bytes / input_bytes) * 100.0 if input_bytes else 0.0
    return {
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "compression_ratio": round(ratio, 4),
        "size_reduction_percent": round(reduction, 3),
    }


# ---------------------------------------------------------------------------
# Report schema and overall gate
# ---------------------------------------------------------------------------

_RESULT_KEYS = ("status", "errors", "vmaf", "integrity", "banding")


def compute_overall(results: Sequence[Mapping[str, Any]]) -> str:
    return "PASSED" if results and all(r.get("status") == "PASSED" for r in results) else "FAILED"


def validate_report_schema(report: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    for key in ("schema", "overall", "generated_at", "environment", "results_by_encoder", "comparison_table"):
        if key not in report:
            problems.append(f"missing key: {key}")
    if report.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}; got {report.get('schema')!r}")
    if report.get("overall") not in ("PASSED", "FAILED"):
        problems.append(f"overall must be PASSED or FAILED; got {report.get('overall')!r}")
    by_encoder = report.get("results_by_encoder", {})
    if not isinstance(by_encoder, Mapping):
        problems.append("results_by_encoder must be an object")
        return problems
    for encoder, by_res in by_encoder.items():
        for res, result in by_res.items():
            for key in _RESULT_KEYS:
                if key not in result:
                    problems.append(f"{encoder}/{res}: missing result key {key}")
    if not isinstance(report.get("comparison_table", []), list):
        problems.append("comparison_table must be a list")
    return problems


# ---------------------------------------------------------------------------
# Process helpers (CREATE_NO_WINDOW, DEVNULL stdin, taskkill /T /F on timeout)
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
        ("szExeFile", ctypes.c_wchar * 260),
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


_TH32CS_SNAPPROCESS = 0x2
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


def _process_tree_pids(root_pid: int) -> list[int]:
    kernel32 = _kernel32()
    snapshot = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snapshot in (None, 0, ctypes.c_void_p(-1).value):
        return [root_pid]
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
    tree = [root_pid]
    frontier = [root_pid]
    while frontier:
        parent = frontier.pop()
        for pid, ppid in table.items():
            if ppid == parent and pid not in tree:
                tree.append(pid)
                frontier.append(pid)
    return tree


def _tree_working_set_bytes(root_pid: int) -> int | None:
    if os.name != "nt":
        return None
    kernel32 = _kernel32()
    total = 0
    for pid in _process_tree_pids(root_pid):
        handle = kernel32.OpenProcess(_PROCESS_QUERY_INFORMATION | _PROCESS_VM_READ, False, pid)
        if not handle:
            continue
        try:
            counters = _PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
            if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                total += int(counters.WorkingSetSize)
        finally:
            kernel32.CloseHandle(handle)
    return total


def _nvidia_smi_used_mb() -> float | None:
    exe = shutil.which("nvidia-smi")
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
    values = [float(line) for line in completed.stdout.decode("utf-8", "replace").split() if _is_number(line)]
    return max(values) if values else None


def _is_number(text: str) -> bool:
    return text.strip().replace(".", "", 1).isdigit()


def _nvidia_smi_inventory() -> list[dict[str, str]]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        completed = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            timeout=10,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in completed.stdout.decode("utf-8", "replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            rows.append({"name": parts[0], "memory_total_mb": parts[1]})
    return rows


class _ResourceSampler:
    """Background sampler: peak process-tree WorkingSet and peak device VRAM in use."""

    def __init__(self, pid: int, *, interval_s: float = 0.1, vram_interval_s: float = 0.5) -> None:
        self._pid = pid
        self._interval = interval_s
        self._vram_interval = vram_interval_s
        self._peak_ram: int | None = None
        self._peak_vram: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "_ResourceSampler":
        self._thread.start()
        return self

    def _loop(self) -> None:
        next_vram = 0.0
        while not self._stop.is_set():
            ram = _tree_working_set_bytes(self._pid)
            if ram is not None:
                self._peak_ram = ram if self._peak_ram is None else max(self._peak_ram, ram)
            now = time.monotonic()
            if now >= next_vram:
                vram = _nvidia_smi_used_mb()
                if vram is not None:
                    self._peak_vram = vram if self._peak_vram is None else max(self._peak_vram, vram)
                next_vram = now + self._vram_interval
            self._stop.wait(self._interval)

    def stop(self) -> tuple[float | None, float | None]:
        self._stop.set()
        self._thread.join(timeout=10)
        ram_mb = None if self._peak_ram is None else round(self._peak_ram / (1024 * 1024), 1)
        return ram_mb, self._peak_vram


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
            creationflags=_NO_WINDOW,
        )
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=60)


def _require_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise HarnessError(f"Required executable {name!r} was not found on PATH.")
    return found


def _run_capture(cmd: Sequence[str], *, timeout: float = CAPTURE_TIMEOUT_S) -> tuple[int, bytes, str]:
    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_NO_WINDOW,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        raise HarnessError(f"timed out after {timeout}s: {Path(cmd[0]).name}") from None
    return proc.returncode, out, err.decode("utf-8", "replace")


def _run_encode(cmd: Sequence[str], *, log_path: Path, sample: bool) -> dict[str, Any]:
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            list(cmd),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=_NO_WINDOW,
        )
        sampler = _ResourceSampler(proc.pid).start() if sample else None
        started = time.perf_counter()
        try:
            returncode = proc.wait(timeout=ENCODE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            raise HarnessError(f"encode timed out after {ENCODE_TIMEOUT_S}s") from None
        finally:
            wall = time.perf_counter() - started
            peak_ram, peak_vram = sampler.stop() if sampler else (None, None)
    return {
        "returncode": returncode,
        "wall_seconds": round(wall, 3),
        "peak_ram_mb": peak_ram,
        "peak_vram_mb": peak_vram,
        "log_tail": log_path.read_text(encoding="utf-8", errors="replace")[-800:],
    }


def _ffprobe_json(ffprobe: str, options: Sequence[str], path: Path) -> dict[str, Any]:
    rc, out, err = _run_capture([ffprobe, "-v", "error", *options, "-of", "json", str(path)])
    if rc != 0:
        raise HarnessError(f"ffprobe failed for {path.name}: {err[-400:]}")
    return json.loads(out.decode("utf-8", "replace"))


def _metric_stderr(ffmpeg: str, distorted: Path, reference: Path, graph: str) -> str:
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-nostats",
        "-i", str(distorted), "-i", str(reference),
        "-lavfi", graph, "-f", "null", "-",
    ]  # fmt: skip
    rc, _, err = _run_capture(cmd)
    if rc != 0:
        raise HarnessError(f"metric graph {graph!r} failed: {err[-400:]}")
    return err


def measure_vmaf(ffmpeg: str, distorted: Path, reference: Path) -> float:
    graph = (
        "[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];"
        f"[d][r]libvmaf=n_threads={max(1, os.cpu_count() or 1)}"
    )
    score = parse_vmaf(_metric_stderr(ffmpeg, distorted, reference, graph))
    if score is None:
        raise HarnessError("libvmaf produced no 'VMAF score:' summary line")
    return score


# ---------------------------------------------------------------------------
# Fixture: 10-bit mezzanine with texture, motion, and a dark shadow ramp
# ---------------------------------------------------------------------------


def synthetic_frame_yuv420p10le(index: int, width: int, height: int) -> bytes:
    """Deterministic frame: moving 2-px checker plus fine texture, and a dark 64..128 ramp band."""
    xs = np.arange(width, dtype=np.int64)[None, :]
    ys = np.arange(height, dtype=np.int64)[:, None]
    checker = ((xs + 3 * index) // 2 + ys // 2) % 2
    fine = (xs * 37 + ys * 91 + 13 * index) % 17
    luma = (360 + 90 * checker + 3 * fine).astype(np.uint16)
    r0, r1 = int(0.6 * height), int(0.8 * height)
    ramp = np.round(64.0 + 64.0 * np.arange(width, dtype=np.float64) / (width - 1)).astype(np.uint16)
    luma[r0:r1, :] = ramp[None, :]
    chroma = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    return np.concatenate([luma.ravel(), chroma.ravel(), chroma.ravel()]).astype("<u2").tobytes()


def generate_source(ffmpeg: str, path: Path, *, width: int, height: int, duration: float, log_path: Path) -> int:
    frames = int(round(duration * FPS))
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", SOURCE_PIX_FMT, "-s:v", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-map", "0:v:0", "-map", "1:a:0", "-t", f"{duration}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "6", "-pix_fmt", SOURCE_PIX_FMT, *COLOR_OUTPUT_ARGS,
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log, creationflags=_NO_WINDOW
        )
        try:
            assert proc.stdin is not None
            for index in range(frames):
                proc.stdin.write(synthetic_frame_yuv420p10le(index, width, height))
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            returncode = proc.wait(timeout=CAPTURE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            raise HarnessError("fixture generation timed out") from None
    if returncode != 0 or not path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-400:]
        raise HarnessError(f"fixture generation failed (exit {returncode}): {tail}")
    return frames


def _ramp_strip(ffmpeg: str, path: Path, *, width: int, height: int) -> np.ndarray:
    """10-bit luma of the shadow ramp rows in code units.

    Reads the cropped yuv420p10le frame unconverted; its first plane is the luma
    strip. Converting to a gray format makes swscale apply a range remap.
    """
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-i", str(path), "-frames:v", "1",
        "-vf", "crop=iw:ih/5:0:3*ih/5", "-f", "rawvideo", "-pix_fmt", SOURCE_PIX_FMT, "pipe:1",
    ]  # fmt: skip
    rc, out, err = _run_capture(cmd)
    rows = height // 5
    luma_bytes = rows * width * 2
    if rc != 0 or len(out) < luma_bytes:
        raise HarnessError(f"ramp extraction failed for {path.name}: {err[-300:]}")
    return np.frombuffer(out[:luma_bytes], dtype="<u2").reshape(rows, width)


# ---------------------------------------------------------------------------
# Per-encoder verification
# ---------------------------------------------------------------------------


def _error_envelope(code: str, stage: str, message: str, remediation: str, *, recoverable: bool) -> dict[str, Any]:
    return {
        "code": code,
        "stage": stage,
        "recoverable": recoverable,
        "message": message,
        "remediation": remediation,
        "trace_id": uuid.uuid4().hex,
    }


def _ffprobe_video(ffprobe: str, path: Path) -> dict[str, Any]:
    data = _ffprobe_json(
        ffprobe,
        [
            "-count_frames", "-select_streams", "v:0",
            "-show_entries",
            "stream=nb_read_frames,codec_tag_string,pix_fmt,color_primaries,color_transfer,color_space,color_range",
        ],  # fmt: skip
        path,
    )
    return data["streams"][0]


def _ffprobe_audio(ffprobe: str, path: Path) -> dict[str, Any]:
    data = _ffprobe_json(
        ffprobe,
        ["-select_streams", "a:0", "-show_entries", "stream=duration,sample_rate,channels,codec_name"],
        path,
    )
    streams = data.get("streams") or [{}]
    return streams[0]


def _pts_strictly_increasing(ffprobe: str, path: Path) -> tuple[bool, int]:
    rc, out, err = _run_capture(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
         "-of", "default=nw=1:nk=1", str(path)]  # fmt: skip
    )
    if rc != 0:
        raise HarnessError(f"ffprobe PTS read failed for {path.name}: {err[-300:]}")
    values = [float(line) for line in out.decode("utf-8", "replace").split() if line.strip() not in ("", "N/A")]
    ok = len(values) > 0 and all(b > a for a, b in zip(values, values[1:]))
    return ok, len(values)


def _known(value: str | None) -> bool:
    return value not in (None, "", "unknown", "N/A")


def _color_tuple(stream: Mapping[str, Any]) -> dict[str, str | None]:
    return {key: stream.get(key) for key in ("color_primaries", "color_transfer", "color_space", "color_range")}


def _measure_integrity(
    ctx: Mapping[str, Any], encoder: str, output: Path, source_info: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    ffmpeg, ffprobe = ctx["ffmpeg"], ctx["ffprobe"]
    rc, _, decode_err = _run_capture(
        [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(output), "-f", "null", "-"]
    )
    video = _ffprobe_video(ffprobe, output)
    pts_ok, pts_count = _pts_strictly_increasing(ffprobe, output)
    audio = _ffprobe_audio(ffprobe, output)
    audio_delta = None
    audio_ok = False
    if audio.get("duration") not in (None, "N/A") and source_info["audio_duration"] is not None:
        audio_delta = abs(float(audio["duration"]) - source_info["audio_duration"])
        audio_ok = audio_delta <= AUDIO_DURATION_TOLERANCE_S
    out_color = _color_tuple(video)
    src_color = source_info["color"]
    color_ok = (
        src_color == out_color
        and all(_known(src_color[k]) for k in ("color_primaries", "color_transfer", "color_space"))
    )
    integrity = {
        "decode_ok": rc == 0 and decode_err.strip() == "",
        "decode_stderr": decode_err.strip()[-300:],
        "frames": int(video.get("nb_read_frames", 0) or 0),
        "source_frames": source_info["frames"],
        "frames_match": int(video.get("nb_read_frames", 0) or 0) == source_info["frames"] == pts_count,
        "pts_strictly_increasing": pts_ok,
        "codec_tag": video.get("codec_tag_string"),
        "expected_codec_tag": EXPECTED_TAG[encoder],
        "pix_fmt": video.get("pix_fmt"),
        "audio_duration_delta_s": None if audio_delta is None else round(audio_delta, 6),
        "audio_ok": audio_ok,
        "audio_sample_rate": audio.get("sample_rate"),
        "audio_channels": audio.get("channels"),
        "faststart": check_mp4_moov_before_mdat(output),
        "color": out_color,
        "color_preserved": color_ok,
    }
    integrity["passed"] = bool(
        integrity["decode_ok"]
        and integrity["frames_match"]
        and integrity["pts_strictly_increasing"]
        and integrity["codec_tag"] == integrity["expected_codec_tag"]
        and integrity["pix_fmt"] == SOURCE_PIX_FMT
        and integrity["audio_ok"]
        and integrity["faststart"]
        and integrity["color_preserved"]
    )
    return integrity, video


def _probe_source(ctx: Mapping[str, Any], source: Path) -> dict[str, Any]:
    video = _ffprobe_video(ctx["ffprobe"], source)
    audio = _ffprobe_audio(ctx["ffprobe"], source)
    duration = audio.get("duration")
    return {
        "bytes": source.stat().st_size,
        "frames": int(video["nb_read_frames"]),
        "audio_duration": None if duration in (None, "N/A") else float(duration),
        "color": _color_tuple(video),
        "pix_fmt": video.get("pix_fmt"),
    }


def _write_crop(ctx: Mapping[str, Any], source: Path, output: Path, resolution: str, encoder: str) -> str | None:
    crops_dir = ctx["crops_dir"]
    if crops_dir is None:
        return None
    crop_path = crops_dir / f"{resolution}_{encoder}.png"
    rc, _, err = _run_capture(
        [
            ctx["ffmpeg"], "-nostdin", "-hide_banner", "-v", "error", "-y",
            "-i", str(source), "-i", str(output),
            "-filter_complex",
            "[0:v]crop=iw:ih/2:0:ih/2,format=rgb24[a];[1:v]crop=iw:ih/2:0:ih/2,format=rgb24[b];"
            "[a][b]hstack=inputs=2",
            "-frames:v", "1", str(crop_path),
        ]  # fmt: skip
    )
    if rc != 0 or not crop_path.exists():
        raise HarnessError(f"crop export failed: {err[-300:]}")
    return str(crop_path)


def verify_encoder(
    ctx: Mapping[str, Any],
    *,
    encoder: str,
    resolution: str,
    source: Path,
    source_info: Mapping[str, Any],
    width: int,
    height: int,
) -> dict[str, Any]:
    ffmpeg = ctx["ffmpeg"]
    run_dir: Path = ctx["run_dir"]
    result: dict[str, Any] = {
        "encoder": encoder,
        "resolution": resolution,
        "status": "FAILED",
        "errors": [],
        "quality_flag": quality_flag(encoder),
        "target_vmaf": ctx["target_vmaf"],
        "vmaf_floor": ctx["vmaf_floor"],
        "input_bytes": source_info["bytes"],
        "frames": source_info["frames"],
        "search": {},
        "artifacts": {},
    }
    try:
        def probe(q: int) -> float:
            probe_path = run_dir / f"probe_{encoder}_{resolution}_{q}.mp4"
            cmd = [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(source),
                   "-map", "0:v:0", "-an", *build_encoder_args(encoder, q), *COLOR_OUTPUT_ARGS, str(probe_path)]  # fmt: skip
            run = _run_encode(cmd, log_path=run_dir / f"probe_{encoder}_{resolution}_{q}.log", sample=False)
            if run["returncode"] != 0:
                raise HarnessError(f"probe encode {encoder} q={q} exited {run['returncode']}: {run['log_tail']}")
            score = measure_vmaf(ffmpeg, probe_path, source)
            if not ctx["keep_artifacts"]:
                probe_path.unlink(missing_ok=True)
            return score

        search_started = time.perf_counter()
        lo, hi = QUALITY_RANGE[encoder]
        best_q, search_vmaf, probes, target_met = equal_vmaf_search(
            probe, lo=lo, hi=hi, target=ctx["target_vmaf"]
        )
        result["search"] = {
            "probes": [[q, round(v, 4)] for q, v in probes],
            "wall_seconds": round(time.perf_counter() - search_started, 3),
        }
        result["quality_value"] = best_q
        result["target_met"] = target_met
        result["search_vmaf"] = round(search_vmaf, 4)

        output = run_dir / f"out_{encoder}_{resolution}.mp4"
        baseline_vram = _nvidia_smi_used_mb()
        settings_json = json.dumps(_encoder_settings_dict(encoder, best_q))
        helper_code = (
            "import json, sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(CORE_ROOT)!r}); "
            "from nirmal.core.models_v2 import ConvertSettings; "
            "from nirmal.convert.encoder import run_convert_encode; "
            "cfg = ConvertSettings.model_validate(json.loads(sys.argv[1])); "
            "run_convert_encode(Path(sys.argv[2]), Path(sys.argv[3]), cfg, "
            "container='mp4', color_policy='preserve_source', workdir=Path(sys.argv[4]))"
        )
        final_cmd = [
            sys.executable,
            "-c",
            helper_code,
            settings_json,
            str(source),
            str(output),
            str(run_dir),
        ]
        run = _run_encode(final_cmd, log_path=run_dir / f"out_{encoder}_{resolution}.log", sample=True)
        if run["returncode"] != 0:
            raise HarnessError(f"final encode {encoder} exited {run['returncode']}: {run['log_tail']}")

        sizes = compression_metrics(input_bytes=source_info["bytes"], output_bytes=output.stat().st_size)
        frames = source_info["frames"]
        fps = round(frames / run["wall_seconds"], 3) if run["wall_seconds"] else None
        vmaf = measure_vmaf(ffmpeg, output, source)
        xpsnr_err = _metric_stderr(ffmpeg, output, source, "[0:v][1:v]xpsnr")
        ssim_err = _metric_stderr(ffmpeg, output, source, "[0:v][1:v]ssim")
        psnr_err = _metric_stderr(ffmpeg, output, source, "[0:v][1:v]psnr")
        xpsnr = parse_xpsnr(xpsnr_err) or {"xpsnr_y": None, "xpsnr_min": None}
        integrity, _ = _measure_integrity(ctx, encoder, output, source_info)
        src_strip = _ramp_strip(ffmpeg, source, width=width, height=height)
        out_strip = _ramp_strip(ffmpeg, output, width=width, height=height)
        banding = check_dark_ramp_banding(src_strip, out_strip)
        crop = _write_crop(ctx, source, output, resolution, encoder)

        result.update(
            {
                "vmaf": round(vmaf, 4),
                "xpsnr_y": xpsnr["xpsnr_y"],
                "xpsnr_min": xpsnr["xpsnr_min"],
                "ssim": parse_ssim(ssim_err),
                "psnr": parse_psnr(psnr_err),
                **sizes,
                "wall_seconds": run["wall_seconds"],
                "fps": fps,
                "peak_ram_mb": run["peak_ram_mb"],
                "peak_vram_mb": run["peak_vram_mb"],
                "baseline_vram_mb": baseline_vram,
                "integrity": integrity,
                "banding": banding,
                "crop_png": crop,
            }
        )
        result["artifacts"]["output"] = str(output) if ctx["keep_artifacts"] else None
        if vmaf < ctx["vmaf_floor"]:
            result["errors"].append(
                _error_envelope(
                    "VMAF_BELOW_FLOOR",
                    "measure",
                    f"VMAF {vmaf:.3f} is below the floor {ctx['vmaf_floor']}",
                    "Lower the quality value or raise the encoder budget; see the search probes.",
                    recoverable=True,
                )
            )
        if not integrity["passed"]:
            result["errors"].append(
                _error_envelope(
                    "INTEGRITY_FAILED",
                    "integrity",
                    "One or more container or playback checks failed",
                    "Inspect the integrity block; re-run with --keep-artifacts to examine the output.",
                    recoverable=False,
                )
            )
        if not banding["passed"]:
            result["errors"].append(
                _error_envelope(
                    "BANDING_REGRESSION",
                    "banding",
                    "Dark-ramp banding is worse than the source",
                    "Inspect the crop PNG; consider a 10-bit encoder setting with more grain or dithering.",
                    recoverable=True,
                )
            )
        result["status"] = "PASSED" if not result["errors"] else "FAILED"
    except (HarnessError, OSError, ValueError) as exc:
        result["errors"].append(
            _error_envelope(
                "ENCODER_ERROR",
                "encode_or_measure",
                str(exc),
                "Confirm the encoder is available on this FFmpeg build and the GPU driver is current.",
                recoverable=True,
            )
        )
        result["status"] = "FAILED"
    return result


# ---------------------------------------------------------------------------
# Environment, comparison table, orchestration
# ---------------------------------------------------------------------------


def probe_convert_backend() -> dict[str, str]:
    """Report the active production converter backend."""
    module_file = CORE_ROOT / "nirmal" / "convert" / "encoder.py"
    return {
        "backend": "nirmal_convert_encoder",
        "nirmal_convert_encoder": "active" if module_file.exists() else "absent",
    }


def collect_environment(ffmpeg: str, ffprobe: str, args: argparse.Namespace) -> dict[str, Any]:
    def first_line(exe: str) -> str:
        rc, out, _ = _run_capture([exe, "-hide_banner", "-version"])
        text = out.decode("utf-8", "replace").strip()
        return text.splitlines()[0] if rc == 0 and text else "unknown"

    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ffmpeg": first_line(ffmpeg),
        "ffprobe": first_line(ffprobe),
        "gpus": _nvidia_smi_inventory(),
        "convert_backend": probe_convert_backend(),
        "resolutions": list(args.resolutions),
        "encoders": list(args.encoders),
        "duration_s": args.duration,
        "fps": FPS,
        "source_pix_fmt": SOURCE_PIX_FMT,
    }


def comparison_row(result: Mapping[str, Any]) -> dict[str, Any]:
    integrity = result.get("integrity", {})
    banding = result.get("banding", {})
    return {
        "encoder": result["encoder"],
        "resolution": result["resolution"],
        "status": result["status"],
        "quality_flag": result.get("quality_flag"),
        "quality_value": result.get("quality_value"),
        "target_met": result.get("target_met"),
        "vmaf": result.get("vmaf"),
        "xpsnr_min": result.get("xpsnr_min"),
        "ssim": result.get("ssim"),
        "psnr": result.get("psnr"),
        "compression_ratio": result.get("compression_ratio"),
        "size_reduction_percent": result.get("size_reduction_percent"),
        "fps": result.get("fps"),
        "peak_ram_mb": result.get("peak_ram_mb"),
        "peak_vram_mb": result.get("peak_vram_mb"),
        "banding_passed": banding.get("passed"),
        "integrity_passed": integrity.get("passed"),
    }


def build_report(
    *,
    args: argparse.Namespace,
    environment: Mapping[str, Any],
    results_by_encoder: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    flat = [result for by_res in results_by_encoder.values() for result in by_res.values()]
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "overall": compute_overall(flat),
        "thresholds": {"target_vmaf": args.target_vmaf, "vmaf_floor": args.vmaf_floor},
        "environment": dict(environment),
        "results_by_encoder": {enc: dict(by_res) for enc, by_res in results_by_encoder.items()},
        "comparison_table": [comparison_row(r) for r in flat],
    }


def run_verification(
    args: argparse.Namespace, *, work_root: Path, crops_dir: Path | None, ffmpeg: str, ffprobe: str
) -> dict[str, Any]:
    run_dir = work_root / f"run_{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True)
    ctx = {
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "run_dir": run_dir,
        "crops_dir": crops_dir,
        "target_vmaf": args.target_vmaf,
        "vmaf_floor": args.vmaf_floor,
        "keep_artifacts": args.keep_artifacts,
    }
    results: dict[str, dict[str, dict[str, Any]]] = {encoder: {} for encoder in args.encoders}
    try:
        for resolution in args.resolutions:
            width, height = RESOLUTIONS[resolution]
            source = run_dir / f"source_{resolution}.mp4"
            generate_source(
                ffmpeg, source, width=width, height=height, duration=args.duration,
                log_path=run_dir / f"source_{resolution}.log",
            )  # fmt: skip
            source_info = _probe_source(ctx, source)
            for encoder in args.encoders:
                print(f"[{resolution}] {encoder}: searching equal-VMAF ...", flush=True)
                result = verify_encoder(
                    ctx, encoder=encoder, resolution=resolution, source=source,
                    source_info=source_info, width=width, height=height,
                )  # fmt: skip
                results[encoder][resolution] = result
                print(f"[{resolution}] {encoder}: {result['status']} vmaf={result.get('vmaf')}", flush=True)
    finally:
        if not args.keep_artifacts:
            shutil.rmtree(run_dir, ignore_errors=True)
    return build_report(args=args, environment=collect_environment(ffmpeg, ffprobe, args), results_by_encoder=results)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        validate_run_config(duration=args.duration, target_vmaf=args.target_vmaf, vmaf_floor=args.vmaf_floor)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    forbidden = default_forbidden_roots()
    try:
        output_path = validate_output_json_path(args.output_json, forbidden_roots=forbidden)
        work_root = validate_work_dir(args.work_dir or DEFAULT_WORK_DIR, forbidden_roots=forbidden)
        crops_dir = None
        if args.save_crops_dir:
            crops_dir = validate_work_dir(args.save_crops_dir, forbidden_roots=forbidden)
    except SafePathError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        ffmpeg = _require_tool("ffmpeg")
        ffprobe = _require_tool("ffprobe")
        if crops_dir is not None:
            crops_dir.mkdir(parents=True, exist_ok=True)
        report = run_verification(args, work_root=work_root, crops_dir=crops_dir, ffmpeg=ffmpeg, ffprobe=ffprobe)
    except HarnessError as exc:
        print(f"harness error: {exc}", file=sys.stderr)
        return EXIT_HARNESS_ERROR
    write_json_atomic(output_path, report)
    print(f"overall={report['overall']} report={output_path}", flush=True)
    return EXIT_PASS if report["overall"] == "PASSED" else EXIT_GATE_FAILED


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
