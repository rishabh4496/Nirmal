"""Real, zero-mock Windows GPU & media end-to-end verification for every Nirmal model path.

Drives the real FastAPI application (``nirmal.api.app.create_app``) in-process
through ``fastapi.testclient.TestClient``. The real Bearer-token security
middleware, the real ``ProductionV2Executor``, and the real ``/api/v1/preview``
router all run. Every decode, inference, mux, and probe uses local weights and
local FFmpeg on the CUDA device. Nothing is mocked and nothing is uploaded.

Checks (each one is its own entry in the report):
  1. ``capabilities.health_model_hub_honesty``
     ``/api/v2/health``, ``/api/v2/capabilities``, and ``/api/v1/models/hub``. The
     diffusion candidates ``flashvsr-plus`` and ``seedvr2-3b`` must not report
     ``ready=True`` while the diffusion runtime is absent.
  2. ``preview.*``  Instant Preview via ``/api/v1/preview/frame``:
     ``original``, ``demosaic`` (``kiyo-v4``), ``upscale`` (``fast.span``,
     ``fast.realplksr``, ``fast.realesrgan-x4plus``), and ``demosaic_and_upscale``.
     Each rendered frame must decode as a real PNG/JPEG with a measured ``render_ms``.
  3. ``preview.unload_releases_vram``  ``/api/v1/preview/unload`` releases CUDA memory.
  4. ``v2.<mode>``  All seven API v2 modes submitted to ``POST /api/v2/jobs`` and
     polled to a terminal state. Each output is probed with ffprobe for exact
     frame count, strictly increasing PTS, audio duration (|delta| <= 0.05 s),
     expected dimensions (4x on upscale modes), BT.709 color tags, and an embedded
     subtitle track on subtitle modes. Each job must leave no child processes and
     must release CUDA memory afterwards.
  5. ``*.kiyo-ltx-v1.2``  Opt-in (``--include-ltx``). LTX-2.5 22B is
     Non-Commercial with a slow cold load, so it is skipped by default.

Test media: a generated 12-frame 192x128 24 fps H.264 + AAC MP4 with a real
pixelated block region and a real audio track (Windows SAPI speech when
available, otherwise a 440 Hz tone). It is written only under the per-run work
directory, never under the model roots or ``F:\\kukkiri``.

Exit codes:
  0  Every non-skipped check passed and at least one check passed.
  1  One or more checks failed.
  2  CLI argument or safe-path validation error.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import datetime as dt
import gc
import hashlib
import json
import math
import multiprocessing
import os
import platform
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = REPO_ROOT / "nirmal-core"
if CORE_ROOT.is_dir() and str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

REPORT_SCHEMA = "nirmal.verify_all_models_e2e/1"
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

DEFAULT_KUKKIRI_ROOT = Path(r"F:\kukkiri")
FALLBACK_MAIN_MODELS_ROOT = Path(r"F:\Nirmal\nirmal-core\models")

TEST_WIDTH = 192
TEST_HEIGHT = 128
TEST_FPS = 24
TEST_FRAME_COUNT = 12
TEST_DURATION_SECONDS = TEST_FRAME_COUNT / TEST_FPS  # 0.5 s
UPSCALE_FACTOR = 4.0
AUDIO_TOLERANCE_SECONDS = 0.05
MAX_RESIDUAL_CUDA_MB = 64.0
DEFAULT_JOB_TIMEOUT_SECONDS = 900.0
JOB_POLL_INTERVAL_SECONDS = 0.5
CHILD_EXIT_GRACE_SECONDS = 10.0

# Raw v2 job states are lowercase on the wire. Consumers keep the raw value.
JOB_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled", "stopped", "skipped"})
JOB_SUCCESS_STATE = "completed"

DIFFUSION_CANDIDATE_IDS = ("flashvsr-plus", "seedvr2-3b")
CHECK_STATUSES = frozenset({"passed", "failed", "skipped"})
COLOR_EXPECTED = "bt709"
LTX_MODEL_ID = "kiyo-ltx-v1.2"
SKIP_LTX_REASON = "Skipped by default (--include-ltx not passed): LTX-2.5 22B is Non-Commercial with a ~180 s cold load."
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]{1,31}://")
_DATA_URL_RE = re.compile(r"^data:image/(png|jpeg);base64,([A-Za-z0-9+/=]+)$")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
_NON_LEAK_PROCESS_NAMES = frozenset({"conhost.exe", "powershell.exe", "pwsh.exe"})
TTS_PHRASE = "Hello from Nirmal."


class SafePathError(ValueError):
    """Raised when a CLI or output path violates local safety invariants."""


@dataclass(frozen=True)
class PreviewCase:
    name: str
    render_mode: str
    upscale_model_id: str
    restoration_model_id: str = "kiyo-v4"


@dataclass(frozen=True)
class V2ModeCase:
    mode: str
    restores: bool
    upscales: bool
    subtitles: bool


@dataclass
class ClipFixture:
    """The real generated test media and its verified source properties."""

    path: Path
    audio_source: str
    source_audio_seconds: float
    frame_count: int
    width: int
    height: int


@dataclass
class CheckResult:
    """Structured outcome for one end-to-end check."""

    name: str
    status: Literal["passed", "failed", "skipped"]
    enabled: bool
    elapsed_seconds: float
    fps: float | None = None
    peak_vram_mb: float | None = None
    output_dimensions: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PREVIEW_CASES: tuple[PreviewCase, ...] = (
    PreviewCase("preview.original", "original", "fast.span"),
    PreviewCase("preview.demosaic.kiyo-v4", "demosaic", "fast.span"),
    PreviewCase("preview.upscale.fast.span", "upscale", "fast.span"),
    PreviewCase("preview.upscale.fast.realplksr", "upscale", "fast.realplksr"),
    PreviewCase("preview.upscale.fast.realesrgan-x4plus", "upscale", "fast.realesrgan-x4plus"),
    PreviewCase("preview.demosaic_and_upscale.kiyo-v4", "demosaic_and_upscale", "fast.span"),
)

V2_MODE_CASES: tuple[V2ModeCase, ...] = (
    V2ModeCase("subtitle_only", restores=False, upscales=False, subtitles=True),
    V2ModeCase("restore_only", restores=True, upscales=False, subtitles=False),
    V2ModeCase("upscale_only", restores=False, upscales=True, subtitles=False),
    V2ModeCase("restore_only_and_subtitle", restores=True, upscales=False, subtitles=True),
    V2ModeCase("upscale_only_and_subtitle", restores=False, upscales=True, subtitles=True),
    V2ModeCase("restore_then_upscale", restores=True, upscales=True, subtitles=False),
    V2ModeCase("restore_then_upscale_and_subtitle", restores=True, upscales=True, subtitles=True),
)

LTX_PREVIEW_CASE = PreviewCase(
    "preview.demosaic.kiyo-ltx-v1.2", "demosaic", "fast.span", restoration_model_id=LTX_MODEL_ID
)
LTX_V2_CASE = V2ModeCase("restore_only", restores=True, upscales=False, subtitles=False)
LTX_V2_CHECK_NAME = "v2.restore_only.kiyo-ltx-v1.2"


def planned_check_names(include_ltx: bool) -> list[str]:
    """Return every check name the run should report, in report order."""
    names = ["capabilities.health_model_hub_honesty"]
    names += [case.name for case in PREVIEW_CASES]
    names.append("preview.unload_releases_vram")
    names += [f"v2.{case.mode}" for case in V2_MODE_CASES]
    if include_ltx:
        names += [LTX_PREVIEW_CASE.name, LTX_V2_CHECK_NAME]
    return names


# ---------------------------------------------------------------------------
# Safe path validation and per-run work directory
# ---------------------------------------------------------------------------


def _canonical_path_str(path: str | Path) -> str:
    try:
        resolved = Path(path).expanduser().resolve(strict=False)
    except OSError:
        resolved = Path(os.path.abspath(str(path)))
    return os.path.normcase(os.path.abspath(str(resolved)))


def is_path_within(candidate: str | Path, root: str | Path) -> bool:
    """Return True when ``candidate`` equals or lies inside ``root``."""
    cand = _canonical_path_str(candidate)
    base = _canonical_path_str(root)
    try:
        return os.path.commonpath([cand, base]) == base
    except ValueError:
        return False


def validate_writable_path(
    raw_path: str | Path,
    *,
    label: str,
    forbidden_roots: Sequence[str | Path] = (),
) -> Path:
    """Validate a local writable path that is not inside any read-only root."""
    text = str(raw_path).strip()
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
            raise SafePathError(
                f"{label} ({resolved}) must not reside inside read-only/forbidden root ({root})."
            )
    return resolved


def validate_output_json_path(
    raw_path: str | Path,
    *,
    forbidden_roots: Sequence[str | Path] = (),
) -> Path:
    """Validate that ``--output-json`` targets a writable ``.json`` file path."""
    resolved = validate_writable_path(raw_path, label="output_json", forbidden_roots=forbidden_roots)
    if resolved.suffix.casefold() != ".json":
        raise SafePathError(f"output_json must end with '.json'; got {resolved.name!r}")
    if resolved.exists() and resolved.is_dir():
        raise SafePathError(f"output_json points to an existing directory: {resolved}")
    return resolved


def create_run_work_dir(base: Path | None, *, keep: bool) -> tuple[Path, tempfile.TemporaryDirectory[str] | None]:
    """Create an isolated per-run directory.

    With ``base`` set, a unique ``nirmal_e2e_<uuid>`` subdirectory is created under
    it, so files already in ``base`` are never touched. Without ``base``, a fresh
    temp directory is created. Cleanup removes only the directory this run created.
    """
    if base is None:
        if keep:
            return Path(tempfile.mkdtemp(prefix="nirmal_e2e_all_models_")).resolve(), None
        managed = tempfile.TemporaryDirectory(prefix="nirmal_e2e_all_models_")
        return Path(managed.name).resolve(), managed
    base.mkdir(parents=True, exist_ok=True)
    run_dir = base / f"nirmal_e2e_{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir.resolve(), None


def cleanup_run_work_dir(run_dir: Path, *, keep: bool, managed: tempfile.TemporaryDirectory[str] | None) -> None:
    """Remove the run directory unless ``keep`` is set. Never removes a parent directory."""
    if keep:
        return
    if managed is not None:
        managed.cleanup()
        return
    if run_dir.name.startswith("nirmal_e2e_") and run_dir.is_dir():
        shutil.rmtree(run_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Model root resolution (server configuration, never client-supplied)
# ---------------------------------------------------------------------------


def _main_repo_root_from_git() -> Path | None:
    """Return the main checkout root for this worktree via ``git rev-parse``."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    common_path = Path(completed.stdout.strip())
    if not common_path.is_absolute():
        common_path = (REPO_ROOT / common_path).resolve(strict=False)
    return common_path.parent


def resolve_models_root(explicit: str | Path | None = None) -> Path:
    """Locate the local model root that holds ``restoration/``, ``upscale/``, and ``subtitles/``.

    Order: explicit override, ``NIRMAL_E2E_MODELS_ROOT``, this checkout's
    ``nirmal-core/models``, the main checkout's ``nirmal-core/models`` (via the git
    common dir), then the documented fallback path.
    """
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve(strict=False)
    env_root = os.environ.get("NIRMAL_E2E_MODELS_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve(strict=False)
    candidates: list[Path] = [CORE_ROOT / "models"]
    main_root = _main_repo_root_from_git()
    if main_root is not None:
        candidates.append(main_root / "nirmal-core" / "models")
    candidates.append(FALLBACK_MAIN_MODELS_ROOT)
    for candidate in candidates:
        if (candidate / "subtitles" / "faster-whisper-small").is_dir() and (candidate / "upscale").is_dir():
            return candidate.resolve(strict=False)
    return candidates[0].resolve(strict=False)


def configure_offline_model_env(models_root: Path) -> dict[str, str]:
    """Point the real app at local model roots and force offline execution."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    settings = {
        "NIRMAL_RESTORATION_MODEL_ROOT": str(models_root / "restoration"),
        "NIRMAL_WEIGHTS_ROOTS": str(models_root / "restoration"),
        "NIRMAL_UPSCALE_MODEL_ROOT": str(models_root / "upscale"),
        "NIRMAL_SUBTITLE_MODEL_ROOT": str(models_root / "subtitles"),
    }
    os.environ.update(settings)
    return settings


# ---------------------------------------------------------------------------
# Subprocess, media, CUDA, and process-tree helpers
# ---------------------------------------------------------------------------


def _require_executable(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"Required executable {name!r} was not found on PATH.")
    return found


def _run_subprocess(
    command: Sequence[str],
    *,
    timeout: float = 180.0,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        list(command),
        capture_output=True,
        timeout=timeout,
        env=dict(env) if env is not None else None,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _ffprobe_json(ffprobe: str, path: Path) -> dict[str, Any]:
    completed = _run_subprocess(
        [ffprobe, "-v", "error", "-count_frames", "-show_format", "-show_streams", "-of", "json", str(path)],
        timeout=120.0,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()[-600:]
        raise RuntimeError(f"ffprobe failed on {path.name} (exit {completed.returncode}): {detail}")
    return json.loads(completed.stdout.decode("utf-8", errors="replace"))


def _ffprobe_video_pts(ffprobe: str, path: Path) -> list[float]:
    completed = _run_subprocess(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
        timeout=120.0,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"ffprobe frame timestamps failed on {path.name}: {detail}")
    values: list[float] = []
    for line in completed.stdout.decode("utf-8", errors="replace").splitlines():
        text = line.strip().rstrip(",")
        if text and text.upper() != "N/A":
            values.append(float(text))
    return values


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_strictly_increasing(values: Sequence[float]) -> bool:
    return all(later > earlier for earlier, later in zip(values, values[1:]))


def _cuda_reset_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _cuda_peak_allocated_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return None


def _cuda_release_and_measure_mb() -> tuple[float | None, float | None]:
    """Release Python and CUDA caches; return (allocated_mb, reserved_mb)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            torch.cuda.synchronize()
            allocated = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
            reserved = round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2)
            return allocated, reserved
    except Exception:
        pass
    return None, None


def _list_child_processes() -> dict[int, str] | None:
    """Return live direct children of this process as ``{pid: name}``, or None if unobservable.

    Reads the Windows process table (``Win32_Process``), because psutil is not a
    declared dependency. The probing PowerShell process and its console host are
    excluded from the result.
    """
    if os.name != "nt":
        return None
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if not powershell:
        return None
    script = (
        f"$me = $PID; Get-CimInstance Win32_Process -Filter 'ParentProcessId={os.getpid()}' "
        "| Where-Object { $_.ProcessId -ne $me } "
        "| ForEach-Object { \"$($_.ProcessId)|$($_.Name)\" }"
    )
    completed = _run_subprocess([powershell, "-NoProfile", "-NonInteractive", "-Command", script], timeout=60.0)
    if completed.returncode != 0:
        return None
    children: dict[int, str] = {}
    for line in completed.stdout.decode("utf-8", errors="replace").splitlines():
        pid_text, _, name = line.strip().partition("|")
        if not pid_text.isdigit() or name.casefold() in _NON_LEAK_PROCESS_NAMES:
            continue
        children[int(pid_text)] = name
    return children


def _wait_for_no_new_children(baseline: Mapping[int, str], timeout: float) -> dict[int, str] | None:
    """Poll until no child outside ``baseline`` remains. Returns leftovers, or None if unobservable."""
    deadline = time.monotonic() + timeout
    while True:
        current = _list_child_processes()
        if current is None:
            return None
        leftovers = {pid: name for pid, name in current.items() if pid not in baseline}
        if not leftovers or time.monotonic() >= deadline:
            return leftovers
        time.sleep(0.5)


def _collect_host_info(models_root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "repo_root": str(REPO_ROOT),
        "nirmal_core_root": str(CORE_ROOT),
        "models_root": str(models_root),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_total_vram_mb": None,
        "torch_version": None,
        "torch_cuda_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["gpu_name"] = props.name
            info["gpu_total_vram_mb"] = round(props.total_memory / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# Image validation for preview data URLs
# ---------------------------------------------------------------------------


def _image_dimensions(data: bytes) -> tuple[str, int, int] | None:
    if data.startswith(_PNG_SIGNATURE) and len(data) >= 24 and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        return "png", int(width), int(height)
    if data[:2] == b"\xff\xd8":
        index = 2
        while index + 9 <= len(data):
            if data[index] != 0xFF:
                index += 1
                continue
            marker = data[index + 1]
            if marker == 0xFF:
                index += 1
                continue
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                index += 2
                continue
            segment_length = struct.unpack(">H", data[index + 2:index + 4])[0]
            if marker in _JPEG_SOF_MARKERS:
                height, width = struct.unpack(">HH", data[index + 5:index + 9])
                return "jpeg", int(width), int(height)
            index += 2 + segment_length
    return None


def decode_image_data_url(url: Any) -> dict[str, Any]:
    """Decode a ``data:image/(png|jpeg);base64`` URL and return its format and dimensions.

    Raises ``ValueError`` for anything that is not a well-formed, non-empty image.
    """
    if not isinstance(url, str):
        raise ValueError("image payload is not a string")
    match = _DATA_URL_RE.match(url)
    if match is None:
        raise ValueError("image payload is not a base64 data:image/png or data:image/jpeg URL")
    try:
        data = base64.b64decode(match.group(2), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"image base64 is malformed: {exc}") from exc
    if not data:
        raise ValueError("image payload decodes to zero bytes")
    dims = _image_dimensions(data)
    if dims is None:
        raise ValueError(f"payload is not a parseable {match.group(1).upper()} image")
    fmt, width, height = dims
    if fmt != match.group(1):
        raise ValueError(f"declared {match.group(1)} but bytes are {fmt}")
    if width <= 0 or height <= 0:
        raise ValueError(f"image has non-positive dimensions {width}x{height}")
    return {"format": fmt, "width": width, "height": height, "bytes": len(data)}


# ---------------------------------------------------------------------------
# Output media verification (ffprobe on real encoded artifacts)
# ---------------------------------------------------------------------------


def verify_output_media(
    ffprobe: str,
    path: Path,
    *,
    expected_size: tuple[int, int],
    source_audio_seconds: float,
    require_subtitles: bool,
) -> tuple[dict[str, Any], list[str]]:
    """Probe a real output file and return ``(metrics, violations)``."""
    errors: list[str] = []
    probe = _ffprobe_json(ffprobe, path)
    streams = probe.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    subtitle_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    metrics: dict[str, Any] = {
        "container_format": (probe.get("format") or {}).get("format_name"),
        "video_stream_count": len(video_streams),
        "audio_stream_count": len(audio_streams),
        "subtitle_stream_count": len(subtitle_streams),
    }
    if len(video_streams) != 1:
        errors.append(f"expected exactly 1 video stream, found {len(video_streams)}")
        return metrics, errors
    video = video_streams[0]

    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    metrics["width"] = width
    metrics["height"] = height
    metrics["video_codec"] = video.get("codec_name")
    if (width, height) != tuple(expected_size):
        errors.append(f"expected {expected_size[0]}x{expected_size[1]}, got {width}x{height}")

    frame_count_read = int(video.get("nb_read_frames") or 0)
    metrics["frame_count"] = frame_count_read
    if frame_count_read != TEST_FRAME_COUNT:
        errors.append(f"expected exactly {TEST_FRAME_COUNT} frames, got {frame_count_read}")

    pts = _ffprobe_video_pts(ffprobe, path)
    metrics["pts_count"] = len(pts)
    metrics["pts_first_seconds"] = pts[0] if pts else None
    metrics["pts_last_seconds"] = pts[-1] if pts else None
    if len(pts) != TEST_FRAME_COUNT:
        errors.append(f"PTS list has {len(pts)} entries, expected {TEST_FRAME_COUNT}")
    if not is_strictly_increasing(pts):
        errors.append("video PTS is not strictly monotonic")

    color_tags = {
        "color_space": video.get("color_space"),
        "color_primaries": video.get("color_primaries"),
        "color_transfer": video.get("color_transfer"),
    }
    metrics["color"] = color_tags
    for key, value in color_tags.items():
        if value != COLOR_EXPECTED:
            errors.append(f"{key} is {value!r}, expected {COLOR_EXPECTED!r}")

    if not audio_streams:
        errors.append("no audio stream preserved in output")
    else:
        audio = audio_streams[0]
        raw_duration = audio.get("duration") or (probe.get("format") or {}).get("duration")
        if raw_duration is None:
            errors.append("output audio duration is unavailable from ffprobe")
        else:
            audio_duration = float(raw_duration)
            delta = audio_duration - source_audio_seconds
            metrics["audio_duration_seconds"] = round(audio_duration, 4)
            metrics["audio_delta_seconds"] = round(delta, 4)
            if abs(delta) > AUDIO_TOLERANCE_SECONDS:
                errors.append(
                    f"audio duration delta {delta:+.4f}s exceeds {AUDIO_TOLERANCE_SECONDS}s "
                    f"(source {source_audio_seconds:.4f}s, output {audio_duration:.4f}s)"
                )
        metrics["audio_codec"] = audio.get("codec_name")
        metrics["audio_sample_rate"] = audio.get("sample_rate")
        metrics["audio_channels"] = audio.get("channels")

    if require_subtitles and not subtitle_streams:
        errors.append("subtitle mode produced no embedded subtitle stream")
    return metrics, errors


# ---------------------------------------------------------------------------
# Real test-media fixture (pixelated region + real audio)
# ---------------------------------------------------------------------------


def _synthesize_speech_wav(wav_path: Path, text: str) -> tuple[bool, str]:
    """Synthesize spoken English via Windows SAPI. Returns ``(ok, voice_or_reason)``."""
    if os.name != "nt":
        return False, "Windows SAPI is only available on Windows."
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if not powershell:
        return False, "powershell.exe not found for SAPI speech synthesis."
    ps_script = (
        "$ErrorActionPreference = 'Stop'; "
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$voices = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled }); "
        "if ($voices.Count -eq 0) { $synth.Dispose(); Write-Error 'No enabled SAPI voices'; exit 3 } "
        "$enVoice = $voices | Where-Object { $_.VoiceInfo.Culture.Name -like 'en-*' } | Select-Object -First 1; "
        "if ($null -ne $enVoice) { $synth.SelectVoice($enVoice.VoiceInfo.Name) } "
        "$synth.SetOutputToWaveFile($env:NIRMAL_E2E_TTS_WAV); "
        "$synth.Speak($env:NIRMAL_E2E_TTS_TEXT); "
        "$synth.Dispose(); "
        "if ($null -ne $enVoice) { Write-Output $enVoice.VoiceInfo.Name } else { Write-Output 'default' }"
    )
    env = dict(os.environ)
    env["NIRMAL_E2E_TTS_WAV"] = str(wav_path.resolve(strict=False))
    env["NIRMAL_E2E_TTS_TEXT"] = text
    completed = _run_subprocess([powershell, "-NoProfile", "-NonInteractive", "-Command", ps_script], timeout=60.0, env=env)
    if completed.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 1024:
        detail = completed.stderr.decode("utf-8", errors="replace").strip() or f"exit {completed.returncode}"
        return False, f"SAPI speech synthesis unavailable: {detail[-300:]}"
    voice = completed.stdout.decode("utf-8", errors="replace").strip() or "default"
    return True, voice


def build_test_clip_command(ffmpeg: str, output_mp4: Path, *, audio_source: Path | None) -> list[str]:
    """Return the FFmpeg command that writes the 12-frame 192x128 24 fps test clip.

    The video is a moving test pattern with a real pixelated 64x48 block region
    (area-downscaled, then nearest-neighbour upscaled). The audio is ``audio_source``
    when given, otherwise a 440 Hz tone.
    """
    filter_graph = (
        "[0:v]split=2[base][src];"
        "[src]crop=64:48:64:40,scale=8:6:flags=area,scale=64:48:flags=neighbor[pix];"
        "[base][pix]overlay=64:40[v]"
    )
    command = [
        ffmpeg,
        "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={TEST_WIDTH}x{TEST_HEIGHT}:rate={TEST_FPS}:duration={TEST_DURATION_SECONDS:.3f}",
    ]
    if audio_source is None:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={TEST_DURATION_SECONDS:.3f}"]
    else:
        command += ["-i", str(audio_source)]
    command += [
        "-filter_complex", filter_graph,
        "-map", "[v]", "-map", "1:a:0",
        "-frames:v", str(TEST_FRAME_COUNT),
        "-t", f"{TEST_DURATION_SECONDS:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-bf", "0",
        # The -color_* flags alone do not reach libx264's VUI; x264-params writes the BT.709 tags.
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "1",
        str(output_mp4),
    ]
    return command


def generate_test_clip(media_dir: Path, *, ffmpeg: str, ffprobe: str) -> ClipFixture:
    """Create the real test MP4 under ``media_dir`` and verify its frame count and audio."""
    media_dir.mkdir(parents=True, exist_ok=True)
    speech_wav = media_dir / "speech.wav"
    audio_source: Path | None = None
    audio_label = "440Hz_tone"
    ok, detail = _synthesize_speech_wav(speech_wav, TTS_PHRASE)
    if ok:
        audio_source = speech_wav
        audio_label = f"sapi_speech:{detail}"
    output = media_dir / "e2e_pixelated_192x128_12f.mp4"
    completed = _run_subprocess(build_test_clip_command(ffmpeg, output, audio_source=audio_source), timeout=120.0)
    if completed.returncode != 0 or not output.is_file():
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()[-600:]
        raise RuntimeError(f"FFmpeg failed to generate the test clip: {stderr}")

    probe = _ffprobe_json(ffprobe, output)
    video = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None)
    if video is None or audio is None:
        raise RuntimeError("Generated test clip is missing a video or audio stream.")
    frame_count = int(video.get("nb_read_frames") or video.get("nb_frames") or 0)
    if frame_count != TEST_FRAME_COUNT:
        raise RuntimeError(f"Generated test clip has {frame_count} frames, expected {TEST_FRAME_COUNT}.")
    audio_seconds = float(audio.get("duration") or (probe.get("format") or {}).get("duration") or 0.0)
    if audio_seconds <= 0.0:
        raise RuntimeError("Generated test clip has zero-length audio.")
    return ClipFixture(
        path=output,
        audio_source=audio_label,
        source_audio_seconds=round(audio_seconds, 4),
        frame_count=frame_count,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
    )


# ---------------------------------------------------------------------------
# Report builder, schema validator, and atomic writer
# ---------------------------------------------------------------------------


def build_report(
    *,
    checks: Sequence[CheckResult],
    host: Mapping[str, Any],
    config: Mapping[str, Any],
    total_elapsed_seconds: float,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Assemble the JSON report. Exit 0 only when every non-skipped check passed."""
    timestamp = generated_utc or dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    checks_map: dict[str, dict[str, Any]] = {}
    enabled = passed = failed = skipped = 0
    peak_vrams: list[float] = []
    for check in checks:
        if check.name in checks_map:
            raise ValueError(f"duplicate check name: {check.name}")
        checks_map[check.name] = check.to_dict()
        if check.enabled:
            enabled += 1
        if check.status == "passed":
            passed += 1
        elif check.status == "failed":
            failed += 1
        else:
            skipped += 1
        if check.peak_vram_mb is not None and math.isfinite(check.peak_vram_mb):
            peak_vrams.append(float(check.peak_vram_mb))

    overall_status = "passed" if (failed == 0 and passed > 0) else "failed"
    exit_code = EXIT_PASS if overall_status == "passed" else EXIT_FAIL
    return {
        "schema": REPORT_SCHEMA,
        "generated_utc": timestamp,
        "host": dict(host),
        "config": dict(config),
        "checks": checks_map,
        "summary": {
            "total_checks": len(checks),
            "enabled_checks": enabled,
            "passed_checks": passed,
            "failed_checks": failed,
            "skipped_checks": skipped,
            "overall_status": overall_status,
            "total_elapsed_seconds": round(float(total_elapsed_seconds), 3),
            "peak_vram_mb": round(max(peak_vrams), 2) if peak_vrams else None,
        },
        "exit_code": exit_code,
    }


def validate_report_schema(report: Mapping[str, Any]) -> list[str]:
    """Return schema violations for a report dictionary (empty list when valid)."""
    errors: list[str] = []
    required_top = ("schema", "generated_utc", "host", "config", "checks", "summary", "exit_code")
    for key in required_top:
        if key not in report:
            errors.append(f"missing top-level key: {key}")
    if errors:
        return errors
    if report["schema"] != REPORT_SCHEMA:
        errors.append(f"unexpected schema: {report['schema']!r} != {REPORT_SCHEMA!r}")
    if not isinstance(report["generated_utc"], str) or not report["generated_utc"].endswith("Z"):
        errors.append("generated_utc must be an ISO-8601 UTC string ending in 'Z'")
    if not isinstance(report["host"], Mapping):
        errors.append("host must be a mapping")
    if not isinstance(report["config"], Mapping):
        errors.append("config must be a mapping")

    checks = report["checks"]
    if not isinstance(checks, Mapping):
        errors.append("checks must be a mapping")
    else:
        if not checks:
            errors.append("checks must not be empty")
        for name, entry in checks.items():
            if not isinstance(entry, Mapping):
                errors.append(f"check {name!r} must be a mapping")
                continue
            for field_name in ("name", "status", "enabled", "elapsed_seconds", "metrics", "artifacts"):
                if field_name not in entry:
                    errors.append(f"check {name!r} missing field {field_name!r}")
            if entry.get("name") != name:
                errors.append(f"check {name!r} has mismatched name {entry.get('name')!r}")
            if entry.get("status") not in CHECK_STATUSES:
                errors.append(f"check {name!r} has invalid status {entry.get('status')!r}")
            if not isinstance(entry.get("enabled"), bool):
                errors.append(f"check {name!r} enabled must be bool")
            if entry.get("status") == "passed" and entry.get("error") is not None:
                errors.append(f"check {name!r} is passed but carries an error")
            if entry.get("status") == "failed" and not entry.get("error"):
                errors.append(f"check {name!r} is failed without an error message")
            elapsed = entry.get("elapsed_seconds")
            if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or elapsed < 0:
                errors.append(f"check {name!r} elapsed_seconds must be a non-negative number")

    summary = report["summary"]
    if not isinstance(summary, Mapping):
        errors.append("summary must be a mapping")
    else:
        for key in (
            "total_checks", "enabled_checks", "passed_checks", "failed_checks",
            "skipped_checks", "overall_status", "total_elapsed_seconds", "peak_vram_mb",
        ):
            if key not in summary:
                errors.append(f"summary missing field {key!r}")
        if summary.get("overall_status") not in {"passed", "failed"}:
            errors.append(f"summary.overall_status invalid: {summary.get('overall_status')!r}")
        expected_exit = EXIT_PASS if summary.get("overall_status") == "passed" else EXIT_FAIL
        if report.get("exit_code") != expected_exit:
            errors.append(f"exit_code {report.get('exit_code')!r} disagrees with overall_status")
    return errors


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    try:
        tmp_path.write_text(encoded, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_all_models_e2e.py",
        description="Real, zero-mock Windows GPU & media E2E verification for every Nirmal model path.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Write the structured JSON report here (atomic write; path must end in .json).",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help="Parent directory for a unique per-run subdirectory. Existing contents are never deleted.",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        default=False,
        help="Keep the per-run working directory after the run finishes.",
    )
    parser.add_argument(
        "--include-ltx",
        action="store_true",
        default=False,
        help="Opt in to the LTX-2.5 22B (kiyo-ltx-v1.2) checks. Off by default: Non-Commercial and slow cold load.",
    )
    parser.add_argument(
        "--models-root",
        type=str,
        default=None,
        help="Override the local model root that holds restoration/, upscale/, and subtitles/.",
    )
    parser.add_argument(
        "--job-timeout-seconds",
        type=float,
        default=DEFAULT_JOB_TIMEOUT_SECONDS,
        help="Per-job wall-clock timeout for v2 jobs (default: 900).",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not math.isfinite(args.job_timeout_seconds) or args.job_timeout_seconds <= 0:
        parser.error("--job-timeout-seconds must be a positive finite number")
    return args


# ---------------------------------------------------------------------------
# Check helpers
# ---------------------------------------------------------------------------


def _failed(name: str, started: float, error: str, **extra: Any) -> CheckResult:
    return CheckResult(
        name=name,
        status="failed",
        enabled=True,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        error=error,
        **extra,
    )


def _guarded(name: str, body: Callable[[float], CheckResult]) -> CheckResult:
    """Run a check body; convert unexpected exceptions into a failed CheckResult."""
    started = time.perf_counter()
    try:
        return body(started)
    except Exception as exc:
        _cuda_release_and_measure_mb()
        return CheckResult(
            name=name,
            status="failed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            error=f"{type(exc).__name__}: {exc}",
            metrics={"traceback_tail": traceback.format_exc()[-1200:]},
        )


def skipped_check(name: str, reason: str) -> CheckResult:
    return CheckResult(name=name, status="skipped", enabled=False, elapsed_seconds=0.0, skip_reason=reason)


def failed_dependency(name: str, reason: str) -> CheckResult:
    return CheckResult(name=name, status="failed", enabled=True, elapsed_seconds=0.0, error=reason)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _response_detail(response: Any) -> str:
    try:
        payload = response.json()
    except Exception:
        return str(response.text)[:300]
    return json.dumps(payload, sort_keys=True)[:600]


# ---------------------------------------------------------------------------
# Check 1: Capabilities, health, and Model Hub honesty
# ---------------------------------------------------------------------------


def run_check_capabilities_honesty(client: Any, token: str) -> CheckResult:
    name = "capabilities.health_model_hub_honesty"

    def body(started: float) -> CheckResult:
        health = client.get("/api/v2/health", headers=_auth(token))
        caps = client.get("/api/v2/capabilities", headers=_auth(token))
        hub = client.get("/api/v1/models/hub", headers=_auth(token))
        for label, response in (("health", health), ("capabilities", caps), ("models/hub", hub)):
            if response.status_code != 200:
                return _failed(name, started, f"{label} returned HTTP {response.status_code}: {_response_detail(response)}")

        health_body = health.json()
        caps_body = caps.json()
        hub_body = hub.json()
        problems: list[str] = []
        if health_body.get("http_ready") is not True or health_body.get("state") != "ready":
            problems.append(
                f"health state/http_ready unexpected: {health_body.get('state')!r}/{health_body.get('http_ready')!r}"
            )
        if not isinstance(health_body.get("processing_workers_ready"), bool):
            problems.append("health.processing_workers_ready is not a bool")
        for key in ("host", "gpu_probe", "gpus", "media_tools", "pipeline"):
            if key not in caps_body:
                problems.append(f"capabilities missing {key!r}")

        items = {item.get("model_id"): item for item in hub_body.get("items", []) if isinstance(item, Mapping)}
        diffusion_report: dict[str, Any] = {}
        for model_id in DIFFUSION_CANDIDATE_IDS:
            item = items.get(model_id)
            if item is None:
                diffusion_report[model_id] = {"present_in_catalog": False, "ready": False, "reason": None}
                continue
            ready = item.get("ready")
            reason = item.get("reason")
            diffusion_report[model_id] = {"present_in_catalog": True, "ready": ready, "reason": reason}
            if ready is not False:
                problems.append(f"{model_id} reports ready={ready!r} while the diffusion runtime is absent")
            elif not reason:
                problems.append(f"{model_id} is not ready but gives no reason")

        kiyo = items.get("kiyo-v4")
        metrics = {
            "health": {
                "state": health_body.get("state"),
                "http_ready": health_body.get("http_ready"),
                "processing_workers_ready": health_body.get("processing_workers_ready"),
                "available_engine_count": health_body.get("available_engine_count"),
            },
            "gpus": [g.get("name") for g in caps_body.get("gpus", []) if isinstance(g, Mapping)],
            "hub_roots": hub_body.get("roots"),
            "diffusion_candidates": diffusion_report,
            "kiyo_v4_hub": (
                {"ready": kiyo.get("ready"), "reason": kiyo.get("reason"), "installed": kiyo.get("installed")}
                if kiyo else None
            ),
        }
        if problems:
            return _failed(name, started, "; ".join(problems), metrics=metrics)
        return CheckResult(
            name=name,
            status="passed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            metrics=metrics,
        )

    return _guarded(name, body)


# ---------------------------------------------------------------------------
# Check 2 & 3: Instant Preview API and VRAM release
# ---------------------------------------------------------------------------


def run_check_preview_case(client: Any, token: str, clip: ClipFixture, case: PreviewCase) -> CheckResult:
    name = case.name

    def body(started: float) -> CheckResult:
        _cuda_release_and_measure_mb()
        _cuda_reset_peak()
        payload = {
            "path": str(clip.path),
            "frame_index": 0,
            "render_mode": case.render_mode,
            "restoration_model_id": case.restoration_model_id,
            "upscale_model_id": case.upscale_model_id,
            "max_preview_edge": 1280,
        }
        response = client.post("/api/v1/preview/frame", json=payload, headers=_auth(token))
        peak_vram = _cuda_peak_allocated_mb()
        if response.status_code != 200:
            return _failed(name, started, f"preview/frame HTTP {response.status_code}: {_response_detail(response)}", peak_vram_mb=peak_vram)
        result = response.json()

        original_info = decode_image_data_url(result.get("original_data_url"))
        uses_restoration = case.render_mode in {"demosaic", "demosaic_and_upscale"}
        uses_upscale = case.render_mode in {"upscale", "demosaic_and_upscale"}
        metrics: dict[str, Any] = {
            "render_mode": case.render_mode,
            "restoration_model_id": case.restoration_model_id if uses_restoration else None,
            "upscale_model_id": case.upscale_model_id if uses_upscale else None,
            "model_used": result.get("model_used"),
            "frame_index": result.get("frame_index"),
            "original": original_info,
        }
        if case.render_mode == "original":
            if result.get("rendered_data_url") is not None:
                return _failed(name, started, "original render_mode unexpectedly returned a rendered frame", metrics=metrics, peak_vram_mb=peak_vram)
            return CheckResult(
                name=name,
                status="passed",
                enabled=True,
                elapsed_seconds=round(time.perf_counter() - started, 3),
                peak_vram_mb=peak_vram,
                output_dimensions=f"{original_info['width']}x{original_info['height']}",
                metrics=metrics,
            )

        # The preview route returns HTTP 200 even when rendering fails, so the
        # render outcome must be checked explicitly.
        if result.get("render_available") is not True or result.get("render_error"):
            return _failed(
                name,
                started,
                f"render unavailable: {result.get('render_error') or 'render_available=false'}",
                metrics=metrics,
                peak_vram_mb=peak_vram,
            )
        rendered_info = decode_image_data_url(result.get("rendered_data_url"))
        render_ms = result.get("render_ms")
        if isinstance(render_ms, bool) or not isinstance(render_ms, int) or render_ms <= 0:
            return _failed(name, started, f"render_ms must be a positive int, got {render_ms!r}", metrics=metrics, peak_vram_mb=peak_vram)
        if result.get("rendered_data_url") == result.get("original_data_url"):
            return _failed(name, started, "rendered frame is byte-identical to the original; no processing occurred", metrics=metrics, peak_vram_mb=peak_vram)
        metrics.update({"rendered": rendered_info, "render_ms": render_ms})
        return CheckResult(
            name=name,
            status="passed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            fps=round(1000.0 / render_ms, 2),
            peak_vram_mb=peak_vram,
            output_dimensions=f"{rendered_info['width']}x{rendered_info['height']}",
            metrics=metrics,
        )

    return _guarded(name, body)


def run_check_preview_unload(client: Any, token: str) -> CheckResult:
    name = "preview.unload_releases_vram"

    def body(started: float) -> CheckResult:
        before_alloc, _ = _cuda_release_and_measure_mb()
        response = client.post("/api/v1/preview/unload", headers=_auth(token))
        if response.status_code != 200:
            return _failed(name, started, f"preview/unload HTTP {response.status_code}: {_response_detail(response)}")
        unload = response.json()
        after_alloc, after_reserved = _cuda_release_and_measure_mb()
        metrics = {
            "unload_response": unload,
            "vram_allocated_before_mb": before_alloc,
            "vram_allocated_after_mb": after_alloc,
            "vram_reserved_after_mb": after_reserved,
            "residual_threshold_mb": MAX_RESIDUAL_CUDA_MB,
        }
        if after_alloc is not None and after_alloc > MAX_RESIDUAL_CUDA_MB:
            return _failed(name, started, f"{after_alloc} MB still allocated after unload (> {MAX_RESIDUAL_CUDA_MB} MB)", metrics=metrics)
        return CheckResult(
            name=name,
            status="passed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            metrics=metrics,
        )

    return _guarded(name, body)


# ---------------------------------------------------------------------------
# Check 4: All seven API v2 modes end to end
# ---------------------------------------------------------------------------


def _fetch_upscale_descriptor(client: Any, token: str, model_id: str) -> Mapping[str, Any] | None:
    response = client.get("/api/v2/models", headers=_auth(token))
    if response.status_code != 200:
        return None
    for item in response.json().get("models", []):
        if isinstance(item, Mapping) and item.get("model_id") == model_id:
            return item
    return None


def build_v2_job_body(
    case: V2ModeCase,
    *,
    clip: ClipFixture,
    output_root: Path,
    temp_root: Path,
    upscale_descriptor: Mapping[str, Any] | None,
    restoration_model_id: str = "kiyo-v4",
) -> dict[str, Any]:
    """Build a ``POST /api/v2/jobs`` body for one mode, using settings the model advertises."""
    restoration = {"model_id": restoration_model_id} if case.restores else None
    upscale = None
    if case.upscales:
        if upscale_descriptor is None:
            raise RuntimeError("fast.span is not present in /api/v2/models")
        scales = list(upscale_descriptor.get("supported_scales") or [])
        temporal = list(upscale_descriptor.get("temporal_stability_modes") or [])
        detail = list(upscale_descriptor.get("detail_levels") or [])
        if UPSCALE_FACTOR not in scales:
            raise RuntimeError(f"fast.span does not advertise a {UPSCALE_FACTOR}x scale: {scales}")
        if not temporal or not detail:
            raise RuntimeError("fast.span advertises no temporal_stability or detail_levels")
        upscale = {
            "family": "fast",
            "model_id": "fast.span",
            "quality_preset": "balanced",
            "scale": {"kind": "factor", "value": UPSCALE_FACTOR},
            "target_policy": "preserve_aspect",
            "temporal_stability": temporal[0],
            "detail_synthesis": detail[0],
            "device_policy": "auto",
        }
    subtitle = {"checkpoint": "faster-whisper-small", "device": "auto"} if case.subtitles else None
    return {
        "source": {"kind": "file", "path": str(clip.path)},
        "mode": case.mode,
        "restoration_settings": restoration,
        "upscale": upscale,
        "subtitle": subtitle,
        "segmentation": None,
        "output": {
            "output_root": str(output_root),
            "temp_root": str(temp_root),
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }


def _poll_job_to_terminal(client: Any, token: str, job_id: str, timeout_seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while True:
        response = client.get(f"/api/v2/jobs/{job_id}", headers=_auth(token))
        if response.status_code != 200:
            raise RuntimeError(f"GET job returned HTTP {response.status_code}: {_response_detail(response)}")
        snapshot = response.json()
        if str(snapshot.get("state", "")).casefold() in JOB_TERMINAL_STATES:
            return snapshot
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"job {job_id} did not reach a terminal state within {timeout_seconds:.0f}s "
                f"(last state={snapshot.get('state')!r}, stage={snapshot.get('stage')!r})"
            )
        time.sleep(JOB_POLL_INTERVAL_SECONDS)


def run_check_v2_mode(
    client: Any,
    token: str,
    clip: ClipFixture,
    case: V2ModeCase,
    *,
    run_dir: Path,
    job_timeout_seconds: float,
    ffprobe: str,
    upscale_descriptor: Mapping[str, Any] | None,
    restoration_model_id: str = "kiyo-v4",
    name: str | None = None,
) -> CheckResult:
    check_name = name or f"v2.{case.mode}"

    def body(started: float) -> CheckResult:
        mode_dir = run_dir / "v2" / check_name
        output_root = mode_dir / "outputs"
        temp_root = mode_dir / "tmp"
        output_root.mkdir(parents=True, exist_ok=True)
        temp_root.mkdir(parents=True, exist_ok=True)

        # Free preview-cached models so this job's VRAM use is measured on its own.
        client.post("/api/v1/preview/unload", headers=_auth(token))
        _cuda_release_and_measure_mb()
        children_before = _list_child_processes()
        if children_before is None and os.name == "nt":
            return _failed(check_name, started, "child-process probe is unavailable; leak check cannot run")
        _cuda_reset_peak()

        job_body = build_v2_job_body(
            case,
            clip=clip,
            output_root=output_root,
            temp_root=temp_root,
            upscale_descriptor=upscale_descriptor,
            restoration_model_id=restoration_model_id,
        )
        job_started = time.perf_counter()
        create = client.post("/api/v2/jobs", json=job_body, headers=_auth(token))
        if create.status_code != 202:
            return _failed(
                check_name,
                started,
                f"POST /api/v2/jobs returned HTTP {create.status_code}: {_response_detail(create)}",
                metrics={"request": job_body},
            )
        job_id = create.json()["job_id"]
        snapshot = _poll_job_to_terminal(client, token, job_id, job_timeout_seconds)
        job_elapsed = time.perf_counter() - job_started
        peak_vram = _cuda_peak_allocated_mb()

        raw_state = snapshot.get("state")
        leftovers = _wait_for_no_new_children(children_before or {}, CHILD_EXIT_GRACE_SECONDS) if os.name == "nt" else None
        after_alloc, after_reserved = _cuda_release_and_measure_mb()
        metrics: dict[str, Any] = {
            "job_id": job_id,
            "mode": case.mode,
            "restoration_model_id": restoration_model_id if case.restores else None,
            "upscale_model_id": "fast.span" if case.upscales else None,
            "subtitle_checkpoint": "faster-whisper-small" if case.subtitles else None,
            "job_state_raw": raw_state,
            "job_wall_seconds": round(job_elapsed, 3),
            "stage_trace": [
                {"stage": s.get("stage"), "state": s.get("state"), "reason": s.get("reason")}
                for s in snapshot.get("stages", [])
            ],
            "job_metrics": snapshot.get("metrics"),
            "leaked_child_processes": {str(pid): proc for pid, proc in (leftovers or {}).items()},
            "vram_allocated_after_job_mb": after_alloc,
            "vram_reserved_after_job_mb": after_reserved,
        }

        if str(raw_state).casefold() != JOB_SUCCESS_STATE:
            error = snapshot.get("error") or {}
            detail = error.get("message") or error.get("code") or "no error detail"
            return _failed(
                check_name,
                started,
                f"job ended in state {raw_state!r} at stage {snapshot.get('stage')!r}: {detail}",
                metrics=metrics,
                peak_vram_mb=peak_vram,
            )

        output_path = Path(str(snapshot.get("output_path") or ""))
        if not output_path.is_file():
            return _failed(check_name, started, f"completed job has no output file at {output_path}", metrics=metrics, peak_vram_mb=peak_vram)

        expected_size = (
            (int(TEST_WIDTH * UPSCALE_FACTOR), int(TEST_HEIGHT * UPSCALE_FACTOR))
            if case.upscales
            else (TEST_WIDTH, TEST_HEIGHT)
        )
        media_metrics, problems = verify_output_media(
            ffprobe,
            output_path,
            expected_size=expected_size,
            source_audio_seconds=clip.source_audio_seconds,
            require_subtitles=case.subtitles,
        )
        metrics["output_media"] = media_metrics
        artifacts = {
            "output_path": str(output_path),
            "output_bytes": output_path.stat().st_size,
            "output_sha256": _file_sha256(output_path),
        }
        dims = f"{media_metrics.get('width')}x{media_metrics.get('height')}"
        fps = round(TEST_FRAME_COUNT / job_elapsed, 3) if job_elapsed > 0 else None
        if leftovers:
            problems.append(f"leaked child processes after job: {sorted(leftovers.values())}")
        if after_alloc is not None and after_alloc > MAX_RESIDUAL_CUDA_MB:
            problems.append(f"{after_alloc} MB CUDA memory still allocated after job (> {MAX_RESIDUAL_CUDA_MB} MB)")
        return CheckResult(
            name=check_name,
            status="failed" if problems else "passed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            fps=fps,
            peak_vram_mb=peak_vram,
            output_dimensions=dims,
            metrics=metrics,
            artifacts=artifacts,
            error="; ".join(problems) if problems else None,
        )

    return _guarded(check_name, body)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_app_checks(
    args: argparse.Namespace,
    run_dir: Path,
    clip: ClipFixture,
    ffprobe: str,
) -> list[CheckResult]:
    """Build the real app, run every enabled check through TestClient, and return results."""
    from fastapi.testclient import TestClient

    from nirmal.api.app import create_app
    from nirmal.core.store import JobStore

    token = secrets.token_urlsafe(32)
    port = _free_local_port()
    store = JobStore(run_dir / "store" / "nirmal_e2e.sqlite3")
    app = create_app(
        store=store,
        session_token=token,
        bound_port=port,
        session_id=uuid.uuid4().hex,
        on_shutdown=lambda: None,
    )
    job_timeout = float(args.job_timeout_seconds)
    results: list[CheckResult] = []
    with TestClient(app, base_url=f"http://127.0.0.1:{port}") as client:
        results.append(run_check_capabilities_honesty(client, token))
        upscale_descriptor = _fetch_upscale_descriptor(client, token, "fast.span")

        for case in PREVIEW_CASES:
            results.append(run_check_preview_case(client, token, clip, case))
        results.append(run_check_preview_unload(client, token))

        for case in V2_MODE_CASES:
            results.append(
                run_check_v2_mode(
                    client,
                    token,
                    clip,
                    case,
                    run_dir=run_dir,
                    job_timeout_seconds=job_timeout,
                    ffprobe=ffprobe,
                    upscale_descriptor=upscale_descriptor,
                )
            )

        if args.include_ltx:
            results.append(run_check_preview_case(client, token, clip, LTX_PREVIEW_CASE))
            results.append(
                run_check_v2_mode(
                    client,
                    token,
                    clip,
                    LTX_V2_CASE,
                    run_dir=run_dir,
                    job_timeout_seconds=job_timeout,
                    ffprobe=ffprobe,
                    upscale_descriptor=upscale_descriptor,
                    restoration_model_id=LTX_MODEL_ID,
                    name=LTX_V2_CHECK_NAME,
                )
            )
    return results


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Run every enabled check against the real app and return the report dict."""
    models_root = resolve_models_root(args.models_root)
    forbidden_roots: tuple[Path, ...] = tuple(
        root for root in (DEFAULT_KUKKIRI_ROOT if os.name == "nt" else None, models_root) if root is not None
    )

    # Validate every user-supplied path before any model or media work starts.
    output_json_path: Path | None = None
    if args.output_json is not None:
        output_json_path = validate_output_json_path(args.output_json, forbidden_roots=forbidden_roots)
    work_base: Path | None = None
    if args.work_dir is not None:
        work_base = validate_writable_path(args.work_dir, label="work_dir", forbidden_roots=forbidden_roots)

    suite_started = time.perf_counter()
    run_dir, managed = create_run_work_dir(work_base, keep=bool(args.keep_work_dir))
    try:
        ffmpeg = _require_executable("ffmpeg")
        ffprobe = _require_executable("ffprobe")
        env_settings = configure_offline_model_env(models_root)
        config: dict[str, Any] = {
            "include_ltx": bool(args.include_ltx),
            "models_root": str(models_root),
            "work_dir": str(run_dir),
            "keep_work_dir": bool(args.keep_work_dir),
            "job_timeout_seconds": float(args.job_timeout_seconds),
            "output_json": str(output_json_path) if output_json_path is not None else None,
            "model_env": env_settings,
            "test_clip_spec": {
                "width": TEST_WIDTH,
                "height": TEST_HEIGHT,
                "fps": TEST_FPS,
                "frame_count": TEST_FRAME_COUNT,
            },
        }
        host = _collect_host_info(models_root)

        checks: list[CheckResult] = []
        clip: ClipFixture | None = None
        clip_error: str | None = None
        try:
            clip = generate_test_clip(run_dir / "media", ffmpeg=ffmpeg, ffprobe=ffprobe)
            config["test_clip"] = {
                "path": str(clip.path),
                "audio_source": clip.audio_source,
                "source_audio_seconds": clip.source_audio_seconds,
                "frame_count": clip.frame_count,
                "sha256": _file_sha256(clip.path),
            }
        except Exception as exc:
            clip_error = f"test clip generation failed: {type(exc).__name__}: {exc}"

        if clip is None:
            for check_name in planned_check_names(bool(args.include_ltx)):
                checks.append(failed_dependency(check_name, clip_error or "test clip unavailable"))
        else:
            try:
                checks.extend(_run_app_checks(args, run_dir, clip, ffprobe))
            except Exception as exc:
                reason = f"application failed to start or run: {type(exc).__name__}: {exc}"
                already = {c.name for c in checks}
                for check_name in planned_check_names(bool(args.include_ltx)):
                    if check_name not in already:
                        checks.append(failed_dependency(check_name, reason))

        if not args.include_ltx:
            checks.append(skipped_check(LTX_PREVIEW_CASE.name, SKIP_LTX_REASON))
            checks.append(skipped_check(LTX_V2_CHECK_NAME, SKIP_LTX_REASON))

        report = build_report(
            checks=checks,
            host=host,
            config=config,
            total_elapsed_seconds=time.perf_counter() - suite_started,
        )
        schema_errors = validate_report_schema(report)
        if schema_errors:
            raise RuntimeError(f"Generated report violated schema: {schema_errors}")
        if output_json_path is not None:
            _write_json_atomic(output_json_path, report)
        return report
    finally:
        cleanup_run_work_dir(run_dir, keep=bool(args.keep_work_dir), managed=managed)


def _print_summary(report: Mapping[str, Any]) -> None:
    summary = report["summary"]
    print(
        f"[verify_all_models_e2e] overall={summary['overall_status'].upper()} "
        f"passed={summary['passed_checks']}/{summary['enabled_checks']} "
        f"failed={summary['failed_checks']} skipped={summary['skipped_checks']} "
        f"elapsed={summary['total_elapsed_seconds']}s peak_vram_mb={summary['peak_vram_mb']}"
    )
    for name, check in report["checks"].items():
        parts = [f"{check['elapsed_seconds']}s"]
        if check.get("fps") is not None:
            parts.append(f"fps={check['fps']}")
        if check.get("peak_vram_mb") is not None:
            parts.append(f"peak_vram_mb={check['peak_vram_mb']}")
        if check.get("output_dimensions"):
            parts.append(f"dims={check['output_dimensions']}")
        note = ""
        if check.get("error"):
            note = f" error={check['error']}"
        elif check.get("skip_reason"):
            note = f" reason={check['skip_reason']}"
        print(f"  - {name}: {check['status'].upper()} ({' '.join(parts)}){note}")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        report = run_suite(args)
    except SafePathError as exc:
        print(f"[verify_all_models_e2e] SafePathError: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE
    except Exception as exc:
        print(f"[verify_all_models_e2e] Fatal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAIL
    _print_summary(report)
    return int(report["exit_code"])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
