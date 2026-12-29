"""Real, zero-mock end-to-end GPU & media verification runner for Nirmal v1.

Executes real local media processing and verified CUDA model checkpoints on
Windows (no mocked inference) and emits a structured JSON verification report.

Checks:
  1. ``subtitles_mkv_mux``:
     Real ``faster-whisper-small`` subtitle generation from Windows SAPI spoken
     English audio + lossless MKV mux verified via ffprobe and PyAV
     (``video_reencoded == False``).
  2. ``spandrel_cuda_upscale``:
     Real 4x CUDA video upscaling via Spandrel for ``fast.span``,
     ``fast.realplksr``, and ``fast.realesrgan-x4plus`` on a 12-frame 128x96
     H.264+AAC clip -> 512x384 H.264 + bit-exact copied AAC audio, verified via
     ffprobe with explicit CUDA cache release between models.
  3. ``rfdetr_mpegts_smart_skip``:
     Real ``RF-DETR Seg Medium`` CUDA scan against read-only
     ``F:\\kukkiri\\models``, verifying MPEG-TS ``.ts`` PyAV fallback (0-frame
     safety), continuous span grouping, 70%-clean smart-skip speedup
     (``coarse_stride=6`` vs ``coarse_stride=1``), and clean CUDA release.
  4. ``prior_demosaic_escalation``:
     Prior-Demosaic Rescue ``apply_guided_reanchor_grid`` strict ROI-mask
     isolation + Stage 3 calibrated ``plan_verification_escalation``
     (``direct_diffusion_refine`` -> ``guided_reanchor_ltx``, ``+0.10``
     strength bump up to ``max_retries=2``, then flag for review).
  5. ``ltx_worker_restoration`` (opt-in via ``--include-ltx``):
     Real isolated ``LtxWorkerClient`` GPU restoration of a ``(9, 128, 128, 3)``
     RGB stack via ``F:\\kukkiri\\python.exe`` + read-only ``F:\\kukkiri\\models``,
     verifying non-zero pixel delta, SHA-256 digest, and temp cleanup.

Exit codes:
  0  Every enabled check passed.
  1  One or more enabled checks failed or did not pass.
  2  CLI argument or safe-path validation error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import multiprocessing
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = REPO_ROOT / "nirmal-core"
if CORE_ROOT.is_dir() and str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))

REPORT_SCHEMA = "nirmal.verify_e2e_v1/1"
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

DEFAULT_UPSCALE_MODELS: tuple[str, ...] = (
    "fast.span",
    "fast.realplksr",
    "fast.realesrgan-x4plus",
)
DEFAULT_KUKKIRI_ROOT = Path(r"F:\kukkiri")
DEFAULT_KUKKIRI_MODELS_DIR = DEFAULT_KUKKIRI_ROOT / "models"
DEFAULT_KUKKIRI_PYTHON = DEFAULT_KUKKIRI_ROOT / "python.exe"
FALLBACK_MAIN_MODELS_ROOT = Path(r"F:\Nirmal\nirmal-core\models")

CHECK_NAMES: tuple[str, ...] = (
    "subtitles_mkv_mux",
    "spandrel_cuda_upscale",
    "rfdetr_mpegts_smart_skip",
    "prior_demosaic_escalation",
    "ltx_worker_restoration",
)
VALID_CHECK_STATUSES = frozenset({"passed", "failed", "skipped"})
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]{1,31}://")

TTS_PHRASE = (
    "Hello from Nirmal end to end verification. "
    "Local English subtitles are generated and muxed without re-encoding video."
)


class SafePathError(ValueError):
    """Raised when a CLI or output path violates local safety invariants."""


@dataclass
class CheckResult:
    """Structured outcome for a single end-to-end verification check."""

    name: str
    status: Literal["passed", "failed", "skipped"]
    enabled: bool
    elapsed_seconds: float
    fps: float | None = None
    peak_vram_mb: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Safe path validation & default model root resolution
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
    """Validate and resolve a writable local path outside read-only roots."""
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
    resolved = validate_writable_path(
        raw_path,
        label="output_json",
        forbidden_roots=forbidden_roots,
    )
    if resolved.suffix.casefold() != ".json":
        raise SafePathError(f"output_json must end with '.json'; got {resolved.name!r}")
    if resolved.exists() and resolved.is_dir():
        raise SafePathError(f"output_json points to an existing directory: {resolved}")
    return resolved


def resolve_subtitle_models_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the local faster-whisper subtitle model root (worktree or main repo)."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve(strict=False)
    env_root = os.environ.get("NIRMAL_SUBTITLE_MODEL_ROOT")
    if env_root and env_root.strip():
        return Path(env_root).expanduser().resolve(strict=False)
    repo_candidate = CORE_ROOT / "models" / "subtitles"
    if (repo_candidate / "faster-whisper-small").is_dir():
        return repo_candidate.resolve(strict=False)
    fallback = FALLBACK_MAIN_MODELS_ROOT / "subtitles"
    if (fallback / "faster-whisper-small").is_dir():
        return fallback.resolve(strict=False)
    return repo_candidate.resolve(strict=False)


def resolve_upscale_models_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the local Spandrel upscale weights root (worktree or main repo)."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve(strict=False)
    repo_candidate = CORE_ROOT / "models" / "upscale"
    if repo_candidate.is_dir() and any(repo_candidate.glob("*.safetensors")):
        return repo_candidate.resolve(strict=False)
    fallback = FALLBACK_MAIN_MODELS_ROOT / "upscale"
    if fallback.is_dir() and any(fallback.glob("*.safetensors")):
        return fallback.resolve(strict=False)
    return repo_candidate.resolve(strict=False)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``scripts/verify_e2e_v1.py``."""
    parser = argparse.ArgumentParser(
        prog="verify_e2e_v1.py",
        description="Real, zero-mock end-to-end GPU & media verification runner for Nirmal v1.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Path to write the structured JSON verification report (.json).",
    )
    ltx_group = parser.add_mutually_exclusive_group()
    ltx_group.add_argument(
        "--skip-ltx",
        dest="include_ltx",
        action="store_false",
        help="Skip Check 5 (22B LTX cold load takes ~180s). This is the default.",
    )
    ltx_group.add_argument(
        "--include-ltx",
        dest="include_ltx",
        action="store_true",
        help="Enable Check 5 (real isolated LtxWorkerClient 22B GPU restoration).",
    )
    parser.set_defaults(include_ltx=False)
    parser.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help="Optional working directory for generated media and artifacts.",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        default=False,
        help="Keep auto-created temporary work directory after the run finishes.",
    )
    parser.add_argument(
        "--subtitle-models-dir",
        type=str,
        default=None,
        help="Override path to the local faster-whisper subtitle models root.",
    )
    parser.add_argument(
        "--upscale-models-dir",
        type=str,
        default=None,
        help="Override path to the local Spandrel upscale safetensors directory.",
    )
    parser.add_argument(
        "--kukkiri-models-dir",
        type=str,
        default=str(DEFAULT_KUKKIRI_MODELS_DIR),
        help="Read-only path to Kukkiri models (default: F:\\kukkiri\\models).",
    )
    parser.add_argument(
        "--kukkiri-python",
        type=str,
        default=str(DEFAULT_KUKKIRI_PYTHON),
        help="Isolated Kukkiri Python executable for Check 5 (default: F:\\kukkiri\\python.exe).",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments and expose both ``include_ltx`` and ``skip_ltx``."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    args.skip_ltx = not bool(args.include_ltx)
    return args


# ---------------------------------------------------------------------------
# Report builder & schema validator
# ---------------------------------------------------------------------------


def build_report(
    *,
    checks: Sequence[CheckResult],
    host: Mapping[str, Any],
    config: Mapping[str, Any],
    total_elapsed_seconds: float,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Assemble the canonical structured JSON verification report."""
    timestamp = generated_utc or dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    checks_map: dict[str, dict[str, Any]] = {}
    enabled_checks = 0
    passed_checks = 0
    failed_checks = 0
    skipped_checks = 0
    peak_vrams: list[float] = []

    for check in checks:
        checks_map[check.name] = check.to_dict()
        if check.enabled:
            enabled_checks += 1
        if check.status == "passed":
            passed_checks += 1
        elif check.status == "failed":
            failed_checks += 1
        elif check.status == "skipped":
            skipped_checks += 1
        if check.peak_vram_mb is not None and math.isfinite(check.peak_vram_mb):
            peak_vrams.append(float(check.peak_vram_mb))

    all_enabled_passed = enabled_checks > 0 and all(
        check.status == "passed" for check in checks if check.enabled
    )
    overall_status = "passed" if (all_enabled_passed and failed_checks == 0) else "failed"
    exit_code = EXIT_PASS if overall_status == "passed" else EXIT_FAIL

    return {
        "schema": REPORT_SCHEMA,
        "generated_utc": timestamp,
        "host": dict(host),
        "config": dict(config),
        "checks": checks_map,
        "summary": {
            "total_checks": len(checks),
            "enabled_checks": enabled_checks,
            "passed_checks": passed_checks,
            "failed_checks": failed_checks,
            "skipped_checks": skipped_checks,
            "overall_status": overall_status,
            "total_elapsed_seconds": round(float(total_elapsed_seconds), 3),
            "peak_vram_mb": round(max(peak_vrams), 2) if peak_vrams else None,
        },
        "exit_code": exit_code,
    }


def validate_report_schema(report: Mapping[str, Any]) -> list[str]:
    """Validate a verification report dictionary and return any schema errors."""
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
        for expected_name in CHECK_NAMES:
            if expected_name not in checks:
                errors.append(f"missing check entry: {expected_name}")
        for name, entry in checks.items():
            if not isinstance(entry, Mapping):
                errors.append(f"check {name!r} must be a mapping")
                continue
            for field_name in ("name", "status", "enabled", "elapsed_seconds", "metrics", "artifacts"):
                if field_name not in entry:
                    errors.append(f"check {name!r} missing field {field_name!r}")
            if entry.get("name") != name:
                errors.append(f"check {name!r} has mismatched name {entry.get('name')!r}")
            if entry.get("status") not in VALID_CHECK_STATUSES:
                errors.append(f"check {name!r} has invalid status {entry.get('status')!r}")
            if not isinstance(entry.get("enabled"), bool):
                errors.append(f"check {name!r} enabled must be bool")
            elapsed = entry.get("elapsed_seconds")
            if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or elapsed < 0:
                errors.append(f"check {name!r} elapsed_seconds must be a non-negative number")

    summary = report["summary"]
    if not isinstance(summary, Mapping):
        errors.append("summary must be a mapping")
    else:
        for key in (
            "total_checks",
            "enabled_checks",
            "passed_checks",
            "failed_checks",
            "skipped_checks",
            "overall_status",
            "total_elapsed_seconds",
            "peak_vram_mb",
        ):
            if key not in summary:
                errors.append(f"summary missing field {key!r}")
        if summary.get("overall_status") not in {"passed", "failed"}:
            errors.append(f"summary.overall_status invalid: {summary.get('overall_status')!r}")
        expected_exit = EXIT_PASS if summary.get("overall_status") == "passed" else EXIT_FAIL
        if report.get("exit_code") != expected_exit:
            errors.append(f"exit_code {report.get('exit_code')!r} disagrees with overall_status")

    return errors


# ---------------------------------------------------------------------------
# Subprocess, media, and CUDA utility helpers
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
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        list(command),
        input=input_bytes,
        capture_output=True,
        timeout=timeout,
        env=dict(env) if env is not None else None,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _ffprobe_json(ffprobe: str, path: Path) -> dict[str, Any]:
    completed = _run_subprocess(
        [
            ffprobe,
            "-v", "error",
            "-count_frames",
            "-show_format",
            "-show_streams",
            "-of", "json",
            str(path),
        ],
        timeout=120.0,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()[-600:]
        raise RuntimeError(f"ffprobe failed on {path.name} (exit {completed.returncode}): {detail}")
    return json.loads(completed.stdout.decode("utf-8", errors="replace"))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    """Explicitly release Python/CUDA cache and return (allocated_mb, reserved_mb)."""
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


def _collect_host_info(
    *,
    subtitle_models_dir: Path,
    upscale_models_dir: Path,
    kukkiri_models_dir: Path,
    kukkiri_python: Path,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "repo_root": str(REPO_ROOT),
        "nirmal_core_root": str(CORE_ROOT),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "subtitle_models_dir": str(subtitle_models_dir),
        "upscale_models_dir": str(upscale_models_dir),
        "kukkiri_models_dir": str(kukkiri_models_dir),
        "kukkiri_python": str(kukkiri_python),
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


def _verify_contiguous_spans(spans: Sequence[Any], expected_frame_count: int) -> None:
    if not spans:
        raise RuntimeError("Span grouping produced zero spans.")
    if spans[0].start_frame != 0:
        raise RuntimeError(f"First span starts at {spans[0].start_frame}, expected 0.")
    if spans[-1].end_frame != expected_frame_count - 1:
        raise RuntimeError(
            f"Last span ends at {spans[-1].end_frame}, expected {expected_frame_count - 1}."
        )
    expected_next = 0
    for span in spans:
        if span.start_frame != expected_next:
            raise RuntimeError(
                f"Span gap/overlap: expected start_frame {expected_next}, got {span.start_frame}."
            )
        if span.end_frame < span.start_frame:
            raise RuntimeError(f"Invalid span bounds: {span.start_frame}..{span.end_frame}.")
        expected_next = span.end_frame + 1


# ---------------------------------------------------------------------------
# Check 1: Real faster-whisper-small Subtitles + Lossless MKV Mux
# ---------------------------------------------------------------------------


def _synthesize_english_speech_wav(wav_path: Path, text: str) -> tuple[bool, str]:
    """Synthesize a real spoken English WAV via Windows SAPI System.Speech.Synthesis."""
    if os.name != "nt":
        return False, "Windows SAPI System.Speech.Synthesis is only available on Windows."
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if not powershell:
        return False, "powershell.exe was not found on PATH for Windows SAPI speech synthesis."

    ps_script = (
        "$ErrorActionPreference = 'Stop'; "
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$voices = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled }); "
        "if ($voices.Count -eq 0) { $synth.Dispose(); Write-Error 'No enabled SAPI voices installed'; exit 3 } "
        "$enVoice = $voices | Where-Object { $_.VoiceInfo.Culture.Name -like 'en-*' } | Select-Object -First 1; "
        "if ($null -ne $enVoice) { $synth.SelectVoice($enVoice.VoiceInfo.Name) } "
        "$synth.Rate = -1; "
        "$synth.SetOutputToWaveFile($env:NIRMAL_TTS_WAV_PATH); "
        "$synth.Speak($env:NIRMAL_TTS_TEXT); "
        "$synth.Dispose(); "
        "Write-Output ($enVoice.VoiceInfo.Name)"
    )
    env = dict(os.environ)
    env["NIRMAL_TTS_WAV_PATH"] = str(wav_path.resolve(strict=False))
    env["NIRMAL_TTS_TEXT"] = text
    completed = _run_subprocess(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", ps_script],
        timeout=60.0,
        env=env,
    )
    if completed.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 1024:
        detail = (
            completed.stderr.decode("utf-8", errors="replace").strip()
            or completed.stdout.decode("utf-8", errors="replace").strip()
            or f"exit code {completed.returncode}"
        )
        return False, f"Windows SAPI speech synthesis unavailable: {detail[-400:]}"
    voice_name = completed.stdout.decode("utf-8", errors="replace").strip() or "default"
    return True, voice_name


def run_check_1_subtitles_mkv_mux(
    work_dir: Path,
    *,
    subtitle_models_dir: Path,
    ffmpeg: str,
    ffprobe: str,
) -> CheckResult:
    """Check 1: Real faster-whisper-small subtitles + lossless MKV mux."""
    name = "subtitles_mkv_mux"
    started = time.perf_counter()
    check_dir = work_dir / "check1_subtitles"
    check_dir.mkdir(parents=True, exist_ok=True)
    try:
        import av
        from nirmal.muxer.subtitles import mux_generated_english_subtitles
        from nirmal.subtitles.engine import engine_status, generate_subtitles

        status = engine_status(model_root=subtitle_models_dir, device="auto")
        if not status.available or status.state != "ready":
            return CheckResult(
                name=name,
                status="failed",
                enabled=True,
                elapsed_seconds=round(time.perf_counter() - started, 3),
                metrics={
                    "engine_status": {
                        "available": status.available,
                        "state": status.state,
                        "reason_code": status.reason_code,
                        "reason": status.reason,
                        "model_path": str(status.model_path) if status.model_path else None,
                    }
                },
                error=f"Subtitle engine not ready: {status.reason_code} - {status.reason}",
            )

        wav_path = check_dir / "speech.wav"
        sapi_ok, sapi_info = _synthesize_english_speech_wav(wav_path, TTS_PHRASE)
        if not sapi_ok:
            return CheckResult(
                name=name,
                status="skipped",
                enabled=True,
                elapsed_seconds=round(time.perf_counter() - started, 3),
                metrics={"engine_ready": True, "checkpoint": status.checkpoint},
                skip_reason=sapi_info,
            )

        wav_probe = _ffprobe_json(ffprobe, wav_path)
        wav_duration = float((wav_probe.get("format") or {}).get("duration") or 5.0)
        clip_duration = max(2.0, round(wav_duration + 0.25, 2))

        speech_mp4 = check_dir / "speech_clip.mp4"
        mux_cmd = [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=24:duration={clip_duration:.2f}",
            "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-ar", "48000", "-ac", "1", "-b:a", "128k",
            "-shortest",
            str(speech_mp4),
        ]
        built = _run_subprocess(mux_cmd, timeout=120.0)
        if built.returncode != 0 or not speech_mp4.is_file():
            detail = built.stderr.decode("utf-8", errors="replace").strip()[-600:]
            raise RuntimeError(f"FFmpeg failed to build speech MP4: {detail}")

        _cuda_reset_peak()
        infer_started = time.perf_counter()
        sub_result = generate_subtitles(
            speech_mp4,
            model_root=subtitle_models_dir,
            device="auto",
        )
        infer_elapsed = time.perf_counter() - infer_started
        peak_vram = _cuda_peak_allocated_mb()

        if sub_result.status != "generated":
            raise RuntimeError(f"Expected status == 'generated', got {sub_result.status!r}")
        if not sub_result.srt or not sub_result.srt.strip():
            raise RuntimeError("faster-whisper produced an empty SRT payload.")

        srt_path = check_dir / "speech_clip.srt"
        srt_path.write_text(sub_result.srt, encoding="utf-8")

        subbed_mkv = check_dir / "speech_clip_subbed.mkv"
        mux_result = mux_generated_english_subtitles(
            video_path=speech_mp4,
            subtitle_path=srt_path,
            output_path=subbed_mkv,
            ffmpeg_path=ffmpeg,
            ffprobe_path=ffprobe,
            overwrite=True,
        )
        if mux_result.video_reencoded is not False:
            raise RuntimeError(f"Expected video_reencoded == False, got {mux_result.video_reencoded!r}")

        ff_out = _ffprobe_json(ffprobe, subbed_mkv)
        ff_streams = ff_out.get("streams") or []
        ff_video = [s for s in ff_streams if s.get("codec_type") == "video"]
        ff_audio = [s for s in ff_streams if s.get("codec_type") == "audio"]
        ff_subs = [s for s in ff_streams if s.get("codec_type") == "subtitle"]
        if len(ff_video) != 1 or len(ff_audio) < 1 or len(ff_subs) < 1:
            raise RuntimeError(
                f"ffprobe MKV stream check failed: video={len(ff_video)}, audio={len(ff_audio)}, subs={len(ff_subs)}"
            )

        with av.open(str(subbed_mkv), mode="r") as container:
            pyav_video_count = len(container.streams.video)
            pyav_audio_count = len(container.streams.audio)
            pyav_sub_count = len(container.streams.subtitles)
        if pyav_video_count != 1 or pyav_audio_count < 1 or pyav_sub_count < 1:
            raise RuntimeError(
                f"PyAV MKV stream check failed: video={pyav_video_count}, audio={pyav_audio_count}, subs={pyav_sub_count}"
            )

        cue_count = sum(1 for line in sub_result.srt.splitlines() if " --> " in line)
        vram_after_mb, _ = _cuda_release_and_measure_mb()
        elapsed = time.perf_counter() - started
        return CheckResult(
            name=name,
            status="passed",
            enabled=True,
            elapsed_seconds=round(elapsed, 3),
            fps=None,
            peak_vram_mb=peak_vram,
            metrics={
                "checkpoint": status.checkpoint,
                "faster_whisper_version": status.faster_whisper_version,
                "ctranslate2_version": status.ctranslate2_version,
                "sapi_voice": sapi_info,
                "audio_duration_seconds": round(wav_duration, 3),
                "inference_seconds": round(infer_elapsed, 3),
                "subtitle_status": sub_result.status,
                "source_language": sub_result.source_language,
                "language_probability": (
                    round(float(sub_result.language_probability), 4)
                    if sub_result.language_probability is not None
                    else None
                ),
                "translated_to_english": sub_result.translated_to_english,
                "srt_cue_count": cue_count,
                "srt_bytes": srt_path.stat().st_size,
                "srt_preview": sub_result.srt.strip()[:300],
                "source_video_codec": mux_result.source_video_codec,
                "generated_subtitle_codec": mux_result.generated_subtitle_codec,
                "video_reencoded": mux_result.video_reencoded,
                "ffprobe_subtitle_streams": len(ff_subs),
                "pyav_subtitle_streams": pyav_sub_count,
                "vram_after_release_mb": vram_after_mb,
            },
            artifacts={
                "speech_mp4": str(speech_mp4),
                "srt_path": str(srt_path),
                "output_mkv": str(subbed_mkv),
                "output_mkv_bytes": subbed_mkv.stat().st_size,
                "output_mkv_sha256": _file_sha256(subbed_mkv),
            },
        )
    except Exception as exc:
        _cuda_release_and_measure_mb()
        return CheckResult(
            name=name,
            status="failed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            error=f"{type(exc).__name__}: {exc}",
            metrics={"traceback_tail": traceback.format_exc()[-1000:]},
        )


# ---------------------------------------------------------------------------
# Check 2: Real Spandrel CUDA 4x Video Upscaling
# ---------------------------------------------------------------------------


def _encode_upscaled_frames_with_audio(
    *,
    ffmpeg: str,
    frames_rgb: Sequence[Any],
    width: int,
    height: int,
    fps_num: int,
    fps_den: int,
    audio_source_mp4: Path,
    output_mp4: Path,
) -> None:
    raw_payload = b"".join(frame.tobytes() for frame in frames_rgb)
    fps_expr = f"{fps_num}/{fps_den}"
    cmd = [
        ffmpeg,
        "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", fps_expr,
        "-i", "pipe:0",
        "-i", str(audio_source_mp4),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-bf", "0",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-c:a", "copy",
        str(output_mp4),
    ]
    completed = _run_subprocess(cmd, timeout=180.0, input_bytes=raw_payload)
    if completed.returncode != 0 or not output_mp4.is_file():
        detail = completed.stderr.decode("utf-8", errors="replace").strip()[-600:]
        raise RuntimeError(f"FFmpeg encode+audio-copy failed for {output_mp4.name}: {detail}")


def run_check_2_spandrel_cuda_upscale(
    work_dir: Path,
    *,
    upscale_models_dir: Path,
    ffmpeg: str,
    ffprobe: str,
    model_ids: Sequence[str] = DEFAULT_UPSCALE_MODELS,
) -> CheckResult:
    """Check 2: Real Spandrel CUDA 4x upscaling across all 3 fast models."""
    name = "spandrel_cuda_upscale"
    started = time.perf_counter()
    check_dir = work_dir / "check2_spandrel"
    check_dir.mkdir(parents=True, exist_ok=True)
    try:
        import av
        import torch
        from nirmal.upscale.contract import StreamGeometry, check_window_output
        from nirmal.upscale.decode import iter_windows
        from nirmal.upscale.probe import probe_video
        from nirmal.upscale.spandrel_adapter import create_spandrel_adapter

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Check 2 Spandrel GPU upscaling.")

        src_mp4 = check_dir / "spandrel_input_128x96.mp4"
        expected_frames = 12
        src_w, src_h = 128, 96
        dst_w, dst_h = src_w * 4, src_h * 4
        gen_cmd = [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=size={src_w}x{src_h}:rate=24:duration=0.5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-map", "0:v:0", "-map", "1:a:0",
            "-frames:v", str(expected_frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-bf", "0", "-pix_fmt", "yuv420p",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv",
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "128k",
            str(src_mp4),
        ]
        built = _run_subprocess(gen_cmd, timeout=120.0)
        if built.returncode != 0 or not src_mp4.is_file():
            detail = built.stderr.decode("utf-8", errors="replace").strip()[-600:]
            raise RuntimeError(f"FFmpeg failed to generate 128x96 input MP4: {detail}")

        src_ff = _ffprobe_json(ffprobe, src_mp4)
        src_audio = next((s for s in src_ff.get("streams", []) if s.get("codec_type") == "audio"), None)
        if src_audio is None:
            raise RuntimeError("Generated Spandrel input MP4 has no audio stream.")

        vprobe = probe_video(str(src_mp4))
        with av.open(str(src_mp4), mode="r") as container:
            tb = container.streams.video[0].time_base
        if tb is None:
            raise RuntimeError("Source video stream has no time_base.")

        geom = StreamGeometry(
            width=vprobe.width,
            height=vprobe.height,
            pix_fmt="rgb24",
            color_primaries=vprobe.color_primaries,
            color_transfer=vprobe.color_transfer,
            color_space=vprobe.color_space,
            color_range=vprobe.color_range,
            fps_num=vprobe.fps_num,
            fps_den=vprobe.fps_den,
            frame_count=vprobe.frame_count,
            time_base_num=int(tb.numerator),
            time_base_den=int(tb.denominator),
        )
        windows = list(iter_windows(str(src_mp4), window_size=expected_frames, context=0))
        if len(windows) != 1:
            raise RuntimeError(f"Expected 1 decoded window for 12 frames, got {len(windows)}.")
        window, identities, frames = windows[0]
        if len(frames) != expected_frames:
            raise RuntimeError(f"PyAV decoded {len(frames)} frames; expected {expected_frames}.")

        expected_out_geom = StreamGeometry(
            width=dst_w,
            height=dst_h,
            pix_fmt="rgb24",
            color_primaries=geom.color_primaries,
            color_transfer=geom.color_transfer,
            color_space=geom.color_space,
            color_range="jpeg",
            fps_num=geom.fps_num,
            fps_den=geom.fps_den,
            frame_count=geom.frame_count,
            time_base_num=geom.time_base_num,
            time_base_den=geom.time_base_den,
        )

        model_reports: dict[str, Any] = {}
        artifacts: dict[str, Any] = {"source_mp4": str(src_mp4)}
        overall_peak_vram_mb = 0.0
        total_infer_seconds = 0.0
        total_frames_processed = 0

        for model_id in model_ids:
            _cuda_release_and_measure_mb()
            _cuda_reset_peak()
            load_started = time.perf_counter()
            adapter = create_spandrel_adapter(model_id, upscale_models_dir, geom)
            load_elapsed = time.perf_counter() - load_started
            caps = adapter.capabilities()
            if not str(caps.device).startswith("cuda"):
                raise RuntimeError(f"Expected CUDA device for {model_id}, got {caps.device!r}")

            torch.cuda.synchronize()
            infer_started = time.perf_counter()
            outputs = adapter.process_window(frames, window, identities)
            torch.cuda.synchronize()
            infer_elapsed = time.perf_counter() - infer_started

            check_window_output(window, identities, outputs, expected_out_geom)
            peak_vram = _cuda_peak_allocated_mb() or 0.0
            overall_peak_vram_mb = max(overall_peak_vram_mb, peak_vram)
            total_infer_seconds += infer_elapsed
            total_frames_processed += len(outputs)

            out_pixels = [item.pixels for item in outputs]
            safe_name = model_id.replace(".", "_").replace("-", "_")
            out_mp4 = check_dir / f"{safe_name}_512x384.mp4"
            _encode_upscaled_frames_with_audio(
                ffmpeg=ffmpeg,
                frames_rgb=out_pixels,
                width=dst_w,
                height=dst_h,
                fps_num=geom.fps_num,
                fps_den=geom.fps_den,
                audio_source_mp4=src_mp4,
                output_mp4=out_mp4,
            )

            out_ff = _ffprobe_json(ffprobe, out_mp4)
            out_video = next((s for s in out_ff.get("streams", []) if s.get("codec_type") == "video"), None)
            out_audio = next((s for s in out_ff.get("streams", []) if s.get("codec_type") == "audio"), None)
            if out_video is None or out_audio is None:
                raise RuntimeError(f"{model_id}: ffprobe missing video or audio stream in {out_mp4.name}")

            out_w = int(out_video.get("width") or 0)
            out_h = int(out_video.get("height") or 0)
            out_frame_count = int(out_video.get("nb_read_frames") or 0)
            if (out_w, out_h) != (dst_w, dst_h):
                raise RuntimeError(f"{model_id}: expected {dst_w}x{dst_h}, got {out_w}x{out_h}")
            if out_frame_count != expected_frames:
                raise RuntimeError(f"{model_id}: expected {expected_frames} frames, got {out_frame_count}")
            if out_audio.get("codec_name") != src_audio.get("codec_name"):
                raise RuntimeError(
                    f"{model_id}: audio codec changed {src_audio.get('codec_name')} -> {out_audio.get('codec_name')}"
                )
            if str(out_audio.get("sample_rate")) != str(src_audio.get("sample_rate")) or int(
                out_audio.get("channels") or 0
            ) != int(src_audio.get("channels") or 0):
                raise RuntimeError(f"{model_id}: audio stream properties changed during copy.")

            # Explicit inter-stage CUDA teardown (Windows VRAM invariant).
            del adapter, outputs, out_pixels
            vram_after_alloc, vram_after_reserved = _cuda_release_and_measure_mb()
            if vram_after_alloc is not None and vram_after_alloc > 64.0:
                raise RuntimeError(
                    f"{model_id}: CUDA memory did not release cleanly ({vram_after_alloc} MB still allocated)."
                )

            fps = len(frames) / infer_elapsed if infer_elapsed > 0 else 0.0
            model_reports[model_id] = {
                "device": caps.device,
                "precision": caps.precision,
                "scale": caps.scale_factors[0],
                "load_seconds": round(load_elapsed, 3),
                "inference_seconds": round(infer_elapsed, 3),
                "fps": round(fps, 2),
                "peak_vram_mb": peak_vram,
                "vram_after_release_mb": vram_after_alloc,
                "vram_reserved_after_release_mb": vram_after_reserved,
                "output_resolution": f"{out_w}x{out_h}",
                "output_frame_count": out_frame_count,
                "audio_preserved": True,
                "audio_codec": out_audio.get("codec_name"),
            }
            artifacts[model_id] = {
                "path": str(out_mp4),
                "bytes": out_mp4.stat().st_size,
                "sha256": _file_sha256(out_mp4),
            }

        avg_fps = total_frames_processed / total_infer_seconds if total_infer_seconds > 0 else 0.0
        return CheckResult(
            name=name,
            status="passed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            fps=round(avg_fps, 2),
            peak_vram_mb=round(overall_peak_vram_mb, 2),
            metrics={
                "upscale_models_dir": str(upscale_models_dir),
                "input_resolution": f"{src_w}x{src_h}",
                "output_resolution": f"{dst_w}x{dst_h}",
                "frame_count": expected_frames,
                "models": model_reports,
            },
            artifacts=artifacts,
        )
    except Exception as exc:
        _cuda_release_and_measure_mb()
        return CheckResult(
            name=name,
            status="failed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            error=f"{type(exc).__name__}: {exc}",
            metrics={"traceback_tail": traceback.format_exc()[-1000:]},
        )


# ---------------------------------------------------------------------------
# Check 3: Real RF-DETR Seg Medium CUDA Scan + MPEG-TS + 70%-Clean Smart Skip
# ---------------------------------------------------------------------------


def run_check_3_rfdetr_mpegts_smart_skip(
    work_dir: Path,
    *,
    kukkiri_models_dir: Path,
    ffmpeg: str,
    ffprobe: str,
) -> CheckResult:
    """Check 3: Real RF-DETR CUDA scan, MPEG-TS 0-frame safety, and 70%-clean smart skip."""
    name = "rfdetr_mpegts_smart_skip"
    started = time.perf_counter()
    check_dir = work_dir / "check3_rfdetr"
    check_dir.mkdir(parents=True, exist_ok=True)
    rfdetr_tmp = check_dir / "rfdetr_tmp"
    rfdetr_tmp.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        from nirmal.scanner.detector import RfdetrDetector
        from nirmal.scanner.scan import scan_video
        from nirmal.scanner.types import Box, ManualROI

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Check 3 RF-DETR GPU scan.")

        _cuda_release_and_measure_mb()
        _cuda_reset_peak()
        load_started = time.perf_counter()
        detector = RfdetrDetector.load_verified(
            kukkiri_models_dir,
            device="cuda",
            temp_dir=rfdetr_tmp,
        )
        load_elapsed = time.perf_counter() - load_started

        # Part A: Real FFmpeg MPEG-TS (.ts) clip -> PyAV fallback & 0-frame safety.
        ts_path = check_dir / "mpegts_72f.ts"
        ts_frames_expected = 72
        ts_cmd = [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=3.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3.0",
            "-map", "0:v:0", "-map", "1:a:0",
            "-frames:v", str(ts_frames_expected),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-bf", "0", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-f", "mpegts",
            str(ts_path),
        ]
        built_ts = _run_subprocess(ts_cmd, timeout=120.0)
        if built_ts.returncode != 0 or not ts_path.is_file():
            detail = built_ts.stderr.decode("utf-8", errors="replace").strip()[-600:]
            raise RuntimeError(f"FFmpeg failed to generate MPEG-TS clip: {detail}")

        ts_scan_started = time.perf_counter()
        ts_result = scan_video(
            ts_path,
            job_id=str(uuid.uuid4()),
            detector=detector,
            coarse_stride=6,
        )
        torch.cuda.synchronize()
        ts_scan_elapsed = time.perf_counter() - ts_scan_started

        if ts_result.probe.timeline_source != "pyav":
            raise RuntimeError(
                f"Expected MPEG-TS timeline_source == 'pyav', got {ts_result.probe.timeline_source!r}"
            )
        if "mpegts_container" not in ts_result.probe.fallback_reasons:
            raise RuntimeError(
                f"Expected 'mpegts_container' in fallback_reasons, got {ts_result.probe.fallback_reasons!r}"
            )
        if ts_result.probe.frame_count != ts_frames_expected:
            raise RuntimeError(
                f"Expected {ts_frames_expected} MPEG-TS frames, got {ts_result.probe.frame_count}"
            )
        _verify_contiguous_spans(ts_result.manifest.spans, ts_frames_expected)

        # Part B: 70%-Clean Smart Skip (120-frame clip: coarse_stride=1 vs coarse_stride=6).
        skip_mp4 = check_dir / "smart_skip_120f.mp4"
        skip_frames_expected = 120
        skip_cmd = [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0x2a3444:size=320x180:rate=24:duration=5.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5.0",
            "-map", "0:v:0", "-map", "1:a:0",
            "-frames:v", str(skip_frames_expected),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-bf", "0", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(skip_mp4),
        ]
        built_skip = _run_subprocess(skip_cmd, timeout=120.0)
        if built_skip.returncode != 0 or not skip_mp4.is_file():
            detail = built_skip.stderr.decode("utf-8", errors="replace").strip()[-600:]
            raise RuntimeError(f"FFmpeg failed to generate smart-skip clip: {detail}")

        manual_rois = (
            ManualROI(
                start_frame=0,
                end_frame=20,
                forced_kind="mosaic_ltx",
                box=Box(80.0, 40.0, 200.0, 140.0),
            ),
        )
        full_started = time.perf_counter()
        full_result = scan_video(
            skip_mp4,
            job_id=str(uuid.uuid4()),
            detector=detector,
            coarse_stride=1,
            manual_rois=manual_rois,
        )
        torch.cuda.synchronize()
        full_elapsed = time.perf_counter() - full_started

        scout_started = time.perf_counter()
        scout_result = scan_video(
            skip_mp4,
            job_id=str(uuid.uuid4()),
            detector=detector,
            coarse_stride=6,
            manual_rois=manual_rois,
        )
        torch.cuda.synchronize()
        scout_elapsed = time.perf_counter() - scout_started

        _verify_contiguous_spans(full_result.manifest.spans, skip_frames_expected)
        _verify_contiguous_spans(scout_result.manifest.spans, skip_frames_expected)

        clean_frames = sum(
            span.end_frame - span.start_frame + 1
            for span in scout_result.manifest.spans
            if span.kind == "clean_passthrough"
        )
        active_spans = [span for span in scout_result.manifest.spans if span.kind != "clean_passthrough"]
        clean_ratio = clean_frames / float(skip_frames_expected)
        if clean_ratio < 0.70:
            raise RuntimeError(
                f"Expected >= 70% clean_passthrough frames, got {clean_ratio * 100:.1f}% ({clean_frames}/{skip_frames_expected})."
            )
        if not active_spans:
            raise RuntimeError("Expected at least one active restoration span in smart-skip clip.")
        if scout_elapsed >= full_elapsed:
            raise RuntimeError(
                f"Expected coarse_stride=6 ({scout_elapsed:.3f}s) to be faster than coarse_stride=1 ({full_elapsed:.3f}s)."
            )

        peak_vram = _cuda_peak_allocated_mb()
        artifact_info = {
            "weights_sha256": detector.artifact.weights_sha256,
            "class_names": list(detector.artifact.class_names),
            "resolution": detector.artifact.resolution,
            "license_id": detector.artifact.license_id,
        }

        del detector
        vram_after_alloc, vram_after_reserved = _cuda_release_and_measure_mb()
        if vram_after_alloc is not None and vram_after_alloc > 64.0:
            raise RuntimeError(
                f"RF-DETR CUDA memory did not release cleanly ({vram_after_alloc} MB still allocated)."
            )

        speedup = full_elapsed / scout_elapsed if scout_elapsed > 0 else 0.0
        reduction_pct = (1.0 - (scout_elapsed / full_elapsed)) * 100.0 if full_elapsed > 0 else 0.0
        ts_fps = ts_frames_expected / ts_scan_elapsed if ts_scan_elapsed > 0 else 0.0

        return CheckResult(
            name=name,
            status="passed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            fps=round(ts_fps, 2),
            peak_vram_mb=peak_vram,
            metrics={
                "detector": artifact_info,
                "load_seconds": round(load_elapsed, 3),
                "mpegts": {
                    "timeline_source": ts_result.probe.timeline_source,
                    "fallback_reasons": list(ts_result.probe.fallback_reasons),
                    "frame_count": ts_result.probe.frame_count,
                    "span_count": len(ts_result.manifest.spans),
                    "spans": [
                        {"kind": s.kind, "start_frame": s.start_frame, "end_frame": s.end_frame}
                        for s in ts_result.manifest.spans
                    ],
                    "scan_seconds": round(ts_scan_elapsed, 3),
                    "fps": round(ts_fps, 2),
                },
                "smart_skip": {
                    "frame_count": skip_frames_expected,
                    "full_scan_seconds": round(full_elapsed, 3),
                    "scout_scan_seconds": round(scout_elapsed, 3),
                    "speedup_factor": round(speedup, 2),
                    "time_reduction_percent": round(reduction_pct, 1),
                    "clean_passthrough_frames": clean_frames,
                    "clean_passthrough_percent": round(clean_ratio * 100.0, 2),
                    "spans": [
                        {"kind": s.kind, "start_frame": s.start_frame, "end_frame": s.end_frame}
                        for s in scout_result.manifest.spans
                    ],
                },
                "vram_after_release_mb": vram_after_alloc,
                "vram_reserved_after_release_mb": vram_after_reserved,
            },
            artifacts={
                "mpegts_clip": str(ts_path),
                "mpegts_bytes": ts_path.stat().st_size,
                "smart_skip_mp4": str(skip_mp4),
                "smart_skip_bytes": skip_mp4.stat().st_size,
            },
        )
    except Exception as exc:
        _cuda_release_and_measure_mb()
        return CheckResult(
            name=name,
            status="failed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            error=f"{type(exc).__name__}: {exc}",
            metrics={"traceback_tail": traceback.format_exc()[-1000:]},
        )


# ---------------------------------------------------------------------------
# Check 4: Prior-Demosaic Rescue + Stage 3 Calibrated Auto-Escalation Gate
# ---------------------------------------------------------------------------


def _build_synthetic_blurred_roi_scene(
    *,
    num_frames: int = 4,
    height: int = 96,
    width: int = 96,
) -> tuple[Any, Any, tuple[int, int, int, int]]:
    """Build a deterministic synthetic RGB scene with a smooth blurred ROI box."""
    import numpy as np

    yy, xx = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    crops = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    masks = np.zeros((num_frames, height, width), dtype=np.float32)

    y0, y1, x0, x1 = 24, 72, 24, 72
    for t in range(num_frames):
        # High-frequency textured background.
        r = 120.0 + 60.0 * np.sin((xx + t * 2.0) * 0.45) * np.cos((yy - t) * 0.45)
        g = 110.0 + 50.0 * np.cos((xx - t) * 0.35 + yy * 0.25)
        b = 130.0 + 55.0 * np.sin((yy + t * 3.0) * 0.50)
        frame = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)

        # Smooth blurred gradient inside the ROI so guided re-anchor block grid
        # produces a clear, non-zero quantized delta strictly inside the ROI.
        roi_y = np.linspace(40.0, 210.0, y1 - y0, dtype=np.float32)[:, None]
        roi_x = np.linspace(30.0, 220.0, x1 - x0, dtype=np.float32)[None, :]
        frame[y0:y1, x0:x1, 0] = np.rint(0.6 * roi_y + 0.4 * roi_x).clip(0, 255).astype(np.uint8)
        frame[y0:y1, x0:x1, 1] = np.rint(0.4 * roi_y + 0.6 * roi_x).clip(0, 255).astype(np.uint8)
        frame[y0:y1, x0:x1, 2] = np.rint(255.0 - 0.5 * (roi_y + roi_x) * 0.5).clip(0, 255).astype(np.uint8)

        crops[t] = frame
        masks[t, y0:y1, x0:x1] = 1.0

    return crops, masks, (x0, y0, x1, y1)


def _make_verification_result(
    *,
    status: Any,
    retries_used: int,
    max_retries: int = 2,
) -> Any:
    from nirmal.verifier.stage import (
        CheckStatus,
        MetricCheck,
        RetryRecommendation,
        VerificationResult,
        VerificationStatus,
    )

    is_pass = status is VerificationStatus.PASS
    metric_status = CheckStatus.PASS if is_pass else CheckStatus.FAIL
    metrics = {
        "residual_mosaic_fraction": MetricCheck(metric_status, 0.02 if is_pass else 0.32, 0.15),
        "sharpness_gain": MetricCheck(metric_status, 0.25 if is_pass else 0.01, 0.10),
        "temporal_excess": MetricCheck(CheckStatus.PASS, 0.01, 0.05),
        "seam_edge_excess": MetricCheck(CheckStatus.PASS, 0.01, 0.05),
    }
    recommended = (not is_pass) and (retries_used < max_retries)
    return VerificationResult(
        status=status,
        metrics=metrics,
        frame_count=4,
        retry=RetryRecommendation(
            recommended=recommended,
            retries_used=retries_used,
            max_retries=max_retries,
            reason="synthetic stage-3 gate test",
        ),
        thresholds_calibrated=True,
    )


def run_check_4_prior_demosaic_escalation() -> CheckResult:
    """Check 4: Prior-Demosaic Rescue grid isolation + Stage 3 escalation gate."""
    name = "prior_demosaic_escalation"
    started = time.perf_counter()
    try:
        import numpy as np
        from nirmal.engines.prior_demosaic_rescue import apply_guided_reanchor_grid
        from nirmal.verifier.stage import (
            EscalationAction,
            VerificationStatus,
            compute_sharpness_gain,
            plan_verification_escalation,
        )

        crops, masks, (x0, y0, x1, y1) = _build_synthetic_blurred_roi_scene()
        reanchor = apply_guided_reanchor_grid(
            crops,
            masks,
            block_size=8,
            strength=1.15,
        )
        binary = masks > 0.5
        outside_changed = int(np.count_nonzero(reanchor.anchored_crops[~binary] != crops[~binary]))
        inside_changed = int(np.count_nonzero(reanchor.anchored_crops[binary] != crops[binary]))

        if outside_changed != 0:
            raise RuntimeError(
                f"apply_guided_reanchor_grid modified {outside_changed} pixels outside the ROI mask."
            )
        if inside_changed == 0:
            raise RuntimeError("apply_guided_reanchor_grid did not modify any pixels inside the ROI mask.")
        if abs(reanchor.effective_strength - 1.15) > 1e-6:
            raise RuntimeError(f"Expected effective_strength 1.15, got {reanchor.effective_strength}")

        # Verify anti-repeat sharpness gain on the ROI luma patch.
        src_roi = crops[0, y0:y1, x0:x1].astype(np.float32)
        src_luma = (0.2126 * src_roi[..., 0] + 0.7152 * src_roi[..., 1] + 0.0722 * src_roi[..., 2]) / 255.0
        anch_roi = reanchor.anchored_crops[0, y0:y1, x0:x1].astype(np.float32)
        anch_luma = (0.2126 * anch_roi[..., 0] + 0.7152 * anch_roi[..., 1] + 0.0722 * anch_roi[..., 2]) / 255.0
        repeat_gain, _, _ = compute_sharpness_gain(src_luma, src_luma)
        reanchor_gain, _, _ = compute_sharpness_gain(src_luma, anch_luma)
        if repeat_gain is None or abs(repeat_gain) > 1e-9:
            raise RuntimeError(f"Expected 0.0 sharpness gain on identical blurred ROI, got {repeat_gain}")
        if reanchor_gain is None or reanchor_gain <= 0.10:
            raise RuntimeError(
                f"Expected positive sharpness gain (>0.10) from block re-anchor on smooth ROI, got {reanchor_gain}"
            )

        # Stage 3 calibrated auto-escalation gate:
        # Attempt 0 failed under direct_diffusion_refine -> switch to guided_reanchor_ltx (>= 1.15).
        fail_0 = _make_verification_result(status=VerificationStatus.FAIL, retries_used=0, max_retries=2)
        plan_0 = plan_verification_escalation(
            fail_0,
            current_strength=1.05,
            current_rescue_mode="direct_diffusion_refine",
        )
        if plan_0.action is not EscalationAction.SWITCH_TO_GUIDED_REANCHOR:
            raise RuntimeError(f"Expected SWITCH_TO_GUIDED_REANCHOR, got {plan_0.action}")
        if plan_0.next_rescue_mode != "guided_reanchor_ltx":
            raise RuntimeError(f"Expected guided_reanchor_ltx, got {plan_0.next_rescue_mode!r}")
        if abs(plan_0.next_strength - 1.15) > 1e-6 or plan_0.flagged:
            raise RuntimeError(f"Unexpected retry-0 escalation plan: {plan_0}")

        # Attempt 1 failed under guided_reanchor_ltx -> bump strength +0.10 to 1.25.
        fail_1 = _make_verification_result(status=VerificationStatus.FAIL, retries_used=1, max_retries=2)
        plan_1 = plan_verification_escalation(
            fail_1,
            current_strength=plan_0.next_strength,
            current_rescue_mode=plan_0.next_rescue_mode,
        )
        if plan_1.action is not EscalationAction.INCREASE_STRENGTH:
            raise RuntimeError(f"Expected INCREASE_STRENGTH, got {plan_1.action}")
        if abs(plan_1.next_strength - 1.25) > 1e-6 or plan_1.flagged:
            raise RuntimeError(f"Expected strength 1.25 (+0.10) without flag, got {plan_1}")

        # Attempt 2 failed (max_retries=2 exhausted) -> flag for manual review.
        fail_2 = _make_verification_result(status=VerificationStatus.FAIL, retries_used=2, max_retries=2)
        plan_2 = plan_verification_escalation(
            fail_2,
            current_strength=plan_1.next_strength,
            current_rescue_mode=plan_1.next_rescue_mode,
        )
        if plan_2.action is not EscalationAction.FLAG_FOR_REVIEW or not plan_2.flagged:
            raise RuntimeError(f"Expected FLAG_FOR_REVIEW with flagged=True at retry exhaustion, got {plan_2}")

        # PASS result -> no escalation, not flagged.
        pass_res = _make_verification_result(status=VerificationStatus.PASS, retries_used=1, max_retries=2)
        plan_pass = plan_verification_escalation(
            pass_res,
            current_strength=1.15,
            current_rescue_mode="guided_reanchor_ltx",
        )
        if plan_pass.action is not EscalationAction.NONE or plan_pass.flagged:
            raise RuntimeError(f"Expected EscalationAction.NONE on PASS, got {plan_pass}")

        return CheckResult(
            name=name,
            status="passed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            fps=None,
            peak_vram_mb=None,
            metrics={
                "scene_shape": list(crops.shape),
                "roi_box": [x0, y0, x1, y1],
                "outside_roi_changed_pixels": outside_changed,
                "inside_roi_changed_pixels": inside_changed,
                "masked_pixel_counts": list(reanchor.masked_pixel_counts),
                "repeat_blur_sharpness_gain": round(float(repeat_gain), 6),
                "reanchor_sharpness_gain": round(float(reanchor_gain), 4),
                "escalation_steps": [
                    {
                        "retry": 0,
                        "action": plan_0.action.value,
                        "next_rescue_mode": plan_0.next_rescue_mode,
                        "next_strength": plan_0.next_strength,
                        "flagged": plan_0.flagged,
                    },
                    {
                        "retry": 1,
                        "action": plan_1.action.value,
                        "next_rescue_mode": plan_1.next_rescue_mode,
                        "next_strength": plan_1.next_strength,
                        "flagged": plan_1.flagged,
                    },
                    {
                        "retry": 2,
                        "action": plan_2.action.value,
                        "next_rescue_mode": plan_2.next_rescue_mode,
                        "next_strength": plan_2.next_strength,
                        "flagged": plan_2.flagged,
                    },
                ],
                "pass_action": plan_pass.action.value,
            },
            artifacts={},
        )
    except Exception as exc:
        return CheckResult(
            name=name,
            status="failed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            error=f"{type(exc).__name__}: {exc}",
            metrics={"traceback_tail": traceback.format_exc()[-1000:]},
        )


# ---------------------------------------------------------------------------
# Check 5 (opt-in): Real Isolated LtxWorkerClient GPU Restoration
# ---------------------------------------------------------------------------


def run_check_5_ltx_worker_restoration(
    work_dir: Path,
    *,
    kukkiri_python: Path,
    kukkiri_models_dir: Path,
    include_ltx: bool,
) -> CheckResult:
    """Check 5: Real isolated LtxWorkerClient GPU restoration (opt-in via --include-ltx)."""
    name = "ltx_worker_restoration"
    if not include_ltx:
        return CheckResult(
            name=name,
            status="skipped",
            enabled=False,
            elapsed_seconds=0.0,
            skip_reason="Skipped by default (--include-ltx not passed; 22B LTX cold load takes ~180s).",
        )

    started = time.perf_counter()
    check_dir = work_dir / "check5_ltx"
    cache_root = check_dir / "ltx_cache"
    temp_root = check_dir / "ltx_temp"
    cache_root.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)

    try:
        import numpy as np
        from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig

        config = LtxWorkerConfig(
            enabled=True,
            python_executable=kukkiri_python,
            weights_root=kukkiri_models_dir,
            weights_version="ltx-v1.2",
            cache_root=cache_root,
            temp_root=temp_root,
            device="cuda",
            compile=False,
            timeout_seconds=600.0,
        )
        client = LtxWorkerClient(config)
        availability = client.check_availability(probe_runtime=True)
        if not availability.available:
            raise RuntimeError(
                f"LtxWorkerClient unavailable ({availability.code}): {availability.reason}"
            )

        # Build deterministic (9, 128, 128, 3) uint8 RGB stack with pixelated center patch.
        crops = np.zeros((9, 128, 128, 3), dtype=np.uint8)
        yy, xx = np.meshgrid(np.arange(128, dtype=np.float32), np.arange(128, dtype=np.float32), indexing="ij")
        for t in range(9):
            frame = np.stack(
                [
                    (120 + 40 * np.sin((xx + t * 3) * 0.12)),
                    (110 + 35 * np.cos((yy - t * 2) * 0.12)),
                    (125 + 30 * np.sin((xx + yy) * 0.08)),
                ],
                axis=-1,
            ).clip(0, 255).astype(np.uint8)
            # Pixelate center 64x64 with 8x8 blocks.
            center = frame[32:96, 32:96].reshape(8, 8, 8, 8, 3).mean(axis=(1, 3), keepdims=True)
            frame[32:96, 32:96] = np.broadcast_to(center, (8, 8, 8, 8, 3)).reshape(64, 64, 3).astype(np.uint8)
            crops[t] = frame

        restore_started = time.perf_counter()
        result = client.restore(
            crops,
            strength=1.05,
            input_color_order="RGB",
            output_color_order="RGB",
        )
        restore_elapsed = time.perf_counter() - restore_started

        if result.shape != (9, 128, 128, 3) or result.dtype != "uint8":
            raise RuntimeError(f"Unexpected LTX output shape/dtype: {result.shape} / {result.dtype}")
        actual_sha = hashlib.sha256(result.data).hexdigest()
        if actual_sha != result.sha256:
            raise RuntimeError(f"LTX output SHA-256 mismatch: computed {actual_sha} != {result.sha256}")

        restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
        mean_abs_diff = float(np.mean(np.abs(restored.astype(np.float32) - crops.astype(np.float32))))
        if not math.isfinite(mean_abs_diff) or mean_abs_diff <= 0.0:
            raise RuntimeError(f"LTX restoration produced zero pixel delta (mean_abs_diff={mean_abs_diff}).")

        leftover_dirs = [p.name for p in temp_root.glob("ltx_*")]
        if leftover_dirs:
            raise RuntimeError(f"LTX worker left temporary directories behind: {leftover_dirs}")

        fps = 9.0 / restore_elapsed if restore_elapsed > 0 else 0.0
        return CheckResult(
            name=name,
            status="passed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            fps=round(fps, 4),
            peak_vram_mb=None,
            metrics={
                "request_id": result.request_id,
                "shape": list(result.shape),
                "dtype": result.dtype,
                "color_order": result.color_order,
                "sha256": result.sha256,
                "mean_abs_diff": round(mean_abs_diff, 4),
                "restore_seconds": round(restore_elapsed, 3),
                "temp_cleanup_verified": True,
                "runtime": result.runtime,
            },
            artifacts={},
        )
    except Exception as exc:
        return CheckResult(
            name=name,
            status="failed",
            enabled=True,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            error=f"{type(exc).__name__}: {exc}",
            metrics={"traceback_tail": traceback.format_exc()[-1000:]},
        )


# ---------------------------------------------------------------------------
# Main runner orchestration
# ---------------------------------------------------------------------------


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


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the configured end-to-end verification checks and return the report."""
    # Guarantee strictly offline local execution (no cloud APIs or hub downloads).
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    subtitle_models_dir = resolve_subtitle_models_dir(args.subtitle_models_dir)
    upscale_models_dir = resolve_upscale_models_dir(args.upscale_models_dir)
    kukkiri_models_dir = Path(args.kukkiri_models_dir).expanduser().resolve(strict=False)
    kukkiri_python = Path(args.kukkiri_python).expanduser().resolve(strict=False)

    forbidden_roots: tuple[Path, ...] = tuple(
        root
        for root in (
            DEFAULT_KUKKIRI_ROOT if os.name == "nt" else None,
            kukkiri_models_dir,
            upscale_models_dir,
            subtitle_models_dir,
        )
        if root is not None
    )

    output_json_path: Path | None = None
    if args.output_json is not None:
        output_json_path = validate_output_json_path(
            args.output_json,
            forbidden_roots=forbidden_roots,
        )

    managed_temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if args.work_dir is not None:
        work_dir = validate_writable_path(
            args.work_dir,
            label="work_dir",
            forbidden_roots=forbidden_roots,
        )
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        if args.keep_work_dir:
            work_dir = Path(tempfile.mkdtemp(prefix="nirmal_e2e_v1_")).resolve()
        else:
            managed_temp_dir = tempfile.TemporaryDirectory(prefix="nirmal_e2e_v1_")
            work_dir = Path(managed_temp_dir.name).resolve()

    suite_started = time.perf_counter()
    try:
        ffmpeg = _require_executable("ffmpeg")
        ffprobe = _require_executable("ffprobe")
        host = _collect_host_info(
            subtitle_models_dir=subtitle_models_dir,
            upscale_models_dir=upscale_models_dir,
            kukkiri_models_dir=kukkiri_models_dir,
            kukkiri_python=kukkiri_python,
        )
        config = {
            "include_ltx": bool(args.include_ltx),
            "skip_ltx": bool(args.skip_ltx),
            "work_dir": str(work_dir),
            "output_json": str(output_json_path) if output_json_path is not None else None,
        }

        checks: list[CheckResult] = [
            run_check_1_subtitles_mkv_mux(
                work_dir,
                subtitle_models_dir=subtitle_models_dir,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
            ),
            run_check_2_spandrel_cuda_upscale(
                work_dir,
                upscale_models_dir=upscale_models_dir,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
            ),
            run_check_3_rfdetr_mpegts_smart_skip(
                work_dir,
                kukkiri_models_dir=kukkiri_models_dir,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
            ),
            run_check_4_prior_demosaic_escalation(),
            run_check_5_ltx_worker_restoration(
                work_dir,
                kukkiri_python=kukkiri_python,
                kukkiri_models_dir=kukkiri_models_dir,
                include_ltx=bool(args.include_ltx),
            ),
        ]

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
        if managed_temp_dir is not None:
            managed_temp_dir.cleanup()


def _print_summary(report: Mapping[str, Any]) -> None:
    summary = report["summary"]
    print(
        f"[verify_e2e_v1] overall={summary['overall_status'].upper()} "
        f"passed={summary['passed_checks']}/{summary['enabled_checks']} "
        f"failed={summary['failed_checks']} skipped={summary['skipped_checks']} "
        f"elapsed={summary['total_elapsed_seconds']}s peak_vram_mb={summary['peak_vram_mb']}"
    )
    for name, check in report["checks"].items():
        fps_str = f" fps={check['fps']}" if check.get("fps") is not None else ""
        vram_str = f" peak_vram_mb={check['peak_vram_mb']}" if check.get("peak_vram_mb") is not None else ""
        note = ""
        if check.get("error"):
            note = f" error={check['error']}"
        elif check.get("skip_reason"):
            note = f" reason={check['skip_reason']}"
        print(f"  - {name}: {check['status'].upper()} ({check['elapsed_seconds']}s{fps_str}{vram_str}){note}")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        report = run_suite(args)
    except SafePathError as exc:
        print(f"[verify_e2e_v1] SafePathError: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_USAGE
        return code
    except Exception as exc:
        print(f"[verify_e2e_v1] Fatal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAIL

    _print_summary(report)
    return int(report["exit_code"])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
