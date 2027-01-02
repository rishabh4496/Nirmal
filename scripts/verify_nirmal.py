"""Truthful headless verification runner for the local Nirmal core and FFmpeg media path.

Everything it reports comes from real local processes. Nothing is mocked:

* It starts the real loopback core (``python -m nirmal.api.server``) with a fresh,
  runner-owned data directory and a random session token, then checks the v1/v2
  health contract, authentication, and a clean shutdown with no leftover children.
* It cross-checks readiness. ``processing_workers_ready: true`` is a FAIL unless a
  verified local restoration model artifact exists and a v2 ``restore_only`` submit
  probe is accepted (v2 upscale engine readiness is reported separately from
  ``available_engine_count`` and ``selectable`` models). A ``false`` report is
  BLOCKED only when the submit probe is refused with HTTP 503 ``workers_not_ready``;
  any other refusal or accepted probe is a FAIL.
* It probes media with FFmpeg/ffprobe and with the core's own probes
  (``nirmal.upscale.probe.probe_video`` and ``nirmal.scanner.probe.probe_media``).
  It checks frame counts, A/V durations and start offsets, color tags, and audio
  facts. Every required fact must be present; an omitted fact is a FAIL.
* It remuxes the fixture with FFmpeg and checks the output against its source.
* ``production_e2e`` is always reported as NOT_RUN in this slice. The runner never
  submits a real end-to-end restoration job to completion, so it can never report
  the production pipeline as PASS.

The media fixture is SYNTHETIC and labeled as such. It mirrors the 240-frame, 24 fps,
32x24, BT.709 yuv420p clip written by ``_write_ten_second_clip`` in
``nirmal-core/tests/test_upscale_media_plumbing.py``. It adds a mono audio track so A/V
checks have something to measure, and it is generated with the FFmpeg CLI. It proves
media plumbing only. It is never restoration, quality, or performance evidence.

Exit codes:
  0  PASS: every gate passed, including production processing and end-to-end.
  1  FAIL: a gate failed (false readiness, frame/A-V/color mismatch, omitted fact, backend fault).
  2  USAGE or ENVIRONMENT error: nothing was verified.
  3  BLOCKED: production processing or inference is unavailable or not run. Plumbing may still pass.

Usage (from the repository root, after ``uv sync --project nirmal-core ...``):
  nirmal-core/.venv/Scripts/python.exe scripts/verify_nirmal.py [--output-dir DIR] [--json]
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import math
import multiprocessing
import os
import platform
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = REPO_ROOT / "nirmal-core"
DEFAULT_VENV_PYTHON = CORE_ROOT / ".venv" / "Scripts" / "python.exe"
ROOT_VENV_PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
REPORT_SCHEMA = "nirmal.verify_report/1"
REPORT_NAME = "verify-report.json"
READY_PREFIX = "NIRMAL_READY "
WEIGHT_ENV_NAMES = ("KUKKIRI_WEIGHTS_ROOT", "NIRMAL_WEIGHTS_ROOTS", "NIRMAL_ALLOWED_ORIGIN", "NIRMAL_SUBTITLE_MODEL_ROOT")

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_BLOCKED = 3

PASS = "PASS"
FAIL = "FAIL"
BLOCKED = "BLOCKED"
NOT_RUN = "NOT_RUN"

FIXTURE_LABEL = "synthetic_plumbing_fixture"
FIXTURE_NOTE = (
    "Synthetic FFmpeg-generated clip that mirrors _write_ten_second_clip in "
    "nirmal-core/tests/test_upscale_media_plumbing.py. It exercises media plumbing only. "
    "It is not restoration, quality, or performance evidence."
)
FIXTURE_SPEC: dict[str, Any] = {
    "frames": 240,
    "fps": "24/1",
    "width": 32,
    "height": 24,
    "duration_seconds": 10.0,
    "audio_sample_rate": 48000,
    "audio_channels": 1,
    "color_primaries": "bt709",
    "color_transfer": "bt709",
    "color_space": "bt709",
    "color_range": "limited",
}

DURATION_TOLERANCE_SECONDS = 0.05
AV_TOLERANCE_SECONDS = 0.05
READY_TIMEOUT_SECONDS = 30
HTTP_TIMEOUT_SECONDS = 15
SHUTDOWN_TIMEOUT_SECONDS = 20
TOOL_TIMEOUT_SECONDS = 300

VIDEO_REQUIRED = (
    "codec_name", "width", "height", "pix_fmt", "frame_count", "avg_frame_rate",
    "duration_seconds", "color_primaries", "color_transfer", "color_space", "color_range",
)
AUDIO_REQUIRED = ("codec_name", "sample_rate", "channels", "duration_seconds")
COLOR_TAGS = ("color_primaries", "color_transfer", "color_space")
REPORT_REQUIRED = (
    "schema", "generated_utc", "repository", "tools", "fixture", "gates",
    "claims", "limitations", "overall", "exit_code",
)
RANGE_ALIASES = {"tv": "limited", "mpeg": "limited", "pc": "full", "jpeg": "full"}

# Probe script run by the core interpreter. It reads a path and an ffprobe path from argv
# (stdin is the script) and prints one JSON object with the core's own PyAV and scanner facts.
_NIRMAL_PROBE_SCRIPT = r'''
import json
import sys

from nirmal.scanner.probe import probe_media
from nirmal.upscale.probe import classify_color, probe_video

path, ffprobe = sys.argv[1], sys.argv[2]
video = probe_video(path)
verdict = classify_color(video)
media = probe_media(path, ffprobe_path=ffprobe)


def rational(value):
    return None if value is None else f"{value.numerator}/{value.denominator}"


def scanner_stream(stream):
    if stream is None:
        return None
    return {
        "codec_name": stream.codec_name,
        "width": stream.width,
        "height": stream.height,
        "pixel_format": stream.pixel_format,
        "sample_rate": stream.sample_rate,
        "channels": stream.channels,
        "average_frame_rate": rational(stream.average_frame_rate),
        "frame_count": stream.frame_count,
    }


audio = next((stream for stream in media.streams if stream.codec_type == "audio"), None)
print(json.dumps({
    "pyav": {
        "container": video.container,
        "video_codec": video.video_codec,
        "width": video.width,
        "height": video.height,
        "fps": f"{video.fps_num}/{video.fps_den}",
        "duration_seconds": video.duration_seconds,
        "frame_count": video.frame_count,
        "pix_fmt": video.pix_fmt,
        "bit_depth": video.bit_depth,
        "color_primaries": video.color_primaries,
        "color_transfer": video.color_transfer,
        "color_space": video.color_space,
        "color_range": video.color_range,
        "audio_stream_count": video.audio_stream_count,
        "color_verdict": {"accepted": verdict.accepted, "reason_code": verdict.reason_code},
    },
    "scanner": {
        "frame_count": media.frame_count,
        "duration_seconds": None if media.duration is None else float(media.duration),
        "timeline_source": media.timeline_source,
        "variable_frame_rate": media.variable_frame_rate,
        "timestamp_discontinuity": media.timestamp_discontinuity,
        "fallback_reasons": list(media.fallback_reasons),
        "video": scanner_stream(media.video_stream),
        "audio": scanner_stream(audio),
    },
}, sort_keys=True))
'''

# Environment check for the core interpreter: it must import the real core, not a stub.
_CORE_IMPORT_SCRIPT = (
    "import sys, av, numpy, fastapi, uvicorn, websockets\n"
    "import nirmal.api.server\n"
    "print(sys.version.split()[0]); print(av.__version__); print(numpy.__version__)\n"
)


class UsageError(Exception):
    """Invalid arguments or a missing required tool. Nothing was verified."""


class ToolError(Exception):
    """An external tool or the core failed. The message is safe to show."""


@dataclass
class Gate:
    name: str
    status: str
    detail: str
    facts: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def _gate(name: str, failures: list[str], ok_detail: str, facts: dict[str, Any]) -> Gate:
    if failures:
        shown = "; ".join(failures[:3])
        if len(failures) > 3:
            shown += f" (+{len(failures) - 3} more)"
        return Gate(name, FAIL, shown, facts, failures)
    return Gate(name, PASS, ok_detail, facts, [])


# ---------------------------------------------------------------- small helpers

def _tail(text: str | None, limit: int = 600) -> str:
    text = (text or "").strip()
    return text[-limit:] if len(text) > limit else text


def _run(args: Sequence[str], *, timeout: float, cwd: Path | None = None, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(args), input=input_text, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, cwd=cwd, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"{Path(str(args[0])).name} timed out after {timeout:.0f}s") from exc
    except OSError as exc:
        raise ToolError(f"{Path(str(args[0])).name} could not start ({type(exc).__name__})") from exc


def _valid_port(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535


def _valid_protocol_version(value: Any, expected: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == expected


def _ready_line_failures(value: Any) -> list[str]:
    """Validate the complete v2 startup envelope before using its bearer token."""
    if not isinstance(value, dict):
        return ["ready line is not a JSON object"]
    failures: list[str] = []
    if value.get("type") != "nirmal.server.ready":
        failures.append("ready line type is invalid")
    protocol_version = value.get("protocol_version")
    if not _valid_protocol_version(protocol_version, 2):
        failures.append("ready line protocol_version is not 2")
    protocol_versions = value.get("protocol_versions")
    if (
        not isinstance(protocol_versions, list)
        or len(protocol_versions) != 2
        or any(not isinstance(version, int) or isinstance(version, bool) for version in protocol_versions)
        or protocol_versions != [1, 2]
    ):
        failures.append("ready line protocol_versions is not [1, 2]")
    if not _valid_port(value.get("port")):
        failures.append("ready line port is invalid")
    session_id = value.get("session_id")
    try:
        parsed = uuid.UUID(session_id) if isinstance(session_id, str) else None
    except (ValueError, AttributeError, TypeError):
        parsed = None
    if parsed is None or str(parsed) != session_id:
        failures.append("ready line session_id is not a canonical UUID")
    return failures


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fraction(value: Any) -> Fraction | None:
    if value is None:
        return None
    try:
        parsed = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        return None
    return parsed if parsed > 0 else None


def _range(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).lower()
    return RANGE_ALIASES.get(text, text)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _close(a: float | None, b: float | None, tolerance: float) -> bool | None:
    """True/False when both values exist; None when either is omitted (already reported)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    left = _float(a)
    right = _float(b)
    if left is None or right is None:
        return None
    return abs(left - right) <= tolerance


# ---------------------------------------------------------------- media: fixture and tools

def tool_first_line(executable: str) -> str:
    done = _run([executable, "-version"], timeout=60)
    if done.returncode != 0 or not done.stdout.strip():
        raise ToolError(f"{Path(executable).name} -version failed (exit {done.returncode})")
    return done.stdout.splitlines()[0].strip()


def generate_fixture(ffmpeg: str, destination: Path) -> None:
    """Generate the synthetic plumbing fixture with the FFmpeg CLI (see FIXTURE_SPEC)."""
    spec = FIXTURE_SPEC
    args = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={spec['width']}x{spec['height']}:rate=24:duration={spec['duration_seconds']:g}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={spec['audio_sample_rate']}:duration={spec['duration_seconds']:g}",
        "-map", "0:v:0", "-map", "1:a:0", "-frames:v", str(spec["frames"]),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "0", "-bf", "0", "-pix_fmt", "yuv420p",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", "128k", str(destination),
    ]
    done = _run(args, timeout=TOOL_TIMEOUT_SECONDS)
    if done.returncode != 0 or not destination.is_file():
        raise ToolError(f"ffmpeg fixture generation failed (exit {done.returncode}): {_tail(done.stderr)}")


def remux_passthrough(ffmpeg: str, source: Path, destination: Path) -> None:
    """Stream-copy every stream into MKV. This tests container output, not restoration."""
    src = source.resolve()
    dst = destination.resolve()
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0", "-c", "copy", str(dst)]
    done = _run(args, timeout=TOOL_TIMEOUT_SECONDS)
    if done.returncode != 0 or not dst.is_file():
        raise ToolError(f"ffmpeg passthrough remux failed (exit {done.returncode}): {_tail(done.stderr)}")


def _packet_timeline(ffprobe: str, path: Path, selector: str) -> tuple[float, float] | None:
    """Return (start, duration) from packet timestamps for streams that carry no stream duration."""
    resolved = path.resolve()
    done = _run(
        [ffprobe, "-v", "error", "-select_streams", selector, "-show_entries", "packet=pts_time,duration_time",
         "-of", "csv=p=0", str(resolved)],
        timeout=TOOL_TIMEOUT_SECONDS,
    )
    if done.returncode != 0:
        raise ToolError(f"ffprobe packet scan failed for {selector} (exit {done.returncode})")
    starts: list[float] = []
    ends: list[float] = []
    for line in done.stdout.splitlines():
        parts = line.split(",")
        pts = _float(parts[0]) if parts else None
        if pts is None:
            continue
        duration = (_float(parts[1]) if len(parts) > 1 else None) or 0.0
        starts.append(pts)
        ends.append(pts + duration)
    if not starts:
        return None
    return min(starts), max(ends) - min(starts)


def normalize_ffprobe(raw: Mapping[str, Any], ffprobe: str, path: Path) -> dict[str, Any]:
    streams = raw.get("streams", []) or []
    fmt = raw.get("format", {}) or {}
    video_raw = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_raw = next((s for s in streams if s.get("codec_type") == "audio"), None)
    result: dict[str, Any] = {
        "format_name": fmt.get("format_name"),
        "format_duration_seconds": _float(fmt.get("duration")),
        "audio_stream_count": sum(1 for s in streams if s.get("codec_type") == "audio"),
        "video": None,
        "audio": None,
    }
    if video_raw is not None:
        duration = _float(video_raw.get("duration"))
        start = _float(video_raw.get("start_time"))
        duration_source = "stream"
        if duration is None:
            timeline = _packet_timeline(ffprobe, path, "v:0")
            if timeline is not None:
                duration_source = "packets"
                start = timeline[0] if start is None else start
                duration = timeline[1]
        result["video"] = {
            "codec_name": video_raw.get("codec_name"),
            "width": _int(video_raw.get("width")),
            "height": _int(video_raw.get("height")),
            "pix_fmt": video_raw.get("pix_fmt"),
            "frame_count": _int(video_raw.get("nb_read_frames")),
            "avg_frame_rate": video_raw.get("avg_frame_rate"),
            "duration_seconds": duration,
            "duration_source": duration_source,
            "start_time_seconds": start,
            "color_primaries": video_raw.get("color_primaries"),
            "color_transfer": video_raw.get("color_transfer"),
            "color_space": video_raw.get("color_space"),
            "color_range": video_raw.get("color_range"),
        }
    if audio_raw is not None:
        duration = _float(audio_raw.get("duration"))
        start = _float(audio_raw.get("start_time"))
        duration_source = "stream"
        if duration is None:
            timeline = _packet_timeline(ffprobe, path, "a:0")
            if timeline is not None:
                duration_source = "packets"
                start = timeline[0] if start is None else start
                duration = timeline[1]
        result["audio"] = {
            "codec_name": audio_raw.get("codec_name"),
            "sample_rate": _int(audio_raw.get("sample_rate")),
            "channels": _int(audio_raw.get("channels")),
            "duration_seconds": duration,
            "duration_source": duration_source,
            "start_time_seconds": start,
        }
    return result


def ffprobe_facts(ffprobe: str, path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    done = _run(
        [ffprobe, "-v", "error", "-count_frames", "-show_format", "-show_streams", "-of", "json", str(resolved)],
        timeout=TOOL_TIMEOUT_SECONDS,
    )
    if done.returncode != 0:
        raise ToolError(f"ffprobe failed (exit {done.returncode}): {_tail(done.stderr)}")
    try:
        raw = json.loads(done.stdout)
    except json.JSONDecodeError as exc:
        raise ToolError("ffprobe produced invalid JSON") from exc
    return normalize_ffprobe(raw, ffprobe, resolved)


def nirmal_facts(core_python: Path, ffprobe: str, path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    done = _run(
        [str(core_python), "-", str(resolved), ffprobe],
        timeout=TOOL_TIMEOUT_SECONDS, cwd=CORE_ROOT, input_text=_NIRMAL_PROBE_SCRIPT,
    )
    if done.returncode != 0:
        raise ToolError(f"core media probe failed (exit {done.returncode}): {_tail(done.stderr)}")
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError as exc:
        raise ToolError("core media probe produced invalid JSON") from exc


def probe_media_facts(core_python: Path, ffprobe: str, path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _file_sha256(resolved),
        "ffprobe": ffprobe_facts(ffprobe, resolved),
        "nirmal": nirmal_facts(core_python, ffprobe, resolved),
    }


# ---------------------------------------------------------------- media: pure checks

def check_media_facts(
    facts: Mapping[str, Any],
    *,
    require_audio: bool,
    expected: Mapping[str, Any] | None = None,
    expect_cfr: bool = True,
) -> list[str]:
    """Intrinsic consistency of one media file across ffprobe and the core's probes.

    Every required fact must be present. Frame counts, durations, color tags, and audio
    facts must agree across independent probes. When ``expected`` is given, the file must
    also match the fixture spec.
    """
    failures: list[str] = []
    ff = facts["ffprobe"]
    fv = ff.get("video")
    fa = ff.get("audio")
    pyav = facts["nirmal"]["pyav"]
    scan = facts["nirmal"]["scanner"]
    sv = scan.get("video")
    sa = scan.get("audio")

    if fv is None:
        return ["ffprobe reports no video stream"]
    for key in VIDEO_REQUIRED:
        if fv.get(key) is None:
            failures.append(f"omitted fact: ffprobe video.{key}")
    video_start = fv.get("start_time_seconds")
    if isinstance(video_start, bool) or _float(video_start) is None:
        failures.append("omitted or invalid fact: ffprobe video.start_time_seconds")
    # PyAV stream.frames is container metadata and is legitimately absent for
    # Matroska even when ffprobe's decoded count and the scanner's count exist.
    # Those two required counts remain cross-checked below; a third metadata-only
    # count must not make an otherwise verified MKV fail.
    for key, value in (("pyav.duration_seconds", pyav.get("duration_seconds")),
                       ("scanner.frame_count", scan.get("frame_count")),
                       ("scanner.duration_seconds", scan.get("duration_seconds"))):
        if value is None:
            failures.append(f"omitted fact: core {key}")

    counts = {"ffprobe": fv.get("frame_count"), "core_scanner": scan.get("frame_count"), "core_pyav": pyav.get("frame_count")}
    known_counts = {k: v for k, v in counts.items() if v is not None}
    if len(set(known_counts.values())) > 1:
        failures.append(f"frame-count mismatch across probes: {counts}")
    if expected is not None and known_counts and any(v != expected["frames"] for v in known_counts.values()):
        failures.append(f"frame count {counts} differs from expected {expected['frames']}")

    durations = {"ffprobe_video": fv.get("duration_seconds"), "core_scanner": scan.get("duration_seconds"), "core_pyav": pyav.get("duration_seconds")}
    known_durations = {k: v for k, v in durations.items() if v is not None}
    if known_durations and max(known_durations.values()) - min(known_durations.values()) > DURATION_TOLERANCE_SECONDS:
        failures.append(f"video duration mismatch across probes: {durations}")
    if expected is not None and known_durations:
        off = [k for k, v in known_durations.items() if abs(v - expected["duration_seconds"]) > DURATION_TOLERANCE_SECONDS]
        if off:
            failures.append(f"video duration {durations} differs from expected {expected['duration_seconds']}s")

    fps_ff = _fraction(fv.get("avg_frame_rate"))
    fps_pyav = _fraction(pyav.get("fps"))
    fps_scan = _fraction(sv.get("average_frame_rate")) if sv is not None else None
    if fps_ff is None:
        failures.append("omitted fact: ffprobe video.avg_frame_rate is not a valid rate")
    if fps_pyav is None:
        failures.append("omitted fact: core pyav.fps")
    if sv is None:
        failures.append("omitted fact: core scanner.video")
    elif fps_scan is None:
        failures.append("omitted fact: core scanner.video.average_frame_rate")
    if fps_ff is not None:
        if fps_pyav is not None and fps_ff != fps_pyav:
            failures.append(f"frame-rate mismatch: ffprobe {fps_ff} vs core {fps_pyav}")
        if fps_scan is not None and fps_ff != fps_scan:
            failures.append(f"frame-rate mismatch: ffprobe {fps_ff} vs scanner {fps_scan}")
    if expected is not None and fps_ff is not None and fps_ff != Fraction(expected["fps"]):
        failures.append(f"frame rate {fps_ff} differs from expected {expected['fps']}")

    if expected is not None and (fv.get("width") != expected["width"] or fv.get("height") != expected["height"]):
        failures.append(f"frame size {fv.get('width')}x{fv.get('height')} differs from expected {expected['width']}x{expected['height']}")

    if fa is None:
        if require_audio:
            failures.append("ffprobe reports no audio stream")
    else:
        for key in AUDIO_REQUIRED:
            if fa.get(key) is None:
                failures.append(f"omitted fact: ffprobe audio.{key}")
        audio_start = fa.get("start_time_seconds")
        if require_audio and (isinstance(audio_start, bool) or _float(audio_start) is None):
            failures.append("omitted or invalid fact: ffprobe audio.start_time_seconds")
        if sa is None:
            failures.append("omitted fact: core scanner audio stream")
        else:
            if sa.get("sample_rate") != fa.get("sample_rate"):
                failures.append(f"audio sample-rate mismatch: ffprobe {fa.get('sample_rate')} vs core {sa.get('sample_rate')}")
            if sa.get("channels") != fa.get("channels"):
                failures.append(f"audio channel-count mismatch: ffprobe {fa.get('channels')} vs core {sa.get('channels')}")
        if "audio_stream_count" in ff:
            ff_audio_count = ff.get("audio_stream_count")
            if ff_audio_count is None:
                failures.append("omitted fact: ffprobe audio_stream_count")
            elif pyav.get("audio_stream_count") != ff_audio_count:
                failures.append(
                    f"core reports {pyav.get('audio_stream_count')} audio streams; ffprobe reports {ff_audio_count}"
                )
        elif pyav.get("audio_stream_count") != 1:
            failures.append(f"core reports {pyav.get('audio_stream_count')} audio streams; ffprobe reports 1")
        av = _close(fv.get("duration_seconds"), fa.get("duration_seconds"), AV_TOLERANCE_SECONDS)
        if av is False:
            failures.append(
                f"A/V duration mismatch: video {fv.get('duration_seconds'):.3f}s vs audio {fa.get('duration_seconds'):.3f}s"
            )
        start_gap = _close(fv.get("start_time_seconds"), fa.get("start_time_seconds"), AV_TOLERANCE_SECONDS)
        if start_gap is False:
            failures.append(
                f"A/V start offset {abs(fv['start_time_seconds'] - fa['start_time_seconds']):.3f}s exceeds {AV_TOLERANCE_SECONDS}s"
            )
        if expected is not None and (
            fa.get("sample_rate") != expected["audio_sample_rate"] or fa.get("channels") != expected["audio_channels"]
        ):
            failures.append("audio sample rate or channel count differs from expected fixture spec")

    for key in COLOR_TAGS:
        ff_value = fv.get(key)
        pyav_value = pyav.get(key)
        if ff_value is None:
            failures.append(f"omitted fact: ffprobe video.{key}")
        if pyav_value is None:
            failures.append(f"omitted fact: core pyav {key}")
        if ff_value is not None and pyav_value is not None and ff_value != pyav_value:
            failures.append(f"color {key} mismatch: ffprobe {ff_value} vs core {pyav_value}")
    if fv.get("color_range") is None:
        failures.append("omitted fact: ffprobe video.color_range")
    elif pyav.get("color_range") is None:
        failures.append("omitted fact: core pyav color_range")
    elif _range(fv.get("color_range")) != _range(pyav.get("color_range")):
        failures.append(f"color range mismatch: ffprobe {fv.get('color_range')} vs core {pyav.get('color_range')}")

    if expected is not None:
        for key in COLOR_TAGS:
            if fv.get(key) != expected[key]:
                failures.append(f"color {key} {fv.get(key)} differs from expected {expected[key]}")
        if _range(fv.get("color_range")) != expected["color_range"]:
            failures.append(f"color range {fv.get('color_range')} differs from expected {expected['color_range']}")
        verdict = pyav.get("color_verdict") or {}
        if verdict.get("accepted") is not True:
            failures.append(f"core color policy rejects the fixture: {verdict.get('reason_code')}")

    if expect_cfr:
        if scan.get("variable_frame_rate") is not False:
            failures.append("core reports variable frame rate or a frame-rate field disagreement for a CFR fixture")
        if scan.get("timestamp_discontinuity") is not False:
            failures.append("core reports a timestamp discontinuity for a CFR fixture")
    return failures


def check_passthrough(reference: Mapping[str, Any], output: Mapping[str, Any]) -> list[str]:
    """The FFmpeg stream-copy output must match its source on every measured fact."""
    failures = check_media_facts(output, require_audio=True, expect_cfr=True)
    rv = reference["ffprobe"].get("video")
    ra = reference["ffprobe"].get("audio")
    ov = output["ffprobe"].get("video")
    oa = output["ffprobe"].get("audio")
    if rv is None or ra is None or ov is None or oa is None:
        failures.append("passthrough output or source is missing a video or audio stream")
        return failures
    start_times: dict[str, float | None] = {}
    for label, stream in (
        ("source video", rv), ("source audio", ra),
        ("output video", ov), ("output audio", oa),
    ):
        value = stream.get("start_time_seconds")
        measured = None if isinstance(value, bool) else _float(value)
        start_times[label] = measured
        if measured is None:
            failures.append(f"missing or invalid passthrough {label} start_time_seconds")
    if ov.get("frame_count") != rv.get("frame_count"):
        failures.append(f"passthrough frame count {ov.get('frame_count')} != source {rv.get('frame_count')}")
    if _close(ov.get("duration_seconds"), rv.get("duration_seconds"), DURATION_TOLERANCE_SECONDS) is False:
        failures.append(f"passthrough video duration {ov.get('duration_seconds')} != source {rv.get('duration_seconds')}")
    if _close(oa.get("duration_seconds"), ra.get("duration_seconds"), DURATION_TOLERANCE_SECONDS) is False:
        failures.append(f"passthrough audio duration {oa.get('duration_seconds')} != source {ra.get('duration_seconds')}")
    for key in ("codec_name", "width", "height", "pix_fmt", "avg_frame_rate") + COLOR_TAGS:
        if ov.get(key) != rv.get(key):
            failures.append(f"passthrough {key} {ov.get(key)} != source {rv.get(key)}")
    output_video_start = start_times["output video"]
    source_video_start = start_times["source video"]
    if output_video_start is not None and source_video_start is not None and _close(
        output_video_start, source_video_start, DURATION_TOLERANCE_SECONDS,
    ) is False:
        failures.append(
            f"passthrough video start_time_seconds {ov.get('start_time_seconds')} != source {rv.get('start_time_seconds')}"
        )
    if _range(ov.get("color_range")) != _range(rv.get("color_range")):
        failures.append(f"passthrough color range {ov.get('color_range')} != source {rv.get('color_range')}")
    for key in ("codec_name", "sample_rate", "channels"):
        if oa.get(key) != ra.get(key):
            failures.append(f"passthrough audio {key} {oa.get(key)} != source {ra.get(key)}")
    output_audio_start = start_times["output audio"]
    source_audio_start = start_times["source audio"]
    if output_audio_start is not None and source_audio_start is not None and _close(
        output_audio_start, source_audio_start, DURATION_TOLERANCE_SECONDS,
    ) is False:
        failures.append(
            f"passthrough audio start_time_seconds {oa.get('start_time_seconds')} != source {ra.get('start_time_seconds')}"
        )
    return failures


def media_gate(name: str, facts: Mapping[str, Any], failures: list[str], ok_detail: str) -> Gate:
    ff = facts["ffprobe"]
    summary = {
        "frame_count": (ff.get("video") or {}).get("frame_count"),
        "video_duration_seconds": (ff.get("video") or {}).get("duration_seconds"),
        "audio_duration_seconds": (ff.get("audio") or {}).get("duration_seconds"),
        "audio_sample_rate": (ff.get("audio") or {}).get("sample_rate"),
        "audio_channels": (ff.get("audio") or {}).get("channels"),
        "color": {k: (ff.get("video") or {}).get(k) for k in COLOR_TAGS + ("color_range",)},
        "core_accepted_sdr_bt709": (facts["nirmal"]["pyav"].get("color_verdict") or {}).get("accepted"),
        "core_timeline_source": facts["nirmal"]["scanner"].get("timeline_source"),
    }
    return _gate(name, failures, ok_detail, {"path": facts["path"], "sha256": facts["sha256"], "bytes": facts["bytes"], "summary": summary, "ffprobe": ff, "core": facts["nirmal"]})


# ---------------------------------------------------------------- backend: process and HTTP

def _linux_process_starttime(pid: int) -> int | None:
    """Linux process-generation identifier (start ticks), or None if it exited."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        fields = stat[stat.rfind(")") + 2 :].split()
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _windows_process_info(pid: int) -> tuple[int, int] | None:
    """Read exact creation identity and parent PID from the same process handle."""
    import ctypes
    from ctypes import wintypes

    class FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class ProcessBasicInformation(ctypes.Structure):
        _fields_ = [
            ("exit_status", wintypes.LONG),
            ("peb_base_address", wintypes.LPVOID),
            ("affinity_mask", ctypes.c_size_t),
            ("base_priority", wintypes.LONG),
            ("unique_process_id", wintypes.HANDLE),
            ("inherited_from_unique_process_id", wintypes.HANDLE),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(FileTime), ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime), ctypes.POINTER(FileTime),
    ]
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtQueryInformationProcess.argtypes = [
        wintypes.HANDLE, wintypes.ULONG, ctypes.POINTER(ProcessBasicInformation),
        wintypes.ULONG, ctypes.POINTER(wintypes.ULONG),
    ]
    ntdll.NtQueryInformationProcess.restype = wintypes.LONG
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        created = FileTime()
        exited = FileTime()
        kernel = FileTime()
        user = FileTime()
        if not kernel32.GetProcessTimes(
            handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user),
        ):
            return None
        basic = ProcessBasicInformation()
        returned_length = wintypes.ULONG()
        status = ntdll.NtQueryInformationProcess(
            handle, 0, ctypes.byref(basic), ctypes.sizeof(basic), ctypes.byref(returned_length),
        )
        if status != 0:
            return None
        identity = (created.dwHighDateTime << 32) | created.dwLowDateTime
        return identity, int(basic.inherited_from_unique_process_id or 0)
    finally:
        kernel32.CloseHandle(handle)


def process_table() -> list[tuple[int, int, int | None]] | None:
    """(pid, parent pid, process creation identity) records, or None if unavailable."""
    try:
        if os.name == "nt":
            done = _run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                 "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId | ConvertTo-Json -Compress"],
                timeout=120,
            )
            if done.returncode != 0:
                return None
            data = json.loads(done.stdout) if done.stdout.strip() else []
            if isinstance(data, dict):
                data = [data]
            records = []
            for row in data:
                pid = int(row["ProcessId"])
                snapshot_parent = int(row["ParentProcessId"])
                process_info = _windows_process_info(pid)
                if process_info is None:
                    # Keep the snapshot relationship for leak detection, but without
                    # an identity it will never be used to terminate this PID.
                    records.append((pid, snapshot_parent, None))
                    continue
                identity, process_parent = process_info
                records.append((pid, process_parent, identity))
            return records
        done = _run(["ps", "-A", "-o", "pid=,ppid="], timeout=60)
        if done.returncode != 0:
            return None
        records = []
        for line in done.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                pid = int(parts[0])
                records.append((pid, int(parts[1]), _linux_process_starttime(pid)))
        return records
    except (ToolError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def descendants_of(pid: int, table: Sequence[tuple[int, int, int | None]]) -> set[int]:
    children: dict[int, list[int]] = defaultdict(list)
    for child, parent, _identity in table:
        children[parent].append(child)
    found: set[int] = set()
    stack = [pid]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def _terminate_process_if_identity_matches(pid: int, expected_identity: int | None) -> bool:
    """Terminate one descendant through an identity-checked OS process handle.

    PID-only taskkill is unsafe because a child can exit and its PID can be reused
    before cleanup. Windows compares the creation FILETIME on the same handle used
    for TerminateProcess; Linux uses a pidfd after checking /proc start ticks.
    """
    if expected_identity is None:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class FileTime(ctypes.Structure):
            _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetProcessTimes.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(FileTime), ctypes.POINTER(FileTime),
            ctypes.POINTER(FileTime), ctypes.POINTER(FileTime),
        ]
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x0001 | 0x1000, False, pid)
        if not handle:
            return False
        try:
            created = FileTime()
            exited = FileTime()
            kernel = FileTime()
            user = FileTime()
            if not kernel32.GetProcessTimes(
                handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user),
            ):
                return False
            actual_identity = (created.dwHighDateTime << 32) | created.dwLowDateTime
            if actual_identity != expected_identity:
                return False
            return bool(kernel32.TerminateProcess(handle, 1))
        finally:
            kernel32.CloseHandle(handle)

    if sys.platform.startswith("linux") and hasattr(os, "pidfd_open"):
        try:
            pidfd = os.pidfd_open(pid)
        except OSError:
            return False
        try:
            if _linux_process_starttime(pid) != expected_identity:
                return False
            import signal

            if not hasattr(signal, "pidfd_send_signal"):
                return False
            signal.pidfd_send_signal(pidfd, signal.SIGKILL)
            return True
        except OSError:
            return False
        finally:
            os.close(pidfd)
    return False


class BackendClient:
    """Loopback-only HTTP client for the core. It sends the session token only to 127.0.0.1."""

    def __init__(self, port: int, token: str) -> None:
        if not _valid_port(port):
            raise ValueError(f"core port must be an integer between 1 and 65535, got {port!r}")
        self._port = port
        self._token = token

    def request(self, method: str, path: str, body: Any = None, *, auth: bool = True) -> tuple[int | None, Any]:
        headers = {"Accept": "application/json"}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if auth:
            headers["Authorization"] = f"Bearer {self._token}"
        conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=HTTP_TIMEOUT_SECONDS)
        try:
            conn.request(method, path, body=payload, headers=headers)
            response = conn.getresponse()
            status = response.status
            raw = response.read()
        except (OSError, http.client.HTTPException) as exc:
            return None, {"transport_error": type(exc).__name__}
        finally:
            conn.close()
        if not raw:
            return status, None
        try:
            return status, json.loads(raw)
        except json.JSONDecodeError:
            return status, {"non_json_body_bytes": len(raw)}


class CoreProcess:
    """One real ``python -m nirmal.api.server`` process with both output streams drained."""

    def __init__(self, core_python: Path, data_dir: Path, token: str, stderr_log: Path) -> None:
        env = dict(os.environ)
        env["NIRMAL_SESSION_TOKEN"] = token
        self.weights_env_present = sorted(name for name in WEIGHT_ENV_NAMES if name in os.environ)
        self._token = token
        self._stderr_log = stderr_log
        self._stdout: list[str] = []
        self._stderr: list[str] = []
        self._ready = threading.Event()
        try:
            self.proc = subprocess.Popen(
                [str(core_python), "-m", "nirmal.api.server", "--host", "127.0.0.1", "--port", "0",
                 "--protocol-version", "2", "--data-dir", str(data_dir)],
                cwd=CORE_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
            )
        except OSError as exc:
            raise ToolError(f"core interpreter could not start ({type(exc).__name__})") from exc
        self._threads = [
            threading.Thread(target=self._drain, args=(self.proc.stdout, self._stdout, True), daemon=True),
            threading.Thread(target=self._drain, args=(self.proc.stderr, self._stderr, False), daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        if not self._ready.wait(READY_TIMEOUT_SECONDS) or not self._stdout:
            raise self._startup_error("core server emitted no ready line")
        first = self._stdout[0].rstrip("\r\n")
        if not first.startswith(READY_PREFIX):
            raise self._startup_error("core server ready line is malformed")
        try:
            ready = json.loads(first[len(READY_PREFIX):])
        except json.JSONDecodeError as exc:
            raise self._startup_error("core server ready line is not JSON") from exc
        if not isinstance(ready, dict):
            raise self._startup_error("core server ready line is not a JSON object")
        ready_failures = _ready_line_failures(ready)
        if ready_failures:
            raise self._startup_error("; ".join(ready_failures))
        raw_port = ready["port"]
        self.ready: dict[str, Any] = ready
        self.port: int = raw_port

    def _persist_stderr(self) -> None:
        self._stderr_log.parent.mkdir(parents=True, exist_ok=True)
        captured = "".join(self._stderr)
        if self._token:
            captured = captured.replace(self._token, "[REDACTED]")
        self._stderr_log.write_text(captured, encoding="utf-8", errors="replace")

    def _startup_error(self, message: str) -> ToolError:
        self.kill_tree()
        for thread in self._threads:
            thread.join(5)
        try:
            self._persist_stderr()
        except OSError:
            pass
        tail = self.stderr_tail()
        return ToolError(f"{message}: {tail}" if tail else message)

    def _drain(self, stream: Any, sink: list[str], is_stdout: bool) -> None:
        try:
            for line in stream:
                sink.append(line)
                if is_stdout:
                    self._ready.set()
        finally:
            if is_stdout:
                self._ready.set()

    def kill_tree(self) -> None:
        known_descendants = dict(getattr(self, "_known_children", {}))
        if self.proc.poll() is None:
            # Only infer descendants while the exact Popen root handle is still
            # alive. After it exits, its PID can be reused and parent-PID matches
            # cannot prove that a newly observed process belonged to this core.
            table = process_table()
            if table is not None:
                identities = {pid: identity for pid, _parent, identity in table}
                known_descendants.update({
                    child_pid: identities.get(child_pid)
                    for child_pid in descendants_of(self.proc.pid, table)
                })
            try:
                self.proc.kill()
            except OSError:
                pass
        # A graceful core exit can orphan a descendant before the later cleanup
        # call. Kill only process generations captured before shutdown and still
        # identified on the process handle used for termination.
        for child_pid, identity in sorted(known_descendants.items(), reverse=True):
            _terminate_process_if_identity_matches(child_pid, identity)
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass

    def shutdown(self, client: BackendClient) -> dict[str, Any]:
        table_before = process_table()
        children_before = sorted(descendants_of(self.proc.pid, table_before)) if table_before is not None else None
        identities_before = {pid: identity for pid, _parent, identity in table_before or ()}
        self._known_children = {pid: identities_before.get(pid) for pid in children_before or ()}
        status, body = client.request("POST", "/api/v1/shutdown")
        forced = False
        try:
            code = self.proc.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            forced = True
            self.kill_tree()
            code = self.proc.returncode
        for thread in self._threads:
            thread.join(5)
        self._persist_stderr()
        table_after = process_table()
        alive_after = set()
        if table_after is not None and children_before:
            identities_after = {pid: identity for pid, _parent, identity in table_after}
            alive_after = {
                pid for pid in children_before
                if pid in identities_after
                and (
                    identities_before.get(pid) is None
                    or identities_after[pid] is None
                    or identities_before[pid] == identities_after[pid]
                )
            }
        return {
            "shutdown_http_status": status,
            "shutdown_response": body,
            "exit_code": code,
            "forced_kill": forced,
            "children_before_shutdown": children_before,
            "children_alive_after_shutdown": sorted(alive_after),
            "process_table_observable": table_before is not None and table_after is not None,
        }

    def stderr_tail(self) -> str:
        captured = "".join(self._stderr)
        token = getattr(self, "_token", None)
        if token:
            captured = captured.replace(token, "[REDACTED]")
        return _tail(captured)


def submit_probe_payload(fixture: Path, output_root: Path) -> dict[str, Any]:
    """A restore_only job. It must be refused at the worker gate and never create a job."""
    return {
        "source": {"kind": "file", "path": str(fixture)},
        "mode": "restore_only",
        "restoration_settings": {},
        "upscale": None,
        "subtitle": None,
        "segmentation": None,
        "output": {
            "output_root": str(output_root),
            "container": "mkv",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }


def _list_field(body: Any, key: str) -> list[Any] | None:
    if isinstance(body, list):
        return body
    if isinstance(body, dict) and isinstance(body.get(key), list):
        return body[key]
    return None


def evaluate_backend_http(
    *,
    ready: Mapping[str, Any],
    v1_status: int | None,
    v1_health: Any,
    v2_status: int | None,
    v2_health: Any,
    unauth_status: int | None,
    shutdown: Mapping[str, Any],
) -> Gate:
    failures: list[str] = []
    facts: dict[str, Any] = {"ready_line": dict(ready) if isinstance(ready, dict) else None}
    failures.extend(_ready_line_failures(ready))
    session = ready.get("session_id") if isinstance(ready, dict) else None

    if v1_status != 200 or not isinstance(v1_health, dict):
        failures.append(f"GET /api/v1/health returned {v1_status}")
    else:
        facts["v1_health"] = v1_health
        if (
            v1_health.get("state") != "ready"
            or v1_health.get("session_id") != session
            or not _valid_protocol_version(v1_health.get("protocol_version"), 1)
        ):
            failures.append("v1 health does not match the ready line (state, session, or protocol)")

    if v2_status != 200 or not isinstance(v2_health, dict):
        failures.append(f"GET /api/v2/health returned {v2_status}")
    else:
        facts["v2_health"] = v2_health
        if (
            not _valid_protocol_version(v2_health.get("protocol_version"), 2)
            or v2_health.get("state") != "ready"
            or v2_health.get("session_id") != session
        ):
            failures.append("v2 health does not match the ready line (state, session, or protocol)")
        if v2_health.get("http_ready") is not True:
            failures.append("v2 health reports http_ready is not true")

    if unauth_status != 401:
        failures.append(f"unauthenticated v2 health returned {unauth_status}, expected 401")

    facts["shutdown"] = dict(shutdown)
    if shutdown.get("shutdown_http_status") != 202:
        failures.append(f"POST /api/v1/shutdown returned {shutdown.get('shutdown_http_status')}, expected 202")
    if shutdown.get("forced_kill"):
        failures.append("core did not exit after shutdown and had to be killed")
    elif shutdown.get("exit_code") != 0:
        failures.append(f"core exited with code {shutdown.get('exit_code')} after shutdown")
    if not shutdown.get("process_table_observable"):
        failures.append("process table unavailable; child-process cleanup could not be verified")
    if shutdown.get("children_alive_after_shutdown"):
        failures.append(f"child processes still alive after shutdown: {shutdown.get('children_alive_after_shutdown')}")
    return _gate(
        "backend_http", failures,
        "core answered health and auth checks and shut down cleanly with no leftover children", facts,
    )


def evaluate_processing_readiness(
    *,
    v2_health: Any,
    v1_models: Any,
    v2_models: Any,
    submit_status: int | None,
    submit_body: Any,
) -> Gate:
    """Readiness must be proven by evidence, not by the flag alone."""
    failures: list[str] = []
    error_code = None
    if isinstance(submit_body, dict) and isinstance(submit_body.get("error"), dict):
        error_code = submit_body["error"].get("code")
    claimed = v2_health.get("processing_workers_ready") if isinstance(v2_health, dict) else None
    v2_engine_count_present = isinstance(v2_health, dict) and "available_engine_count" in v2_health
    v2_available_engines = v2_health.get("available_engine_count") if isinstance(v2_health, dict) else None
    v2_engine_count_valid = (
        isinstance(v2_available_engines, int)
        and not isinstance(v2_available_engines, bool)
        and v2_available_engines >= 0
    )
    models_v1 = _list_field(v1_models, "models")
    models_v2 = _list_field(v2_models, "models")
    verified_local = [
        m.get("model_id") for m in (models_v1 or [])
        if isinstance(m, dict) and m.get("verification_state") == "verified" and m.get("local_available") is True
    ]
    selectable_v2 = [m.get("model_id") for m in (models_v2 or []) if isinstance(m, dict) and m.get("selectable") is True]
    v2_upscale_ready = bool(claimed) and bool(selectable_v2) and v2_engine_count_valid and v2_available_engines > 0
    facts: dict[str, Any] = {
        "claimed_processing_workers_ready": claimed,
        "submit_probe_mode": "restore_only",
        "verified_local_model_ids": verified_local,
        "v2_available_engine_count": v2_available_engines,
        "v2_upscale_ready": v2_upscale_ready,
        "v2_selectable_model_ids": selectable_v2,
        "v2_verification_states": {m.get("model_id"): m.get("verification_state") for m in (models_v2 or []) if isinstance(m, dict)},
        "submit_probe_status": submit_status,
        "submit_probe_error_code": error_code,
    }
    if not isinstance(claimed, bool):
        failures.append("omitted fact: v2 health processing_workers_ready is not a boolean")
    if v2_engine_count_present and not v2_engine_count_valid:
        failures.append("omitted fact: v2 health available_engine_count is not a non-negative integer")
    if models_v1 is None:
        failures.append("omitted fact: v1 model list unavailable")
    if models_v2 is None:
        failures.append("omitted fact: v2 model list unavailable")
    if submit_status is None:
        failures.append("submit probe did not reach the core")
    if failures:
        return Gate("processing_readiness", FAIL, "; ".join(failures), facts, failures)

    accepted = submit_status == 202
    if claimed:
        if not verified_local:
            failures.append("false ready: health reports processing_workers_ready=true with no verified local restoration model artifact")
        if not accepted:
            failures.append(f"false ready: health reports ready but the v2 restore_only submit probe returned {submit_status} {error_code}")
        if selectable_v2 and v2_engine_count_valid and v2_available_engines < len(selectable_v2):
            failures.append(
                f"contradiction: v2 models report {len(selectable_v2)} selectable engine(s) "
                f"while v2 health reports available_engine_count={v2_available_engines}"
            )
        if failures:
            return Gate("processing_readiness", FAIL, "; ".join(failures), facts, failures)
        if v2_upscale_ready:
            detail = (
                "health, verified local restoration artifacts, and the restore_only submit probe agree that "
                f"restore_only processing is ready; v2 upscale engines selectable: "
                f"{', '.join(map(str, selectable_v2))} (E2E still required)"
            )
        else:
            detail = (
                "health, verified local restoration artifacts, and the restore_only submit probe agree that "
                f"restore_only processing is ready (v2 upscale engines not ready: selectable={len(selectable_v2)}, "
                f"available_engine_count={v2_available_engines}; E2E still required)"
            )
        return Gate("processing_readiness", PASS, detail, facts, [])

    if accepted:
        return Gate(
            "processing_readiness", FAIL,
            "contradiction: health reports processing unavailable but the v2 submit probe was accepted (202)",
            facts, ["contradiction: accepted submit while processing unavailable"],
        )
    if submit_status != 503 or error_code != "workers_not_ready":
        return Gate(
            "processing_readiness", FAIL,
            f"unexpected v2 submit probe refusal while processing unavailable: {submit_status} {error_code} (expected 503 workers_not_ready)",
            facts, [f"unexpected submit probe refusal: {submit_status} {error_code} (expected 503 workers_not_ready)"],
        )
    note = "" if not verified_local else f"; verified local artifacts exist ({', '.join(map(str, verified_local))}) but no executor is bound"
    return Gate(
        "processing_readiness", BLOCKED,
        f"processing workers unavailable: health reports false and the submit probe was refused with {submit_status} {error_code}{note}",
        facts, [],
    )


def production_e2e_gate(processing: Gate) -> Gate:
    if processing.status == PASS:
        detail = ("NOT_RUN: restore_only readiness evidence is present, but this runner does not yet submit a real job and "
                  "verify its output, so no end-to-end result exists")
    else:
        detail = "NOT_RUN: processing workers are unavailable, so no real inference or restoration job ran"
    return Gate("production_e2e", NOT_RUN, detail, {"real_inference_executed": False, "end_to_end_executed": False}, [])


def run_backend_checks(core_python: Path, out_dir: Path, fixture: Path) -> tuple[Gate, Gate, dict[str, Any]]:
    token = secrets.token_urlsafe(32)
    data_dir = out_dir / "core-data"
    submit_root = out_dir / "submit-probe-output"
    stderr_log = out_dir / "logs" / "core-stderr.log"
    data_dir.mkdir(parents=True, exist_ok=True)
    submit_root.mkdir(parents=True, exist_ok=True)
    try:
        core = CoreProcess(core_python, data_dir, token, stderr_log)
    except ToolError as exc:
        return (
            Gate("backend_http", FAIL, str(exc), {}, [str(exc)]),
            Gate("processing_readiness", NOT_RUN, "not evaluated: the core did not start", {}, []),
            {"core_stderr_file": str(stderr_log)},
        )
    ready_failures = _ready_line_failures(getattr(core, "ready", None))
    core_port = getattr(core, "port", None)
    if ready_failures or not _valid_port(core_port) or core.ready.get("port") != core_port:
        core.kill_tree()
        failures = ready_failures or ["core port does not match ready line"]
        return (
            Gate(
                "backend_http",
                FAIL,
                "core server ready line failed validation; refusing to send authenticated requests",
                {"ready_line": dict(core.ready) if isinstance(core.ready, dict) else None},
                failures,
            ),
            Gate("processing_readiness", NOT_RUN, "not evaluated: core ready line is invalid", {}, []),
            {"core_stderr_file": str(stderr_log)},
        )
    client = BackendClient(core.port, token)
    probes: dict[str, Any] = {}
    try:
        probes["v1_status"], probes["v1_health"] = client.request("GET", "/api/v1/health")
        probes["v2_status"], probes["v2_health"] = client.request("GET", "/api/v2/health")
        probes["unauth_status"], _ = client.request("GET", "/api/v2/health", auth=False)
        _, probes["v1_models"] = client.request("GET", "/api/v1/models")
        _, probes["v2_models"] = client.request("GET", "/api/v2/models")
        probes["submit_status"], probes["submit_body"] = client.request(
            "POST", "/api/v2/jobs", submit_probe_payload(fixture, submit_root),
        )
    finally:
        shutdown = core.shutdown(client)
        core.kill_tree()
    backend = evaluate_backend_http(
        ready=core.ready, v1_status=probes["v1_status"], v1_health=probes["v1_health"],
        v2_status=probes["v2_status"], v2_health=probes["v2_health"],
        unauth_status=probes["unauth_status"], shutdown=shutdown,
    )
    backend.facts["weights_env_names_present"] = core.weights_env_present
    if backend.status == FAIL and core.stderr_tail():
        backend.facts["core_stderr_tail"] = core.stderr_tail()
    processing = evaluate_processing_readiness(
        v2_health=probes["v2_health"], v1_models=probes["v1_models"], v2_models=probes["v2_models"],
        submit_status=probes["submit_status"], submit_body=probes["submit_body"],
    )
    return backend, processing, {"core_stderr_file": str(stderr_log)}


# ---------------------------------------------------------------- report and decision

def decide(gates: Sequence[Gate]) -> tuple[str, int]:
    if any(g.status == FAIL for g in gates):
        return FAIL, EXIT_FAIL
    if any(g.status in (BLOCKED, NOT_RUN) for g in gates):
        return BLOCKED, EXIT_BLOCKED
    return PASS, EXIT_PASS


def report_completeness_failures(report: Mapping[str, Any]) -> list[str]:
    """An omitted report field, empty required container, or PASS gate with no facts is incomplete."""
    failures = [
        f"omitted report field: {key}"
        for key in REPORT_REQUIRED
        if report.get(key) in (None, "", [], {})
    ]
    for gate in report.get("gates", []):
        if gate.get("status") == PASS and not gate.get("facts"):
            failures.append(f"omitted facts for PASS gate {gate.get('name')}")
    return failures


def build_report(
    *,
    gates: list[Gate],
    started: str,
    repository: Mapping[str, Any],
    tools: Mapping[str, Any],
    fixture: Mapping[str, Any],
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    overall, code = decide(gates)
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_utc": started,
        "repository": dict(repository),
        "host": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "tools": dict(tools),
        "fixture": dict(fixture),
        "gates": [asdict(g) for g in gates],
        "claims": {
            "real_inference_executed": False,
            "end_to_end_restoration_executed": False,
            "synthetic_fixture_counted_as_restoration_proof": False,
        },
        "limitations": LIMITATIONS,
        "overall": overall,
        "exit_code": code,
    }
    report.update(extra)
    completeness = report_completeness_failures(report)
    if completeness:
        report["gates"].append(asdict(Gate("report_completeness", FAIL, "; ".join(completeness[:3]), {}, completeness)))
        report["overall"], report["exit_code"] = FAIL, EXIT_FAIL
    return report


LIMITATIONS = [
    "Production processing workers are not connected in this build, so no real restoration, upscaling, or inference runs and production_e2e is NOT_RUN.",
    "The media fixture is synthetic and tests plumbing only. It is not restoration, quality, or performance evidence.",
    "Child-process cleanup is checked at idle shutdown only. No active job or worker exists to exercise cancellation or drain.",
    "The v2 submit probe uses a restore_only request that must be refused with 503 workers_not_ready while processing workers are unavailable. When workers are connected, an accepted restore_only probe creates a queued job in the runner's isolated core-data directory that is not cancelled by this runner; v2 upscale engine readiness is reported separately.",
    "No GPU, VRAM, throughput, or RAM measurement is taken. Only Windows host behavior is verified, and only by the run recorded in the report.",
]


def validate_output_dir(path: Path) -> Path:
    resolved = path.resolve()
    if resolved == REPO_ROOT.resolve() or REPO_ROOT.resolve() in resolved.parents:
        raise UsageError("output directory must be outside the repository; generated media and state stay out of source")
    if resolved.exists() and (not resolved.is_dir() or any(resolved.iterdir())):
        raise UsageError("output directory must be absent or an empty directory, so evidence is not mixed with older runs")
    return resolved


def _git_state() -> dict[str, Any]:
    head = _run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], timeout=60)
    status = _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], timeout=60)
    return {
        "head": head.stdout.strip() if head.returncode == 0 else None,
        "worktree_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def check_environment(core_python: Path, ffmpeg: str, ffprobe: str) -> dict[str, Any]:
    """Refuse to run unless every tool is present. A missing tool means nothing was verified."""
    if not core_python.is_file():
        raise UsageError(f"core interpreter not found: {core_python}. Run: uv sync --project nirmal-core --extra test --extra video")
    if shutil.which(ffmpeg) is None and not Path(ffmpeg).is_file():
        raise UsageError("ffmpeg was not found; install FFmpeg or pass --ffmpeg")
    if shutil.which(ffprobe) is None and not Path(ffprobe).is_file():
        raise UsageError("ffprobe was not found; install FFmpeg or pass --ffprobe")
    try:
        done = _run([str(core_python), "-"], timeout=120, cwd=CORE_ROOT, input_text=_CORE_IMPORT_SCRIPT)
        if done.returncode != 0:
            raise UsageError(f"core interpreter cannot import the Nirmal core: {_tail(done.stderr, 300)}")
        lines = done.stdout.split()
        return {
            "core_python": str(core_python),
            "core_python_version": lines[0] if len(lines) > 0 else None,
            "av_version": lines[1] if len(lines) > 1 else None,
            "numpy_version": lines[2] if len(lines) > 2 else None,
            "ffmpeg": tool_first_line(ffmpeg),
            "ffprobe": tool_first_line(ffprobe),
        }
    except ToolError as exc:
        raise UsageError(str(exc)) from exc


def run_verification(args: argparse.Namespace) -> dict[str, Any]:
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    out_dir = validate_output_dir(args.output_dir)
    core_python = args.core_python
    tools = check_environment(core_python, args.ffmpeg, args.ffprobe)
    media_dir = out_dir / "media"
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg, ffprobe = args.ffmpeg, args.ffprobe
    gates: list[Gate] = []

    fixture_path = media_dir / "synthetic-plumbing-fixture.mp4"
    fixture_facts: dict[str, Any] | None = None
    try:
        generate_fixture(ffmpeg, fixture_path)
        fixture_facts = probe_media_facts(core_python, ffprobe, fixture_path)
        failures = check_media_facts(fixture_facts, require_audio=True, expected=FIXTURE_SPEC)
        gates.append(media_gate("media_fixture_plumbing", fixture_facts, failures,
                                "synthetic fixture: 240 frames, 10 s, A/V agree, BT.709 tags accepted by core (plumbing only)"))
    except ToolError as exc:
        gates.append(Gate("media_fixture_plumbing", FAIL, str(exc), {}, [str(exc)]))

    passthrough_path = media_dir / "passthrough.mkv"
    try:
        if fixture_facts is None:
            raise ToolError("source fixture was not generated, so the passthrough cannot be checked")
        remux_passthrough(ffmpeg, fixture_path, passthrough_path)
        output_facts = probe_media_facts(core_python, ffprobe, passthrough_path)
        failures = check_passthrough(fixture_facts, output_facts)
        gates.append(media_gate("media_passthrough_output", output_facts, failures,
                                "stream-copy MKV matches its source on frames, durations, A/V, and color (plumbing only)"))
    except ToolError as exc:
        gates.append(Gate("media_passthrough_output", FAIL, str(exc), {}, [str(exc)]))

    media_path = args.media.resolve() if args.media is not None else None
    if media_path is not None:
        try:
            user_facts = probe_media_facts(core_python, ffprobe, media_path)
            failures = check_media_facts(user_facts, require_audio=False, expect_cfr=False)
            gates.append(media_gate("user_media_probe", user_facts, failures,
                                    "user media probed read-only: facts agree across probes (no processing performed)"))
        except ToolError as exc:
            gates.append(Gate("user_media_probe", FAIL, str(exc), {}, [str(exc)]))

    backend, processing, backend_extra = run_backend_checks(core_python, out_dir, fixture_path)
    gates.extend([backend, processing, production_e2e_gate(processing)])

    fixture_info = {
        "label": FIXTURE_LABEL,
        "note": FIXTURE_NOTE,
        "spec": FIXTURE_SPEC,
        "restoration_proof": False,
        "path": str(fixture_path),
    }
    extra = {
        "backend_logs": backend_extra,
        "user_media": str(media_path) if media_path else None,
        "output_dir": str(out_dir),
    }
    return build_report(
        gates=gates, started=started, repository=_git_state(), tools=tools, fixture=fixture_info, extra=extra,
    )


def print_summary(report: Mapping[str, Any], report_path: Path) -> None:
    print(f"Nirmal verification  overall={report['overall']}  exit={report['exit_code']}")
    for gate in report["gates"]:
        print(f"  [{gate['status']:<7}] {gate['name']:<24} {gate['detail']}")
    print(f"Report: {report_path}")
    print("Fixture is synthetic plumbing only. No real inference or restoration was executed.")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    if DEFAULT_VENV_PYTHON.is_file():
        default_venv = str(DEFAULT_VENV_PYTHON)
    elif ROOT_VENV_PYTHON.is_file():
        default_venv = str(ROOT_VENV_PYTHON)
    else:
        default_venv = sys.executable
    parser = argparse.ArgumentParser(description="Truthful headless verification of the Nirmal core and FFmpeg media path.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="fresh directory outside the repository for the report, media, and core state")
    parser.add_argument("--core-python", type=Path, default=Path(default_venv),
                        help="interpreter that imports the Nirmal core (default: nirmal-core/.venv or .venv)")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    parser.add_argument("--media", type=Path, default=None, help="optional local media file to probe read-only")
    parser.add_argument("--json", action="store_true", help="also print the full JSON report to stdout")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        args.output_dir = Path(tempfile.gettempdir()) / f"nirmal-verify-{stamp}-{uuid.uuid4().hex[:8]}"
    if args.media is not None:
        args.media = args.media.resolve()
        if not args.media.is_file():
            parser.error("--media must be an existing local file")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run_verification(args)
    except UsageError as exc:
        print(f"verify_nirmal: {exc}", file=sys.stderr)
        return EXIT_USAGE
    report_path = Path(report["output_dir"]) / REPORT_NAME
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print_summary(report, report_path)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    return int(report["exit_code"])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
