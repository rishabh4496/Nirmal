"""RFC-shaped span manifests and source-bound scan checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from .types import Box, FrameStamp, MediaProbe, POSITIVE_SPAN_KINDS, ScanSpan, SpanKind


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: str | Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Return the streaming SHA-256 identity used to bind resume artifacts."""

    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _ratio(value: Fraction | None) -> dict[str, int] | None:
    if value is None:
        return None
    return {"num": value.numerator, "den": value.denominator}


def _stamp_to_dict(stamp: FrameStamp) -> dict[str, Any]:
    return {
        "frame_index": stamp.frame_index,
        "pts": stamp.pts,
        "time_base": _ratio(stamp.time_base),
        "duration": stamp.duration,
        "key_frame": stamp.key_frame,
    }


def _stamp_from_dict(value: Any) -> FrameStamp:
    if not isinstance(value, dict) or type(value.get("frame_index")) is not int:
        raise ValueError("frame timestamp entries must include an integer frame_index")
    pts, duration, key_frame = value.get("pts"), value.get("duration"), value.get("key_frame", False)
    if pts is not None and type(pts) is not int:
        raise ValueError("frame PTS must be an integer or null")
    if duration is not None and type(duration) is not int:
        raise ValueError("frame duration must be an integer or null")
    if type(key_frame) is not bool:
        raise ValueError("frame key_frame must be boolean")
    return FrameStamp(value["frame_index"], pts, _parse_ratio(value.get("time_base")), duration, key_frame)


def _parse_ratio(value: Any) -> Fraction | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"num", "den"}:
        raise ValueError("rational values must contain num and den")
    numerator, denominator = value["num"], value["den"]
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        raise ValueError("invalid rational value")
    return Fraction(numerator, denominator)


def _span_to_dict(span: ScanSpan) -> dict[str, Any]:
    return {
        "span_id": span.span_id,
        "start_frame": span.start_frame,
        "end_frame": span.end_frame,
        "kind": span.kind,
        "state": span.state,
        "shot_id": span.shot_id,
        "confidence": span.confidence,
        "rois": [
            {"frame": frame, "x0": box.x0, "y0": box.y0, "x1": box.x1, "y1": box.y1}
            for frame, box in span.rois
        ],
        "context_start_frame": span.context_start_frame,
        "context_end_frame": span.context_end_frame,
        "retry_count": span.retry_count,
    }


def _span_from_dict(value: Any) -> ScanSpan:
    if not isinstance(value, dict):
        raise ValueError("span records must be objects")
    rois: list[tuple[int, Box]] = []
    for roi in value.get("rois", []):
        if (
            not isinstance(roi, dict)
            or type(roi.get("frame")) is not int
            or any(type(roi.get(key)) not in {int, float} for key in ("x0", "y0", "x1", "y1"))
        ):
            raise ValueError("ROI entries must contain an integer frame and numeric rectangle coordinates")
        rois.append((roi["frame"], Box(float(roi["x0"]), float(roi["y0"]), float(roi["x1"]), float(roi["y1"]))))
    kind = value.get("kind")
    if kind not in {"clean_passthrough", *POSITIVE_SPAN_KINDS}:
        raise ValueError("unsupported span kind")
    return ScanSpan(
        span_id=str(value["span_id"]),
        start_frame=int(value["start_frame"]),
        end_frame=int(value["end_frame"]),
        kind=kind,  # type: ignore[arg-type]
        state=str(value.get("state", "detected")),
        shot_id=int(value.get("shot_id", 0)),
        confidence=float(value.get("confidence", 0.0)),
        rois=tuple(rois),
        context_start_frame=value.get("context_start_frame"),
        context_end_frame=value.get("context_end_frame"),
        retry_count=int(value.get("retry_count", 0)),
    )


@dataclass(frozen=True, slots=True)
class SpanManifest:
    job_id: str
    source_path: str
    source_sha256: str
    width: int
    height: int
    frame_count: int
    fps: Fraction | None
    time_base: Fraction | None
    revision: int
    spans: tuple[ScanSpan, ...]
    frame_stamps: tuple[FrameStamp, ...]
    manifest_version: int = 1

    def __post_init__(self) -> None:
        try:
            parsed_job = uuid.UUID(self.job_id)
        except (ValueError, AttributeError) as exc:
            raise ValueError("job_id must be a lowercase UUIDv4") from exc
        if parsed_job.version != 4 or str(parsed_job) != self.job_id:
            raise ValueError("job_id must be a lowercase UUIDv4")
        if not _SHA256.fullmatch(self.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        if self.width <= 0 or self.height <= 0 or self.frame_count < 0 or self.revision < 0:
            raise ValueError("manifest dimensions, frame count, or revision are invalid")
        if len(self.frame_stamps) != self.frame_count:
            raise ValueError("manifest must retain exactly one timestamp record per decoded frame")
        if any(stamp.frame_index != index for index, stamp in enumerate(self.frame_stamps)):
            raise ValueError("manifest frame timestamp indices must be continuous from zero")
        ordered = sorted(self.spans, key=lambda span: (span.start_frame, span.end_frame, span.kind, span.span_id))
        if list(self.spans) != ordered:
            raise ValueError("manifest spans must be sorted by inclusive frame range")
        active: list[ScanSpan] = []
        for span in self.spans:
            if span.end_frame >= self.frame_count:
                raise ValueError("span frame is outside the source")
            active = [prior for prior in active if prior.end_frame >= span.start_frame]
            for prior in active:
                if prior.kind == "clean_passthrough" or span.kind == "clean_passthrough" or prior.kind == span.kind:
                    raise ValueError("manifest spans overlap within a kind or with clean passthrough")
            active.append(span)

    @classmethod
    def from_probe(
        cls,
        *,
        job_id: str,
        probe: MediaProbe,
        source_sha256: str,
        revision: int,
        spans: tuple[ScanSpan, ...],
    ) -> "SpanManifest":
        video = probe.video_stream
        if video.width is None or video.height is None:
            raise ValueError("video dimensions are missing from probe metadata")
        ordered = tuple(sorted(spans, key=lambda span: (span.start_frame, span.end_frame, span.kind, span.span_id)))
        return cls(
            job_id=job_id,
            source_path=probe.path,
            source_sha256=source_sha256,
            width=video.width,
            height=video.height,
            frame_count=probe.frame_count,
            fps=probe.frame_rate,
            time_base=probe.time_base,
            revision=revision,
            spans=ordered,
            frame_stamps=probe.frame_stamps,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "job_id": self.job_id,
            "source": {
                "path": self.source_path,
                "sha256": self.source_sha256,
                "width": self.width,
                "height": self.height,
                "frame_count": self.frame_count,
                "fps": _ratio(self.fps),
                "time_base": _ratio(self.time_base),
                "frame_timestamps": [_stamp_to_dict(stamp) for stamp in self.frame_stamps],
            },
            "revision": self.revision,
            "spans": [_span_to_dict(span) for span in self.spans],
        }

    @classmethod
    def from_dict(cls, value: Any) -> "SpanManifest":
        if not isinstance(value, dict) or value.get("manifest_version") != 1:
            raise ValueError("unsupported span manifest version")
        source = value.get("source")
        if not isinstance(source, dict):
            raise ValueError("manifest source must be an object")
        spans = tuple(_span_from_dict(span) for span in value.get("spans", []))
        raw_stamps = source.get("frame_timestamps")
        if not isinstance(raw_stamps, list):
            raise ValueError("manifest source.frame_timestamps is required for exact media timing")
        frame_stamps = tuple(_stamp_from_dict(stamp) for stamp in raw_stamps)
        return cls(
            job_id=str(value["job_id"]),
            source_path=str(source["path"]),
            source_sha256=str(source["sha256"]),
            width=int(source["width"]),
            height=int(source["height"]),
            frame_count=int(source["frame_count"]),
            fps=_parse_ratio(source.get("fps")),
            time_base=_parse_ratio(source.get("time_base")),
            revision=int(value["revision"]),
            spans=spans,
            frame_stamps=frame_stamps,
        )


@dataclass(frozen=True, slots=True)
class ScanCheckpoint:
    manifest: SpanManifest
    coarse_stride: int
    coarse_completed_through: int
    positive_coarse_frames: tuple[int, ...]
    refined_ranges: tuple[tuple[int, int], ...]
    hard_cut_frames: tuple[int, ...]
    updated_at: str
    checkpoint_version: int = 1

    def __post_init__(self) -> None:
        if self.coarse_stride < 1:
            raise ValueError("coarse_stride must be positive")
        if self.coarse_completed_through < -1 or self.coarse_completed_through >= self.manifest.frame_count:
            raise ValueError("coarse checkpoint frame is outside the source")
        if any(not 0 <= frame < self.manifest.frame_count for frame in self.positive_coarse_frames):
            raise ValueError("positive coarse sample is outside the source")
        if tuple(sorted(set(self.positive_coarse_frames))) != self.positive_coarse_frames:
            raise ValueError("positive coarse frames must be unique and sorted")
        for start, end in self.refined_ranges:
            if start < 0 or end < start or end >= self.manifest.frame_count:
                raise ValueError("refined checkpoint range is invalid")
        if tuple(sorted(set(self.hard_cut_frames))) != self.hard_cut_frames:
            raise ValueError("hard-cut frames must be unique and sorted")
        if any(frame < 0 or frame >= self.manifest.frame_count for frame in self.hard_cut_frames):
            raise ValueError("hard-cut frame is outside the source")

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_version": self.checkpoint_version,
            "job_id": self.manifest.job_id,
            "source_sha256": self.manifest.source_sha256,
            "coarse_stride": self.coarse_stride,
            "coarse_completed_through": self.coarse_completed_through,
            "positive_coarse_frames": list(self.positive_coarse_frames),
            "refined_ranges": [[start, end] for start, end in self.refined_ranges],
            "hard_cut_frames": list(self.hard_cut_frames),
            "updated_at": self.updated_at,
            "manifest": self.manifest.to_dict(),
        }

    @classmethod
    def create(
        cls,
        manifest: SpanManifest,
        *,
        coarse_stride: int,
        coarse_completed_through: int,
        positive_coarse_frames: tuple[int, ...] = (),
        refined_ranges: tuple[tuple[int, int], ...] = (),
        hard_cut_frames: tuple[int, ...] = (),
    ) -> "ScanCheckpoint":
        return cls(
            manifest=manifest,
            coarse_stride=coarse_stride,
            coarse_completed_through=coarse_completed_through,
            positive_coarse_frames=tuple(sorted(set(positive_coarse_frames))),
            refined_ranges=tuple(sorted(refined_ranges)),
            hard_cut_frames=tuple(sorted(set(hard_cut_frames))),
            updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        )

    @classmethod
    def from_dict(cls, value: Any) -> "ScanCheckpoint":
        if not isinstance(value, dict) or value.get("checkpoint_version") != 1:
            raise ValueError("unsupported scan checkpoint version")
        manifest = SpanManifest.from_dict(value.get("manifest"))
        if value.get("job_id") != manifest.job_id or value.get("source_sha256") != manifest.source_sha256:
            raise ValueError("checkpoint source/job identity disagrees with its manifest")
        ranges = value.get("refined_ranges", [])
        if not isinstance(ranges, list) or any(not isinstance(pair, list) or len(pair) != 2 for pair in ranges):
            raise ValueError("refined_ranges must be pairs of frame indices")
        return cls(
            manifest=manifest,
            coarse_stride=int(value["coarse_stride"]),
            coarse_completed_through=int(value["coarse_completed_through"]),
            positive_coarse_frames=tuple(int(frame) for frame in value.get("positive_coarse_frames", [])),
            refined_ranges=tuple((int(pair[0]), int(pair[1])) for pair in ranges),
            hard_cut_frames=tuple(int(frame) for frame in value.get("hard_cut_frames", [])),
            updated_at=str(value["updated_at"]),
        )


def _atomic_json(path: str | Path, value: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as output:
            temp_path = output.name
            json.dump(value, output, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp_path, destination)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def save_manifest(path: str | Path, manifest: SpanManifest) -> None:
    """Atomically export the current manifest revision."""

    _atomic_json(path, manifest.to_dict())


def load_manifest(path: str | Path) -> SpanManifest:
    with Path(path).open("r", encoding="utf-8") as source:
        return SpanManifest.from_dict(json.load(source))


def save_checkpoint(path: str | Path, checkpoint: ScanCheckpoint) -> None:
    """Atomically persist scanner progress and its source-bound manifest snapshot."""

    _atomic_json(path, checkpoint.to_dict())


def load_checkpoint(
    path: str | Path,
    *,
    expected_job_id: str,
    expected_source_sha256: str,
) -> ScanCheckpoint:
    with Path(path).open("r", encoding="utf-8") as source:
        checkpoint = ScanCheckpoint.from_dict(json.load(source))
    if checkpoint.manifest.job_id != expected_job_id:
        raise ValueError("checkpoint belongs to a different job")
    if checkpoint.manifest.source_sha256 != expected_source_sha256:
        raise ValueError("source SHA-256 changed; this checkpoint cannot be resumed")
    return checkpoint
