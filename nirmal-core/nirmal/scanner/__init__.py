"""Stage 2 media probing and deterministic span-manifest primitives."""

from .detector import DetectorArtifact, DetectorGateError, RawPrediction, RfdetrDetector, inspect_rfdetr_artifact
from .frequency import FrequencyCollapseEvidence, assess_prior_demosaic
from .grouping import (
    coarse_sample_indices,
    fine_sample_indices,
    group_positive_spans,
    smooth_roi_trajectories,
)
from .journal import ScanJournal, ScanJournalError
from .manifest import (
    ScanCheckpoint,
    SpanManifest,
    load_checkpoint,
    load_manifest,
    save_checkpoint,
    save_manifest,
    sha256_file,
)
from .probe import MediaProbeError, probe_media
from .scan import ScanResult, iter_pyav_rgb_frames, scan_video
from .stage import run_scan_stage
from .types import Box, Detection, FrameStamp, ManualROI, MediaProbe, MediaStream, PositiveSpanKind, ScanSpan, SpanKind

__all__ = [
    "Box",
    "Detection",
    "DetectorArtifact",
    "DetectorGateError",
    "FrameStamp",
    "FrequencyCollapseEvidence",
    "ManualROI",
    "MediaProbe",
    "MediaProbeError",
    "MediaStream",
    "ScanCheckpoint",
    "ScanJournal",
    "ScanJournalError",
    "ScanResult",
    "ScanSpan",
    "PositiveSpanKind",
    "SpanKind",
    "SpanManifest",
    "RawPrediction",
    "RfdetrDetector",
    "coarse_sample_indices",
    "assess_prior_demosaic",
    "fine_sample_indices",
    "group_positive_spans",
    "inspect_rfdetr_artifact",
    "iter_pyav_rgb_frames",
    "load_checkpoint",
    "load_manifest",
    "probe_media",
    "save_checkpoint",
    "save_manifest",
    "scan_video",
    "run_scan_stage",
    "sha256_file",
    "smooth_roi_trajectories",
]
