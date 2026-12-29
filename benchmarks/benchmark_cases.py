"""Canonical Nirmal benchmark case matrix and NOT RUN planning.

Every case is explicit about whether it is ready, gated, or skipped. Plans
contain no measurements; measured canonical rows require a ready case and a
successful command with the declared artifact provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from benchmark_schema import (
    PLAN_TYPE,
    SCHEMA_VERSION,
    build_not_run_record,
    utc_now,
    validate_plan,
)


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    title: str
    stage: str
    application: str
    execution_state: str
    prerequisites: tuple[str, ...]
    notes: tuple[str, ...] = ()
    requires_model_artifact: bool = False


CANONICAL_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        case_id="nirmal.stage1.scan.representative",
        title="Stage 1 scanner on representative 720p/1080p clips",
        stage="stage1_scan",
        application="nirmal",
        execution_state="gated",
        prerequisites=(
            "Representative 720p and 1080p source clips with documented scan conditions, stored outside the repository",
            "Verified RF-DETR artifact tree (detector.safetensors, detector.json, expected SHA-256) readable from the local weights root",
            "Nirmal core environment with detect and video extras plus CUDA-capable PyTorch",
            "Fresh stage result JSON path and output record path outside read-only weights and input files",
        ),
        requires_model_artifact=True,
        notes=(
            "No representative 720p/1080p measurement is reported in docs/benchmark_report.md.",
        ),
    ),
    BenchmarkCase(
        case_id="nirmal.stage1.scan.sparse-70-clean",
        title="Stage 1 sparse mosaic clip with approximately 70% clean frames",
        stage="stage1_scan",
        application="nirmal",
        execution_state="gated",
        prerequisites=(
            "A source clip with a separately documented annotation showing approximately 70% clean frames, stored outside the repository",
            "Verified RF-DETR detector weights and metadata with recorded SHA-256 digests",
            "Fresh result paths outside source media and read-only model roots",
        ),
        requires_model_artifact=True,
        notes=(
            "The clean-frame proportion is a fixture definition to verify from annotations; no clip or measured percentage is bundled here.",
        ),
    ),
    BenchmarkCase(
        case_id="nirmal.stage1.scan.ts-zero-frames",
        title="Stage 1 zero-decodable-frame .ts regression input",
        stage="stage1_scan",
        application="nirmal",
        execution_state="skipped",
        prerequisites=(
            "A documented .ts fixture that probes successfully but contains zero decodable video frames, stored outside the repository",
        ),
        notes=(
            "This is a rejection/regression case, not a performance run; it must not produce a measured timing or quality result.",
        ),
    ),
    BenchmarkCase(
        case_id="nirmal.stage1.scan.prior-demosaiced-rescue",
        title="Stage 1 prior-demosaiced rescue detection",
        stage="stage1_scan",
        application="nirmal",
        execution_state="gated",
        prerequisites=(
            "A source clip with independently confirmed prior-demosaiced/residual-mosaic regions and frame annotations, stored outside the repository",
            "Verified RF-DETR detector weights and metadata with recorded SHA-256 digests",
            "Fresh result paths outside source media and read-only model roots",
        ),
        requires_model_artifact=True,
        notes=(
            "No prior-demosaiced rescue quality or timing is inferred from a different fixture.",
        ),
    ),
    BenchmarkCase(
        case_id="nirmal.stage2.restore.representative",
        title="Stage 2 restoration on representative clips",
        stage="stage2_restore",
        application="nirmal",
        execution_state="gated",
        prerequisites=(
            "Representative input clip with confirmed mosaic_ltx spans and a Stage 1 SpanManifest",
            "Verified local LTX v1.2 weights laid out under the configured read-only weights root",
            "Available isolated LTX worker interpreter/environment (for example F:\\kukkiri\\python.exe) with Nirmal-owned writable cache and temp directories",
            "Benchmark driver that calls restore_manifest/restore_span and emits the documented Stage 2 result JSON contract",
            "Writable replacement-frame spill and output directories outside read-only weights and source media",
        ),
        requires_model_artifact=True,
        notes=(
            "Nirmal core has Stage 2 library APIs, but no integrated runnable Stage 2 benchmark driver is wired yet.",
        ),
    ),
    BenchmarkCase(
        case_id="nirmal.stage3.verify.representative",
        title="Stage 3 verification on representative restored frames",
        stage="stage3_verify",
        application="nirmal",
        execution_state="gated",
        prerequisites=(
            "Paired source and restored frame sequences from a real Stage 2 run on the representative clip",
            "Verified residual-block detector artifact and ROI evidence for the verified spans",
            "Benchmark driver that calls verify_frame_pairs and emits the serialized VerificationResult JSON contract",
            "Production calibration evidence for thresholds (current thresholds are provisional and uncalibrated)",
        ),
        requires_model_artifact=True,
        notes=(
            "Stage 3 metrics are descriptive until verification thresholds are calibrated; pass/borderline/fail labels are not production quality guarantees.",
        ),
    ),
    BenchmarkCase(
        case_id="nirmal.stage4.assemble.representative",
        title="Stage 4 verified frame assembly on representative clips",
        stage="stage4_assemble",
        application="nirmal",
        execution_state="gated",
        prerequisites=(
            "Stage 3 verification result(s) that PASS under current thresholds with matching source SHA-256 and exact replacement-frame coverage",
            "Replacement frame store produced by a real Stage 2 restore run for the representative clip",
            "Benchmark driver that calls assemble_verified_output and emits the serialized FrameMuxResult JSON contract",
            "Writable output path outside read-only model/weights roots and the source media file",
        ),
        notes=(
            "Frame-level muxing re-encodes video and stream-copies compatible audio/subtitle streams; it is not a lossless clean-passthrough copy.",
        ),
    ),
    BenchmarkCase(
        case_id="nirmal.upscale.representative",
        title="Upscale on representative 720p/1080p clips",
        stage="upscale",
        application="nirmal",
        execution_state="gated",
        prerequisites=(
            "Verified selectable upscaler artifact with pinned SHA-256 in nirmal.upscale registry (all current candidates are unverified and unselectable)",
            "Local .safetensors upscaler artifact readable from a read-only model root",
            "Benchmark driver that runs the real Spandrel adapter on the representative clip and emits the documented upscale result JSON contract",
            "Representative 720p/1080p clip for the requested scale and quality preset",
        ),
        requires_model_artifact=True,
        notes=(
            "No verified selectable upscaler artifact exists in the registry, so no upscale timing, memory, or quality claim is made.",
        ),
    ),
    BenchmarkCase(
        case_id="nirmal.end-to-end.representative",
        title="Integrated Nirmal scan-to-output pipeline on representative clips",
        stage="end_to_end",
        application="nirmal",
        execution_state="gated",
        prerequisites=(
            "Connected production dispatcher and workers covering Stages 1-4 and configured upscale, with all required artifacts verified locally",
            "Verified selectable restoration and upscaling artifacts available on the host",
            "Representative input clip and fixture manifest shared with any comparison run",
            "End-to-end benchmark driver contract (schema v1 does not define a measured end_to_end result payload)",
        ),
        requires_model_artifact=True,
        notes=(
            "processing_workers_ready remains false; no integrated restoration, upscaling, or muxing job is represented as complete.",
        ),
    ),
    BenchmarkCase(
        case_id="kukkiri.end-to-end.representative",
        title="Kukkiri reference pipeline on the shared representative clip",
        stage="end_to_end",
        application="kukkiri",
        execution_state="gated",
        prerequisites=(
            "Installed Kukkiri 0.19.8 runtime (for example F:\\kukkiri\\python.exe) with verified local weights",
            "Identical representative input clip, settings, and output validation plan as the Nirmal run",
            "Kukkiri benchmark adapter that emits the documented stage result JSON contract without writing inside the Kukkiri installation or weights roots",
            "Writable cache and output directories outside read-only Kukkiri installation and weights roots",
        ),
        requires_model_artifact=True,
        notes=(
            "The existing LTX smoke check exercised only a synthetic in-memory call, not a full Kukkiri pipeline benchmark.",
        ),
    ),
    BenchmarkCase(
        case_id="comparison.nirmal-vs-kukkiri.representative",
        title="Nirmal versus Kukkiri on identical fixture and settings",
        stage="end_to_end",
        application="comparison",
        execution_state="gated",
        prerequisites=(
            "Measured Nirmal end-to-end record and measured Kukkiri end-to-end record on the identical input clip, hardware, settings, and validation criteria",
            "Both real applications and fixtures actually runnable on the host",
            "Comparison rendering that publishes differences only when both measured records exist",
        ),
        notes=(
            "No Nirmal-versus-Kukkiri comparison is published until both sides have real measured records for the same fixture and settings.",
        ),
    ),
)

_BY_ID = {case.case_id: case for case in CANONICAL_CASES}


def case_ids() -> tuple[str, ...]:
    return tuple(case.case_id for case in CANONICAL_CASES)


def get_case(case_id: str) -> BenchmarkCase:
    try:
        return _BY_ID[case_id]
    except KeyError as exc:
        known = ", ".join(case_ids())
        raise KeyError(f"unknown benchmark case {case_id!r}; known cases: {known}") from exc


def select_cases(selected_ids: Iterable[str] | None = None) -> list[BenchmarkCase]:
    if selected_ids is None:
        return list(CANONICAL_CASES)
    selected: list[BenchmarkCase] = []
    seen: set[str] = set()
    for case_id in selected_ids:
        case = get_case(case_id)
        if case.case_id in seen:
            raise ValueError(f"duplicate case id requested: {case.case_id}")
        seen.add(case.case_id)
        selected.append(case)
    if not selected:
        raise ValueError("at least one benchmark case must be selected")
    return selected


def plan_records(
    selected_ids: Iterable[str] | None = None,
    *,
    generated_at: str | None = None,
) -> list[dict[str, object]]:
    timestamp = generated_at or utc_now()
    records = []
    for case in select_cases(selected_ids):
        records.append(
            build_not_run_record(
                case_id=case.case_id,
                title=case.title,
                stage=case.stage,
                application=case.application,
                execution_state=case.execution_state,
                prerequisites=case.prerequisites,
                notes=case.notes,
                generated_at=timestamp,
            )
        )
    return records


def build_plan(
    selected_ids: Iterable[str] | None = None,
    *,
    generated_at: str | None = None,
) -> dict[str, object]:
    timestamp = generated_at or utc_now()
    plan = {
        "schema_version": SCHEMA_VERSION,
        "document_type": PLAN_TYPE,
        "generated_at": timestamp,
        "records": plan_records(selected_ids, generated_at=timestamp),
    }
    return validate_plan(plan)
