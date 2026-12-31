"""Tests for the all-frame flicker and untouched-degradation audit.

Covers scripts/proof/flicker_audit.py (lane S2). Synthetic clips are encoded
and decoded with PyAV (libx264, yuv444p, crf 0) in pytest temp directories, so
the metrics, JSON, PNG strips and CLI exit codes all run on real MP4 files.
Nothing here mocks the metric path.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_FILE = REPO_ROOT / "scripts" / "proof" / "flicker_audit.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.proof import flicker_audit as FA  # noqa: E402

H, W = 144, 192  # multiples of the 16 px mosaic block so blocks tile exactly
FPS = 24
TORSO = (90, 130, 40, 150)   # y0, y1, x0, x1; lower region (y >= 0.48 * 144 = 69.12)
FACE = (20, 60, 70, 120)     # upper region
BIG_UPPER = (10, 70, 40, 150)  # 6600 px of upper-region degradation
SMALL_LOWER = (100, 116, 80, 112)  # 512 px of lower-region degradation
TINY = (60, 68, 100, 108)    # 64 px, below the 250 px evaluation floor


# ---------------------------------------------------------------------------
# Synthetic clip helpers
# ---------------------------------------------------------------------------

def _texture(seed: int = 7) -> np.ndarray:
    rng = np.random.RandomState(seed)
    chans = []
    for _ in range(3):
        field = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (H, W)), 1.0)
        chans.append(128.0 + 40.0 * field / (field.std() + 1e-9))
    return np.clip(np.round(np.stack(chans, axis=-1)), 0, 255).astype(np.uint8)


def _block_mosaic(img: np.ndarray, block: int = 16) -> np.ndarray:
    cells = img.astype(np.float64).reshape(H // block, block, W // block, block, 3).mean(axis=(1, 3))
    tiled = np.repeat(np.repeat(cells, block, axis=0), block, axis=1)
    return np.clip(np.round(tiled), 0, 255).astype(np.uint8)


def _rect_mask(rect: tuple[int, int, int, int]) -> np.ndarray:
    y0, y1, x0, x1 = rect
    mask = np.zeros((H, W), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


@dataclass
class Case:
    orig: list[np.ndarray]
    mos: list[np.ndarray]
    rest: list[np.ndarray]


def make_case(n: int = 40, mosaic_rects: tuple = (TORSO, FACE)) -> Case:
    """Static ground truth, mosaic over the given rects, and a perfect restoration."""
    base = _texture()
    blocky = _block_mosaic(base)
    region = np.zeros((H, W), dtype=bool)
    for rect in mosaic_rects:
        region |= _rect_mask(rect)
    mos_img = base.copy()
    mos_img[region] = blocky[region]
    return Case(
        orig=[base.copy() for _ in range(n)],
        mos=[mos_img.copy() for _ in range(n)],
        rest=[base.copy() for _ in range(n)],
    )


def revert(frames: list[np.ndarray], mos: list[np.ndarray], indices, rect) -> None:
    """Put the mosaic back into `rect` on the given frames (an untouched leak)."""
    mask = _rect_mask(rect)
    for f in indices:
        frames[f][mask] = mos[f][mask]


def write_video(path: Path, frames: list[np.ndarray], fps: int = FPS) -> Path:
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps, options={"crf": "0", "preset": "ultrafast"})
    codec = stream.codec_context
    codec.width = W
    codec.height = H
    codec.pix_fmt = "yuv444p"
    for index, arr in enumerate(frames):
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv444p")
        frame.pts = index
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path


def audit_args(
    tmp_path: Path,
    name: str,
    *,
    orig: list[np.ndarray],
    mos: list[np.ndarray],
    rest: list[np.ndarray],
    before: list[np.ndarray] | None = None,
    extra: tuple[str, ...] = (),
) -> list[str]:
    clips = tmp_path / f"{name}_clips"
    clips.mkdir(parents=True, exist_ok=True)
    args = [
        "--original", str(write_video(clips / "orig.mp4", orig)),
        "--mosaic", str(write_video(clips / "mos.mp4", mos)),
        "--restored", str(write_video(clips / "rest.mp4", rest)),
    ]
    if before is not None:
        args += ["--before", str(write_video(clips / "before.mp4", before))]
    args += ["--out-dir", str(tmp_path / name)]
    args += list(extra)
    return args


def load_json(tmp_path: Path, name: str) -> dict:
    return json.loads((tmp_path / name / "flicker_audit.json").read_text(encoding="utf-8"))


def run_in_process(tmp_path: Path, name: str, case: Case, rest=None, **kwargs) -> tuple[int, dict]:
    rc = FA.main(audit_args(tmp_path, name, orig=case.orig, mos=case.mos, rest=rest or case.rest, **kwargs))
    return rc, load_json(tmp_path, name)


def run_subprocess(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(AUDIT_FILE), *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        cwd=str(REPO_ROOT),
    )


# ---------------------------------------------------------------------------
# Clean and failing clips
# ---------------------------------------------------------------------------

def test_clean_restoration_passes_every_frame(tmp_path: Path) -> None:
    case = make_case(n=40)
    rc, summary = run_in_process(tmp_path, "clean", case)

    assert rc == 0
    assert summary["exit_code"] == 0
    assert summary["passed"] is True
    assert summary["frames_audited"] == 40
    assert len(summary["per_frame"]) == 40
    assert summary["failing_frame_count"] == 0
    assert summary["failing_frames"] == []
    assert summary["runs"] == []
    assert all(r["untouched_px"] == 0 for r in summary["per_frame"])
    assert all(r["failures"] == [] for r in summary["per_frame"])
    assert summary["outputs"]["timestamps_strip"] is None
    assert Image.open(summary["outputs"]["worst_strip"]).format == "PNG"


def test_three_frame_torso_flicker_caught_with_exact_range(tmp_path: Path) -> None:
    case = make_case(n=40)
    revert(case.rest, case.mos, [5, 6, 7], TORSO)  # torso reverts to mosaic for exactly 3 frames

    rc, summary = run_in_process(tmp_path, "flicker3", case)

    assert rc == 2
    assert summary["exit_code"] == 2
    assert summary["passed"] is False
    assert summary["untouched_failing_frames"] == [5, 6, 7]
    assert len(summary["runs"]) == 1
    run = summary["runs"][0]
    assert run["untouched_frame_range"] == [5, 7]
    assert run["region"] == "lower"
    assert run["region_label"] == FA.REGION_LABEL["lower"]
    assert run["max_lower_untouched_fraction"] > 0.9
    assert run["max_upper_untouched_fraction"] == 0.0
    # The temporal criterion flags the pop-in and pop-out boundary frames.
    assert run["temporal_frames"] == [5, 8]
    assert run["start_frame"] == 5 and run["end_frame"] == 8

    per_frame = summary["per_frame"]
    assert per_frame[6]["lower_untouched_fraction"] > 0.9
    assert per_frame[6]["upper_untouched_fraction"] == 0.0
    assert per_frame[4]["untouched_fraction"] == 0.0
    assert per_frame[9]["untouched_fraction"] == 0.0

    assert run["blob"] is not None
    x0, y0, x1, y1 = run["blob"]["bbox_xyxy"]
    assert y0 >= 70  # split row: the blob lives in the lower half
    assert abs(x0 - TORSO[2]) <= 4 and abs(x1 - TORSO[3]) <= 4
    assert abs(y0 - TORSO[0]) <= 4 and abs(y1 - TORSO[1]) <= 4


def test_back_facing_torso_dropout_30_frames_contiguous_run_and_strip(tmp_path: Path) -> None:
    case = make_case(n=100)
    revert(case.rest, case.mos, range(20, 50), TORSO)  # 30-frame torso dropout

    rc, summary = run_in_process(tmp_path, "dropout30", case)

    assert rc == 2
    assert summary["untouched_failing_frames"] == list(range(20, 50))
    assert len(summary["runs"]) == 1
    run = summary["runs"][0]
    assert run["untouched_frame_range"] == [20, 49]
    assert run["start_frame"] == 20
    assert run["frame_count"] >= 30
    assert run["region"] == "lower"

    picks = summary["worst_strip_frames"]
    assert len(picks) == FA.STRIP_PICK_COUNT
    ordered = sorted(picks)
    assert all(b - a >= FA.STRIP_MIN_SPACING for a, b in zip(ordered, ordered[1:]))

    strip = Image.open(summary["outputs"]["worst_strip"])
    strip.load()
    cols = 4  # Original | Mosaic | Restored | Untouched heatmap (no --before)
    assert strip.size == (cols * 312 + (cols - 1) * 4, 30 + len(picks) * (28 + 176 + 4))
    # The strip must carry real pixels, not a blank canvas.
    assert np.asarray(strip).std() > 10.0


def test_face_only_dropout_is_attributed_to_upper_region(tmp_path: Path) -> None:
    case = make_case(n=40)
    revert(case.rest, case.mos, [10, 11, 12], FACE)

    rc, summary = run_in_process(tmp_path, "face", case)

    assert rc == 2
    assert summary["untouched_failing_frames"] == [10, 11, 12]
    run = summary["runs"][0]
    assert run["region"] == "upper"
    assert run["max_upper_untouched_fraction"] > 0.9
    assert run["max_lower_untouched_fraction"] == 0.0
    assert summary["per_frame"][11]["lower_untouched_fraction"] == 0.0
    assert summary["per_frame"][11]["upper_untouched_fraction"] > 0.9


def test_region_gate_stops_large_upper_region_diluting_lower_leak(tmp_path: Path) -> None:
    case = make_case(n=40, mosaic_rects=(BIG_UPPER, SMALL_LOWER))
    revert(case.rest, case.mos, [10], SMALL_LOWER)  # small torso leak, big well-restored head

    rc, summary = run_in_process(tmp_path, "dilution", case)

    frame = summary["per_frame"][10]
    assert frame["untouched_fraction"] < FA.DEFAULT_UNTOUCHED_THRESH  # whole frame looks fine
    assert frame["lower_untouched_fraction"] > 0.9
    assert "untouched" not in frame["failures"]
    assert "lower_untouched" in frame["failures"]
    assert rc == 2
    assert summary["passed"] is False


def test_temporal_flicker_without_reversion_is_caught(tmp_path: Path) -> None:
    case = make_case(n=40)
    mask = _rect_mask(TORSO)
    for f in range(1, 40, 2):  # torso brightens every other frame and never reverts
        bright = case.rest[f].astype(np.int32)
        bright[mask] += 25
        case.rest[f] = np.clip(bright, 0, 255).astype(np.uint8)

    rc, summary = run_in_process(tmp_path, "temporal", case)

    assert rc == 2
    assert summary["untouched_failing_frames"] == []
    assert summary["temporal_failing_frames"] == list(range(1, 40))
    assert summary["passed"] is False


def test_small_degraded_region_below_floor_is_not_scored(tmp_path: Path) -> None:
    case = make_case(n=40, mosaic_rects=(TINY,))
    revert(case.rest, case.mos, [3], TINY)

    rc, summary = run_in_process(tmp_path, "floor", case)

    frame = summary["per_frame"][3]
    assert frame["degraded_px"] < FA.MIN_MASK_PIXELS
    assert frame["untouched_fraction"] is None
    assert frame["failures"] == []
    assert rc == 0


# ---------------------------------------------------------------------------
# Strips
# ---------------------------------------------------------------------------

def test_before_vs_after_strip_mode(tmp_path: Path) -> None:
    case = make_case(n=100)
    before = [frame.copy() for frame in case.rest]
    revert(before, case.mos, range(20, 50), TORSO)  # previous build leaked
    rc, summary = run_in_process(tmp_path, "beforeafter", case, before=before, extra=("--timestamps", "1.0,2.0"))

    assert rc == 0  # the judged restored clip is clean
    assert summary["passed"] is True
    frame = summary["per_frame"][30]
    assert frame["before_lower_untouched_fraction"] > 0.9  # previous build's torso leak
    assert frame["before_upper_untouched_fraction"] == 0.0
    assert 0.5 < frame["before_untouched_fraction"] < 0.9  # whole frame dilutes it with the clean face
    assert frame["untouched_fraction"] == 0.0

    worst = Image.open(summary["outputs"]["worst_strip"])
    worst.load()
    worst_cols = 5  # Original | Mosaic | Before | Restored | Untouched heatmap
    assert worst.size[0] == worst_cols * 312 + (worst_cols - 1) * 4

    ts = Image.open(summary["outputs"]["timestamps_strip"])
    ts.load()
    ts_cols = 4  # Original | Mosaic | Before | Restored
    assert ts.size == (ts_cols * 320 + (ts_cols - 1) * 4, 30 + 6 * (28 + 180 + 4))


def test_timestamp_strip_hits_exact_nominal_frames(tmp_path: Path) -> None:
    case = make_case(n=100)
    rc, summary = run_in_process(tmp_path, "stamps", case, extra=("--timestamps", "0.2083,3.0"))

    assert rc == 0
    first, second = summary["timestamps"]
    assert first["nominal_frame"] == 5
    assert [(f["tag"], f["frame"]) for f in first["frames"]] == [("t-1", 4), ("t", 5), ("t+1", 6)]
    assert second["nominal_frame"] == 72
    assert [f["frame"] for f in second["frames"]] == [71, 72, 73]

    ts = Image.open(summary["outputs"]["timestamps_strip"])
    ts.load()
    cols = 3  # Original | Mosaic | Restored
    assert ts.size == (cols * 320 + (cols - 1) * 4, 30 + 6 * (28 + 180 + 4))


def test_timestamp_beyond_end_is_clamped_with_warning(tmp_path: Path) -> None:
    case = make_case(n=40)
    rc, summary = run_in_process(tmp_path, "clamp", case, extra=("--timestamps", "99.0"))

    entry = summary["timestamps"][0]
    assert entry["nominal_frame"] == 39
    assert [f["frame"] for f in entry["frames"]] == [38, 39]
    assert any("clamped" in note for note in summary["warnings"])
    assert rc == 0


# ---------------------------------------------------------------------------
# Coverage, exit codes and CLI behaviour
# ---------------------------------------------------------------------------

def test_restored_shorter_than_original_fails_coverage(tmp_path: Path) -> None:
    case = make_case(n=40)
    rc, summary = run_in_process(tmp_path, "short", case, rest=case.rest[:30])

    assert rc == 2
    assert summary["passed"] is False
    assert summary["frames_audited"] == 30
    assert summary["coverage_failures"] and "rest has 30 frames" in summary["coverage_failures"][0]


def test_mosaic_one_frame_longer_is_audited_with_mismatch_warning(tmp_path: Path) -> None:
    case = make_case(n=40)
    mos_extra = case.mos + [case.mos[-1].copy()]
    rc = FA.main(audit_args(tmp_path, "longer", orig=case.orig, mos=mos_extra, rest=case.rest))
    summary = load_json(tmp_path, "longer")

    assert rc == 0
    assert summary["frames_audited"] == 40
    assert summary["decoded_frame_counts"] == {"orig": 40, "mos": 41, "rest": 40}
    assert any("frame count mismatch" in note for note in summary["warnings"])


def test_no_fail_exits_zero_but_json_still_reports_failure(tmp_path: Path) -> None:
    case = make_case(n=40)
    revert(case.rest, case.mos, [5, 6, 7], TORSO)
    args = audit_args(tmp_path, "nofail", orig=case.orig, mos=case.mos, rest=case.rest, extra=("--no-fail",))

    proc = run_subprocess(args)

    assert proc.returncode == 0, proc.stderr
    summary = load_json(tmp_path, "nofail")
    assert summary["passed"] is False
    assert summary["exit_code"] == 0
    assert summary["no_fail"] is True


def test_cli_exit_code_2_on_failure_and_0_on_pass(tmp_path: Path) -> None:
    flicker = make_case(n=40)
    revert(flicker.rest, flicker.mos, [5, 6, 7], TORSO)
    fail_proc = run_subprocess(audit_args(tmp_path, "cli_fail", orig=flicker.orig, mos=flicker.mos, rest=flicker.rest))
    clean = make_case(n=40)
    pass_proc = run_subprocess(audit_args(tmp_path, "cli_pass", orig=clean.orig, mos=clean.mos, rest=clean.rest))

    assert fail_proc.returncode == 2, fail_proc.stderr
    assert "RESULT: FAIL (exit 2)" in fail_proc.stdout
    assert pass_proc.returncode == 0, pass_proc.stderr
    assert "RESULT: PASS (exit 0)" in pass_proc.stdout


def test_missing_input_is_exit_3(tmp_path: Path) -> None:
    rc = FA.main(
        [
            "--original", str(tmp_path / "missing.mp4"),
            "--mosaic", str(tmp_path / "missing2.mp4"),
            "--restored", str(tmp_path / "missing3.mp4"),
            "--out-dir", str(tmp_path / "out"),
        ]
    )
    assert rc == FA.EXIT_ERROR == 3


@pytest.mark.parametrize(
    "extra",
    [
        ("--untouched-thresh", "0"),
        ("--untouched-thresh", "1.5"),
        ("--temporal-thresh", "-1"),
    ],
)
def test_bad_threshold_arguments_are_usage_errors(tmp_path: Path, extra: tuple[str, ...]) -> None:
    case = make_case(n=10)
    args = audit_args(tmp_path, "badargs", orig=case.orig, mos=case.mos, rest=case.rest, extra=extra)
    with pytest.raises(SystemExit) as excinfo:
        FA.main(args)
    assert excinfo.value.code == FA.EXIT_USAGE == 64


def test_bad_timestamp_is_reported_as_input_error(tmp_path: Path) -> None:
    case = make_case(n=10)
    args = audit_args(tmp_path, "badstamp", orig=case.orig, mos=case.mos, rest=case.rest, extra=("--timestamps", "abc"))
    assert FA.main(args) == FA.EXIT_ERROR == 3


def test_missing_required_argument_is_usage_exit_64() -> None:
    with pytest.raises(SystemExit) as excinfo:
        FA.main(["--original", "a.mp4"])
    assert excinfo.value.code == 64


def test_default_thresholds_match_spec() -> None:
    args = FA.build_parser().parse_args(
        ["--original", "a", "--mosaic", "b", "--restored", "c", "--out-dir", "d"]
    )
    assert args.untouched_thresh == 0.20
    assert FA.DEGRADED_DIFF == 15.0
    assert FA.UNTOUCHED_MOSAIC_DIFF == 5.0
    assert FA.UNTOUCHED_ORIG_DIFF == 12.0
    assert FA.MIN_MASK_PIXELS == 250
    assert FA.SPLIT_FRACTION == 0.48


# ---------------------------------------------------------------------------
# Unit-level metrics
# ---------------------------------------------------------------------------

def test_degraded_and_untouched_exact_counts_on_one_frame() -> None:
    orig = np.zeros((40, 40, 3), dtype=np.uint8)
    mos = orig.copy()
    mos[0:10, 0:30] = 100     # region A (300 px): degraded, restored == mosaic -> untouched
    mos[20:30, 0:30] = 100    # region B (300 px): degraded, restored == original -> not untouched
    rest = orig.copy()
    rest[0:10, 0:30] = 100
    degraded, untouched = FA.degraded_and_untouched(orig, mos, rest)

    assert int(degraded.sum()) == 600
    assert int(untouched.sum()) == 300
    assert FA._ratio(int(untouched.sum()), int(degraded.sum())) == 0.5


def test_ratio_respects_evaluation_floor() -> None:
    assert FA._ratio(10, 249) is None
    assert FA._ratio(125, 250) == 0.5
    assert FA._ratio(0, 1000) == 0.0


def test_largest_blob_returns_bbox_of_biggest_component() -> None:
    mask = np.zeros((30, 30), dtype=bool)
    mask[2:5, 2:5] = True      # 9 px
    mask[20:22, 10:20] = True  # 20 px, the largest
    blob = FA._largest_blob(mask)
    assert blob == {"bbox_xyxy": [10, 20, 20, 22], "px": 20}
    assert FA._largest_blob(np.zeros((4, 4), dtype=bool)) is None


def _row(frame: int, failures: list[str]) -> dict:
    return {
        "frame": frame,
        "failures": failures,
        "score": 0.9,
        "blob": None,
        "untouched_fraction": 0.9,
        "upper_untouched_fraction": None,
        "lower_untouched_fraction": 0.9,
    }


def test_group_runs_splits_on_gaps() -> None:
    rows = [_row(f, ["untouched"]) for f in (3, 4, 6, 7, 8)]
    runs = FA._group_runs(rows, FPS)
    assert [(r["start_frame"], r["end_frame"]) for r in runs] == [(3, 4), (6, 8)]
    assert runs[0]["start_s"] == round(3 / FPS, 6)


def test_timestamp_plan_neighbours_and_dedupe() -> None:
    plan, notes = FA._timestamp_plan([0.0, 5.08], FPS, 576)
    assert notes == []
    assert [f["frame"] for f in plan[0]["frames"]] == [0, 1]  # t-1 clamps to 0 and is dropped
    assert plan[1]["nominal_frame"] == 122
    assert [(f["tag"], f["frame"]) for f in plan[1]["frames"]] == [("t-1", 121), ("t", 122), ("t+1", 123)]


def test_parse_timestamps() -> None:
    assert FA._parse_timestamps("5.08, 15.5,,19.6") == [5.08, 15.5, 19.6]
    assert FA._parse_timestamps("") == []
    with pytest.raises(FA.AuditError):
        FA._parse_timestamps("abc")
    with pytest.raises(FA.AuditError):
        FA._parse_timestamps("-1")


# ---------------------------------------------------------------------------
# Structural rules (Windows and offline-only invariants)
# ---------------------------------------------------------------------------

def test_audit_module_has_no_nirmal_imports_and_is_ascii_only() -> None:
    source = AUDIT_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "nirmal" not in imported
    assert not any(name in imported for name in ("requests", "urllib", "http", "socket", "openai", "anthropic"))
    assert all(ord(ch) < 128 for ch in source), "console output and source must stay ASCII for PowerShell 5.1"


def test_audit_module_has_freeze_support_main_guard() -> None:
    source = AUDIT_FILE.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in source
    assert "multiprocessing.freeze_support()" in source
