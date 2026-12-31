"""Tests for scripts/benchmark_pipeline_perf.py (P2-F).

Covers unit math and parsing, forbidden-path rejection, schema and exit codes,
a real Windows Job Object (CPU including exited children, peak memory, kill on close),
a real nvidia-smi sampler run, and real ffmpeg libvmaf/psnr on tiny synthetic clips.
End-to-end arms are real subprocesses (a generated fake arm), not mocks. Hardware and
ffmpeg tests skip when the tool is absent.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_pipeline_perf.py"

spec = importlib.util.spec_from_file_location("benchmark_pipeline_perf", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
bpp = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bpp
spec.loader.exec_module(bpp)

FAKE_ARM_SOURCE = '''\
import argparse
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
parser.add_argument("--seconds", type=float, default=2.0)
parser.add_argument("--exit-code", type=int, default=0)
parser.add_argument("--unpaired", action="store_true")
parser.add_argument("--source-video", default="")
args = parser.parse_args()

print("NIRMAL_STAGE_START:fake_stage_a", flush=True)
t0 = time.perf_counter()
while time.perf_counter() - t0 < args.seconds / 2:
    pass
print("NIRMAL_STAGE_END:fake_stage_a frames=24", flush=True)
print("NIRMAL_STAGE_START:fake_stage_b", flush=True)
if not args.unpaired:
    print("NIRMAL_STAGE_END:fake_stage_b", flush=True)
time.sleep(args.seconds / 2)
if args.source_video:
    import shutil
    shutil.copyfile(args.source_video, args.output)
else:
    with open(args.output, "wb") as handle:
        handle.write(b"fake-restored")
sys.exit(args.exit_code)
'''

BURN_SOURCE = '''\
import subprocess
import sys
import time


def burn(seconds):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        pass


if len(sys.argv) > 1:
    burn(0.6)
else:
    burn(0.5)
    subprocess.run([sys.executable, __file__, "child"])
'''

WINDOWS_ONLY = pytest.mark.skipif(os.name != "nt", reason="Job Object and nvidia-smi are Windows/NVIDIA only")
NVSMI = shutil.which("nvidia-smi")
needs_nvsmi = pytest.mark.skipif(NVSMI is None, reason="nvidia-smi not on PATH")
FFMPEG = shutil.which(os.environ.get("NIRMAL_PROOF_FFMPEG", "ffmpeg"))
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not on PATH")


def _ffmpeg_has_filter(name: str) -> bool:
    if FFMPEG is None:
        return False
    proc = subprocess.run([FFMPEG, "-hide_banner", "-filters"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          encoding="utf-8", errors="replace")
    return any(len(line.split()) > 1 and line.split()[1] == name for line in proc.stdout.splitlines())


HAS_LIBVMAF = _ffmpeg_has_filter("libvmaf")
needs_libvmaf = pytest.mark.skipif(not HAS_LIBVMAF, reason="ffmpeg built without libvmaf")


def _sample(t: float, mem: float | None = 1000.0, util: float | None = 50.0, cpu: float | None = None,
            clock: float | None = 2000.0, throttle: str | None = "0x0000000000000000"):
    return bpp.GpuSample(t=t, arm="a", stage="s", util_gpu=util, util_mem=10.0, mem_used_mb=mem, power_w=100.0,
                         sm_clock_mhz=clock, throttle_hex=throttle, cpu_s=cpu)


def _write_script(folder: Path, name: str, source: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(source, encoding="utf-8")
    return path


def _fake_arm_command(fake_arm: Path, extra: str = "") -> str:
    return f'"{sys.executable}" "{fake_arm}" --output {{output}} --seconds 2.0 {extra}'.strip()


# ---------------------------------------------------------------------------
# Safe paths and atomic writes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("forbidden", [
    Path(r"F:\kukkiri\out"),
    REPO_ROOT / "reference" / "kukkiri" / "x",
    REPO_ROOT / "nirmal-core" / "models" / "x",
    REPO_ROOT / "models" / "x",
    Path(r"F:\sample mosaic\restored-nirmal\x"),
])
def test_forbidden_write_roots_are_refused(forbidden: Path) -> None:
    with pytest.raises(bpp.SafePathError):
        bpp.assert_writable(forbidden, label="output", roots=bpp.forbidden_write_roots())


def test_input_folder_is_refused_for_writes(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baseline_inputs"
    roots = bpp.forbidden_write_roots(extra=(baseline_dir,))
    with pytest.raises(bpp.SafePathError):
        bpp.assert_writable(baseline_dir / "run", label="output", roots=roots)


def test_safe_temp_output_is_accepted(tmp_path: Path) -> None:
    bpp.assert_writable(tmp_path / "run", label="output", roots=bpp.forbidden_write_roots())


@pytest.mark.parametrize("raw", ["https://example.com/x", r"\\server\share\x", "//server/share/x", "a\nb", ""])
def test_uri_unc_and_control_paths_are_rejected(raw: str) -> None:
    with pytest.raises(bpp.SafePathError):
        bpp.validate_local_path(raw, label="--output-dir")


def test_run_dir_is_unique_and_under_base(tmp_path: Path) -> None:
    a = bpp.new_run_dir_path(tmp_path)
    b = bpp.new_run_dir_path(tmp_path)
    assert a != b
    assert a.parent == tmp_path and a.name.startswith("pipeline_perf_")


def test_atomic_json_write_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    bpp.write_json_atomic(target, {"ok": 1, "nan": float("nan")})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": 1, "nan": None}
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]


# ---------------------------------------------------------------------------
# nvidia-smi parser and throttle decoding
# ---------------------------------------------------------------------------


def test_parse_nvsmi_line_full_row() -> None:
    row = bpp.parse_nvsmi_line("87, 35, 9123, 212.45, 2490, 0x0000000000000004")
    assert row == {"util_gpu": 87.0, "util_mem": 35.0, "mem_used_mb": 9123.0, "power_w": 212.45,
                   "sm_clock_mhz": 2490.0, "throttle_hex": "0x0000000000000004"}


def test_parse_nvsmi_line_maps_not_supported_to_none() -> None:
    row = bpp.parse_nvsmi_line("10, 5, 800, [N/A], 210, [Not Supported]")
    assert row["power_w"] is None and row["throttle_hex"] is None and row["mem_used_mb"] == 800.0


@pytest.mark.parametrize("bad", ["1, 2, 3, 4, 5", "1, 2, 3, 4, 5, 6, 7", "x, 2, 3, 4, 5, 0x0",
                                 "1, 2, 3, 4, 5, notahex"])
def test_parse_nvsmi_line_rejects_malformed_rows(bad: str) -> None:
    with pytest.raises(ValueError):
        bpp.parse_nvsmi_line(bad)


def test_decode_throttle_names_and_unknown_bits() -> None:
    assert bpp.decode_throttle("0x0000000000000005") == ["gpu_idle", "sw_power_cap"]
    assert "unknown_0x800" in bpp.decode_throttle("0x800")


# ---------------------------------------------------------------------------
# Marker parsing, stage pairing, arm specs
# ---------------------------------------------------------------------------


def test_marker_parsing_with_and_without_frames() -> None:
    assert bpp.parse_marker("NIRMAL_STAGE_START:unified_ltx") == ("START", "unified_ltx", None)
    assert bpp.parse_marker("NIRMAL_STAGE_END:verified_mux frames=577") == ("END", "verified_mux", 577)
    assert bpp.parse_marker("some ordinary log line") is None


def test_pair_stages_reports_unpaired_markers() -> None:
    events = [
        {"kind": "START", "stage": "a", "frames": None, "t": 1.0, "cpu_s": 0.0},
        {"kind": "END", "stage": "a", "frames": 10, "t": 3.0, "cpu_s": 2.0},
        {"kind": "START", "stage": "b", "frames": None, "t": 3.5, "cpu_s": 2.0},
        {"kind": "END", "stage": "c", "frames": None, "t": 4.0, "cpu_s": 2.0},
    ]
    stages, problems = bpp.pair_stages(events)
    assert [s["name"] for s in stages] == ["a"]
    assert stages[0]["frames"] == 10 and stages[0]["t_end"] - stages[0]["t_start"] == 2.0
    assert "END without START: c" in problems and "START without END: b" in problems


@pytest.mark.parametrize("specs", [["no-equals"], ["a=cmd", "a=other"], ["bad name=cmd"], ["x="]])
def test_arm_specs_reject_bad_input(specs: list[str]) -> None:
    with pytest.raises(bpp.UsageError):
        bpp.parse_arm_specs(specs)


def test_arm_argv_keeps_windows_backslashes_and_quoted_paths() -> None:
    argv = bpp.build_arm_argv(r'"C:\Program Files\py\python.exe" run.py --in {mosaic} --out {output}',
                              {"mosaic": r"F:\sample mosaic\First video mosaic revised.mp4",
                               "output": r"C:\run\arm.restored.mp4"})
    assert argv[0] == r"C:\Program Files\py\python.exe"
    assert argv[3] == r"F:\sample mosaic\First video mosaic revised.mp4"
    assert argv[5] == r"C:\run\arm.restored.mp4"


# ---------------------------------------------------------------------------
# Window statistics, percentiles, VRAM cap and CPU math
# ---------------------------------------------------------------------------


def test_percentile_linear_interpolation() -> None:
    assert bpp.percentile([10, 20, 30, 40], 50) == 25.0
    assert bpp.percentile([10, 20, 30, 40], 90) == pytest.approx(37.0)
    assert bpp.percentile([], 50) is None


def test_window_stats_utilisation_vram_and_cpu_math() -> None:
    samples = [
        _sample(0.0, mem=1000.0, util=60.0, cpu=0.0),
        _sample(0.1, mem=3000.0, util=80.0, cpu=0.5),
        _sample(0.2, mem=2500.0, util=90.0, cpu=1.0),
        _sample(0.3, mem=2000.0, util=40.0, cpu=1.0, throttle="0x0000000000000008"),
        _sample(0.4, mem=900.0, util=None, cpu=1.0),
    ]
    stats = bpp.window_stats(samples, 0.0, 0.4, idle_vram_mb=500.0, cpu_s=1.0, elapsed_s=2.0, ncpu=8)
    assert stats["gpu_util_mean_pct"] == pytest.approx((60 + 80 + 90 + 40) / 4)
    assert stats["gpu_pct_time_above_70"] == pytest.approx(50.0)  # 80 and 90 of 4 valid samples
    assert stats["peak_vram_mb"] == 3000.0
    assert stats["peak_vram_delta_mb"] == 2500.0
    assert stats["rtx3060_simulated_cap_pass"] is True
    assert stats["cap_mode"] == "simulated_cap"
    assert stats["cpu_pct_of_one_core"] == pytest.approx(50.0)
    assert stats["cpu_pct_of_total"] == pytest.approx(6.25)
    assert stats["throttle_reasons"] == ["hw_slowdown"]
    assert stats["vram_after_release_mb"] == 900.0


def test_vram_cap_boundary_and_failure() -> None:
    at_cap = [_sample(0.0, mem=5500.0), _sample(0.1, mem=6000.0)]
    stats = bpp.window_stats(at_cap, 0.0, 0.1, idle_vram_mb=500.0, cpu_s=None, elapsed_s=0.1, ncpu=4)
    assert stats["peak_vram_delta_mb"] == 5500.0
    assert stats["rtx3060_simulated_cap_pass"] is True
    over = [_sample(0.0, mem=6001.0)]
    stats = bpp.window_stats(over, 0.0, 0.0, idle_vram_mb=500.0, cpu_s=None, elapsed_s=1.0, ncpu=4)
    assert stats["rtx3060_simulated_cap_pass"] is False


def test_idle_vram_is_median_of_idle_window() -> None:
    samples = [_sample(0.0, mem=500.0), _sample(0.1, mem=700.0), _sample(0.2, mem=600.0), _sample(9.0, mem=9999.0)]
    assert bpp.idle_vram_from(samples, 0.0, 0.2) == 600.0


# ---------------------------------------------------------------------------
# Before/After speedup and 50k projection math, baseline adapter
# ---------------------------------------------------------------------------


def test_50k_projection_math_matches_hand_calculation() -> None:
    # 2160.86 s for 577 frames -> 3.7450 s/frame -> 50k frames = 187,250 s = 52.01 h
    assert bpp.project_50k_hours(2160.86, 577) == pytest.approx(2160.86 / 577 * 50000 / 3600)
    assert bpp.project_50k_hours(2160.86, 577) == pytest.approx(52.0, abs=0.02)
    assert bpp.project_50k_hours(None, 577) is None
    assert bpp.project_50k_hours(100.0, 0) is None


def test_compare_runs_speedup_saved_and_labelled_projection() -> None:
    base = {"name": "baseline", "wall_time_s": 2160.86, "frames": 577,
            "stages": [{"name": "unified_ltx_subject", "elapsed_s": 929.77}]}
    after = {"name": "after", "wall_time_s": 540.0, "frames": 577,
             "stages": [{"name": "unified_ltx_subject", "elapsed_s": 232.5}]}
    cmp_ = bpp.compare_runs(base, after)
    assert cmp_["speedup_x"] == pytest.approx(2160.86 / 540.0)
    assert cmp_["wall_time_saved_s"] == pytest.approx(2160.86 - 540.0)
    assert cmp_["stages"][0]["speedup_x"] == pytest.approx(929.77 / 232.5)
    proj = cmp_["projected_50k_restored_hours"]
    assert proj["label"] == "linear_projection" and proj["assumptions"]
    assert proj["after"] == pytest.approx(540.0 / 577 * 50000 / 3600)


def test_load_baseline_json_adapts_video1_v2_shape(tmp_path: Path) -> None:
    payload = {
        "input": r"F:\sample mosaic\First video mosaic revised.mp4",
        "frame_count": 577,
        "scan_elapsed_s": 347.02,
        "restore_elapsed_s": 1813.84,
        "peak_vram_mb": 11428.0,
        "stages": [
            {"name": "unified_ltx_subject", "elapsed_seconds": 929.77, "fps": 0.62, "peak_vram_bytes": 0,
             "frames_processed": 577},
            {"name": "verified_mux", "elapsed_seconds": 6.37, "fps": 90.5, "peak_vram_bytes": 20971520,
             "frames_processed": 577},
        ],
    }
    path = tmp_path / "video1_v2_run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    base = bpp.load_baseline_json(path)
    assert base["wall_time_s"] == pytest.approx(347.02 + 1813.84)
    assert base["frames"] == 577
    assert base["input_basename"] == "First video mosaic revised.mp4"
    assert base["stages"][1]["peak_vram_mb_self_reported"] == pytest.approx(20.0)
    assert base["telemetry_available"] is False


def test_load_baseline_json_rejects_unreadable_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(bpp.UsageError):
        bpp.load_baseline_json(bad)


# ---------------------------------------------------------------------------
# Gates and exit codes (schema-level and CLI-level)
# ---------------------------------------------------------------------------


def _arm(name: str = "after", *, exit_code: int = 0, cap: bool = True, paired: bool = True,
         orphans: int = 0, quality: dict | None = None, events: int = 2, output_ok: bool = True) -> dict:
    arm = {"name": name, "exit_code": exit_code, "orphan_processes_at_exit": orphans,
           "markers": {"paired": paired, "problems": [] if paired else ["START without END: x"],
                       "event_count": events},
           "output": {"exists": output_ok, "frames": 24 if output_ok else None},
           "telemetry": {"rtx3060_simulated_cap_pass": cap, "peak_vram_delta_mb": 4000.0}}
    if quality is not None:
        arm["quality"] = quality
    return arm


def test_gates_pass_when_all_clean() -> None:
    assert all(g["pass"] for g in bpp.evaluate_gates([_arm()], None))


@pytest.mark.parametrize("arm", [_arm(exit_code=1), _arm(paired=False), _arm(orphans=2), _arm(cap=False)])
def test_any_failed_arm_gate_fails_the_run(arm: dict) -> None:
    assert not all(g["pass"] for g in bpp.evaluate_gates([arm], None))


def test_quality_gates_fail_on_vmaf_none_and_frame_mismatch() -> None:
    quality = {"gates": {"restored_frames_equal_mosaic": False, "vmaf_not_none": False, "face_gate_pass": True}}
    failed = [g["name"] for g in bpp.evaluate_gates([_arm(quality=quality)], None) if not g["pass"]]
    assert failed == ["restored_frames_equal_mosaic", "vmaf_not_none"]


def test_baseline_input_mismatch_fails_gate() -> None:
    gates = bpp.evaluate_gates([_arm()], {"pass": False, "baseline_input": "a.mp4", "mosaic_input": "b.mp4"})
    assert any(g["name"] == "baseline_input_matches_mosaic" and not g["pass"] for g in gates)


def test_main_usage_error_exit_2_for_forbidden_output_dir() -> None:
    assert bpp.main(["--arm", "after=python x.py", "--output-dir", r"F:\sample mosaic\out"]) == 2


def test_main_usage_error_exit_2_without_arms_or_baseline() -> None:
    assert bpp.main([]) == 2


def test_main_usage_error_exit_2_quality_without_inputs() -> None:
    assert bpp.main(["--arm", "a=python x.py", "--run-quality-gates"]) == 2


def test_main_harness_error_exit_1(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_args: object) -> dict:
        raise bpp.HarnessError("simulated sensor failure")

    monkeypatch.setattr(bpp, "run_benchmark", boom)
    assert bpp.main(["--arm", "a=python x.py"]) == 1


def test_main_gates_failed_exit_3(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_args: object) -> dict:
        return {"exit_code": bpp.EXIT_GATES_FAILED, "verdict": "FAIL",
                "gates": [{"name": "rtx3060_simulated_cap", "scope": "a", "pass": False}], "report_paths": {}}

    monkeypatch.setattr(bpp, "run_benchmark", fail)
    assert bpp.main(["--arm", "a=python x.py"]) == 3


def test_main_pass_exit_0(monkeypatch: pytest.MonkeyPatch) -> None:
    def ok(_args: object) -> dict:
        return {"exit_code": bpp.EXIT_PASS, "verdict": "PASS", "gates": [], "report_paths": {}}

    monkeypatch.setattr(bpp, "run_benchmark", ok)
    assert bpp.main(["--arm", "a=python x.py"]) == 0


# ---------------------------------------------------------------------------
# Real Windows Job Object accounting
# ---------------------------------------------------------------------------


@WINDOWS_ONLY
def test_job_object_cpu_includes_exited_children_and_reports_peak_memory(tmp_path: Path) -> None:
    burn = _write_script(tmp_path, "burn.py", BURN_SOURCE)
    job = bpp.JobObject()
    try:
        proc = subprocess.Popen([sys.executable, str(burn)])
        job.assign_pid(proc.pid)
        assert proc.wait(timeout=60) == 0
        cpu = job.cpu_seconds()
        # Parent burns 0.5 s, then a grandchild burns 0.6 s and exits before the parent. Both must count.
        assert cpu >= 0.9, f"job CPU {cpu:.3f}s should include the exited grandchild"
        assert job.peak_memory_bytes() > 0
        assert job.active_process_count() == 0
    finally:
        job.close()


@WINDOWS_ONLY
def test_job_object_close_kills_remaining_process_tree() -> None:
    job = bpp.JobObject()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    job.assign_pid(proc.pid)
    assert job.active_process_count() == 1
    job.close()
    deadline = time.monotonic() + 15
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.poll() is not None, "KILL_ON_JOB_CLOSE must terminate the process"


@WINDOWS_ONLY
def test_job_object_close_is_idempotent() -> None:
    job = bpp.JobObject()
    job.close()
    job.close()


# ---------------------------------------------------------------------------
# Real nvidia-smi sampler smoke test
# ---------------------------------------------------------------------------


@WINDOWS_ONLY
@needs_nvsmi
def test_live_nvidia_smi_sampler_records_measured_rate_and_vram() -> None:
    sampler = bpp.TelemetrySampler(bpp.sampler_command(NVSMI))
    sampler.start()
    try:
        time.sleep(1.6)
    finally:
        summary = sampler.stop()
    samples = sampler.samples()
    assert len(samples) >= 5, f"expected several 10 Hz rows in 1.6 s, got {len(samples)}: {summary}"
    assert summary["effective_hz"] is not None and summary["effective_hz"] > 0
    assert summary["max_gap_ms"] is not None
    assert summary["nvml_window_caveat"] == bpp.NVML_WINDOW_CAVEAT
    assert all(s.mem_used_mb is not None and s.mem_used_mb >= 0 for s in samples)
    assert summary["parse_errors"] == 0


@WINDOWS_ONLY
@needs_nvsmi
def test_live_gpu_identity_query() -> None:
    gpu = bpp.query_gpu_identity()
    assert gpu.get("name"), gpu
    assert gpu["memory_total_mb"] > 0


# ---------------------------------------------------------------------------
# End to end with real subprocess arms, real sampler and real Job Object
# ---------------------------------------------------------------------------


@WINDOWS_ONLY
@needs_nvsmi
@needs_ffmpeg
def test_end_to_end_live_arm_pass_writes_atomic_outputs(tmp_path: Path) -> None:
    fake = _write_script(tmp_path / "arms", "fake_arm.py", FAKE_ARM_SOURCE)
    clip = tmp_path / "arms" / "restored_source.mp4"
    _make_clip(clip, 12)
    arm_cmd = _fake_arm_command(fake, f'--source-video "{clip}"')
    code = bpp.main(["--arm", f"after={arm_cmd}", "--output-dir", str(tmp_path / "out"),
                     "--idle-seconds", "1.0", "--settle-s", "0.0", "--label", "unit-e2e"])
    assert code == bpp.EXIT_PASS
    run_dirs = list((tmp_path / "out").iterdir())
    assert len(run_dirs) == 1
    run = run_dirs[0]
    report = json.loads((run / "pipeline_perf.json").read_text(encoding="utf-8"))
    assert report["schema"] == "nirmal.pipeline_perf_benchmark/1"
    assert report["verdict"] == "PASS" and report["exit_code"] == 0
    arm = report["arms"][0]
    assert arm["name"] == "after" and arm["exit_code"] == 0
    assert [s["name"] for s in arm["stages"]] == ["fake_stage_a", "fake_stage_b"]
    assert arm["stages"][0]["frames"] == 24 and arm["stages"][0]["fps"] > 0
    assert arm["stages"][0]["sample_count"] >= 1
    assert arm["telemetry"]["rtx3060_simulated_cap_pass"] is True
    assert arm["telemetry"]["cap_mode"] == "simulated_cap"
    assert arm["output"]["exists"] is True and arm["output"]["frames"] == 12
    assert arm["output"]["probe_error"] is None
    assert report["sampler"]["effective_hz"] is not None
    with gzip.open(run / "telemetry_10hz.csv.gz", "rt", encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    assert header[:3] == ["t_s", "arm", "stage"]
    assert (run / "pipeline_perf.md").read_text(encoding="utf-8").count("## Before vs After") == 1
    assert not list(run.rglob("*.tmp"))


@WINDOWS_ONLY
@needs_nvsmi
def test_end_to_end_failing_arm_exit_3(tmp_path: Path) -> None:
    fake = _write_script(tmp_path / "arms", "fake_arm.py", FAKE_ARM_SOURCE)
    code = bpp.main(["--arm", f"bad={_fake_arm_command(fake, '--exit-code 3')}",
                     "--output-dir", str(tmp_path / "out"), "--idle-seconds", "0.5"])
    assert code == bpp.EXIT_GATES_FAILED == 3


@WINDOWS_ONLY
@needs_nvsmi
def test_end_to_end_unpaired_markers_exit_3(tmp_path: Path) -> None:
    fake = _write_script(tmp_path / "arms", "fake_arm.py", FAKE_ARM_SOURCE)
    code = bpp.main(["--arm", f"unpaired={_fake_arm_command(fake, '--unpaired')}",
                     "--output-dir", str(tmp_path / "out"), "--idle-seconds", "0.5"])
    assert code == bpp.EXIT_GATES_FAILED


@WINDOWS_ONLY
@needs_nvsmi
@needs_ffmpeg
def test_end_to_end_before_after_with_baseline_json(tmp_path: Path) -> None:
    fake = _write_script(tmp_path / "arms", "fake_arm.py", FAKE_ARM_SOURCE)
    clip = tmp_path / "arms" / "restored_source.mp4"
    _make_clip(clip, 12)
    baseline = _write_script(tmp_path / "inputs", "video1_v2_run.json", json.dumps({
        "input": "fake_mosaic.mp4", "frame_count": 24, "scan_elapsed_s": 1.0, "restore_elapsed_s": 3.0,
        "stages": [{"name": "fake_stage_a", "elapsed_seconds": 3.0, "fps": 8.0, "peak_vram_bytes": 0,
                    "frames_processed": 24}]}))
    arm_cmd = _fake_arm_command(fake, f'--source-video "{clip}"')
    code = bpp.main(["--baseline-json", str(baseline), "--arm", f"after={arm_cmd}",
                     "--output-dir", str(tmp_path / "out"), "--idle-seconds", "0.5", "--settle-s", "0.0"])
    assert code == bpp.EXIT_PASS
    report = json.loads(next((tmp_path / "out").rglob("pipeline_perf.json")).read_text(encoding="utf-8"))
    cmp_ = report["comparisons"][0]
    assert cmp_["baseline"] == "baseline_json" and cmp_["after"] == "after"
    assert cmp_["baseline_wall_time_s"] == pytest.approx(4.0)
    assert cmp_["speedup_x"] == pytest.approx(4.0 / cmp_["after_wall_time_s"])


@WINDOWS_ONLY
def test_end_to_end_rejects_output_inside_baseline_folder(tmp_path: Path) -> None:
    baseline = _write_script(tmp_path / "inputs", "video1_v2_run.json", json.dumps({"stages": []}))
    code = bpp.main(["--baseline-json", str(baseline), "--baseline-only",
                     "--output-dir", str(tmp_path / "inputs" / "out")])
    assert code == bpp.EXIT_USAGE


# ---------------------------------------------------------------------------
# Quality coupling with real ffmpeg on tiny synthetic clips
# ---------------------------------------------------------------------------


def _make_clip(path: Path, frames: int) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=64x64:rate=24", "-frames:v", str(frames), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], check=True)


@needs_ffmpeg
def test_probe_counts_decoded_frames(tmp_path: Path) -> None:
    clip = tmp_path / "c.mp4"
    _make_clip(clip, 12)
    assert bpp.probe_video(clip)["frames"] == 12


@needs_ffmpeg
@needs_libvmaf
def test_vmaf_identical_clips_score_high(tmp_path: Path) -> None:
    ref = tmp_path / "ref.mp4"
    _make_clip(ref, 12)
    vmaf = bpp.compute_vmaf(ref, ref, 12, tmp_path, threads=2)
    assert vmaf["error"] is None and vmaf["mean"] is not None and vmaf["mean"] > 90
    assert vmaf["frames"] == 12


@needs_ffmpeg
def test_vmaf_missing_distorted_file_yields_none_not_exception(tmp_path: Path) -> None:
    ref = tmp_path / "ref.mp4"
    _make_clip(ref, 12)
    vmaf = bpp.compute_vmaf(tmp_path / "missing.mp4", ref, 12, tmp_path, threads=1)
    assert vmaf["mean"] is None and vmaf["error"]


def test_psnr_stats_parsing_counts_infinite_identical_frames() -> None:
    text = "n:1 mse_avg:0.00 psnr_avg:inf\nn:2 mse_avg:4.0 psnr_avg:42.0\nn:3 mse_avg:1.0 psnr_avg:48.0\n"
    stats = bpp.parse_psnr_stats(text)
    assert stats["psnr_avg_mean"] == pytest.approx(45.0)
    assert stats["inf_frames"] == 1 and stats["frames"] == 3


def test_face_gate_cli_is_importable_as_module_from_repo_root() -> None:
    # face_gate uses package-relative imports; running it as a bare script fails. This checks the real CLI.
    proc = subprocess.run([sys.executable, "-m", bpp.FACE_GATE_MODULE, "--help"], cwd=str(REPO_ROOT),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                          timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "--original" in proc.stdout and "--seams" in proc.stdout


def test_face_gate_argv_passes_empty_seams_and_optional_models(tmp_path: Path) -> None:
    argv = bpp.build_face_gate_argv(tmp_path / "o.mp4", tmp_path / "m.mp4", tmp_path / "r.mp4", tmp_path / "fg",
                                    yunet="y.onnx", embedder="e.onnx", python="py")
    assert argv[0] == "py" and argv[1:3] == ["-m", bpp.FACE_GATE_MODULE]
    assert argv[argv.index("--seams") + 1] == ""
    assert argv[argv.index("--yunet") + 1] == "y.onnx" and argv[argv.index("--embedder") + 1] == "e.onnx"


@needs_ffmpeg
@needs_libvmaf
def test_quality_frame_mismatch_fails_even_when_vmaf_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gt = tmp_path / "gt.mp4"
    mos = tmp_path / "mos.mp4"
    restored = tmp_path / "restored.mp4"
    _make_clip(gt, 12)
    _make_clip(mos, 13)
    _make_clip(restored, 12)
    monkeypatch.setattr(bpp, "run_face_gate", lambda argv, out_dir: {"pass": True, "exit_code": 0})
    result = bpp.run_quality(output=restored, ground_truth=gt, mosaic=mos, qdir=tmp_path / "q", yunet=None,
                             embedder=None, vmaf_threads=2)
    assert result["common_frames"] == 12 and result["offset"] == 0
    assert result["gates"]["restored_frames_equal_mosaic"] is False
    assert result["gates"]["vmaf_not_none"] is True
    assert result["pass"] is False


# ---------------------------------------------------------------------------
# R2 hardening: vacuous-pass guards (#5), GPU index (#6), nested stages and
# timeout reaping (#11), baseline match and frame-count guard (#12), VFR trim
# and post-release VRAM settle (#13). Each fix has a test that fails without it.
# ---------------------------------------------------------------------------


def _write_dummy(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _fake_probe(path: Path) -> dict:
    return {"path": str(path), "frames": 12, "width": 64, "height": 64, "pix_fmt": "yuv420p",
            "color": {"color_space": None, "color_primaries": None, "color_transfer": None, "color_range": None}}


NO_MARKER_SOURCE = '''\
import shutil
import sys
import time

time.sleep(1.0)  # long enough that the 10 Hz sampler records rows inside the arm's window
shutil.copyfile(sys.argv[1], sys.argv[2])
'''


# R2 #5: zero live arms need --baseline-only; a baseline-only run is never PASS.

def test_baseline_json_without_arms_is_usage_error_exit_2(tmp_path: Path) -> None:
    baseline = _write_script(tmp_path / "inputs", "run.json", json.dumps({"stages": []}))
    assert bpp.main(["--baseline-json", str(baseline)]) == bpp.EXIT_USAGE


def test_baseline_only_prepares_without_arms_and_refuses_arms(tmp_path: Path) -> None:
    baseline = _write_script(tmp_path / "inputs", "run.json", json.dumps({"stages": []}))
    parser = bpp.build_parser()
    prep = bpp.prepare(parser.parse_args(["--baseline-json", str(baseline), "--baseline-only",
                                          "--output-dir", str(tmp_path / "out")]))
    assert prep["arms"] == [] and prep["inputs"]["baseline_json"] is not None
    with pytest.raises(bpp.UsageError):
        bpp.prepare(parser.parse_args(["--baseline-json", str(baseline), "--baseline-only", "--arm", "a=python"]))
    with pytest.raises(bpp.UsageError):
        bpp.prepare(parser.parse_args(["--baseline-only"]))


def test_verdict_is_never_pass_for_a_baseline_only_run() -> None:
    assert bpp.verdict_for(passed=True, baseline_only=True) == "BASELINE_ONLY"
    assert bpp.verdict_for(passed=True, baseline_only=False) == "PASS"
    assert bpp.verdict_for(passed=False, baseline_only=True) == "FAIL"
    assert bpp.verdict_for(passed=False, baseline_only=False) == "FAIL"


def test_zero_stage_markers_fail_unless_explicitly_allowed() -> None:
    gates = bpp.evaluate_gates([_arm(events=0)], None)
    assert [g["pass"] for g in gates if g["name"] == "stage_markers_paired"] == [False]
    gates = bpp.evaluate_gates([_arm(events=0)], None, allow_no_stage_markers=True)
    assert [g["pass"] for g in gates if g["name"] == "stage_markers_paired"] == [True]


def test_allow_no_stage_markers_flag_defaults_off() -> None:
    parser = bpp.build_parser()
    assert parser.parse_args(["--arm", "a=python"]).allow_no_stage_markers is False
    assert parser.parse_args(["--arm", "a=python", "--allow-no-stage-markers"]).allow_no_stage_markers is True


def test_restored_output_must_exist_and_probe_as_a_gate() -> None:
    gates = bpp.evaluate_gates([_arm(output_ok=False)], None)
    assert any(g["name"] == "restored_output_valid" and not g["pass"] for g in gates)
    gates = bpp.evaluate_gates([_arm(output_ok=True)], None)
    assert any(g["name"] == "restored_output_valid" and g["pass"] for g in gates)


def test_mosaic_frames_are_never_credited_to_a_live_arm() -> None:
    arm = {"name": "after", "frames": None, "frames_source": None}
    bpp.reconcile_arm_frames(arm, {"exists": False, "frames": None})
    assert arm["frames"] is None and arm["frames_source"] is None


def test_frames_come_from_markers_first_then_decoded_output() -> None:
    arm = {"name": "after", "frames": None, "frames_source": None}
    bpp.reconcile_arm_frames(arm, {"exists": True, "frames": 12})
    assert arm["frames"] == 12 and "output" in arm["frames_source"]
    arm = {"name": "after", "frames": 24, "frames_source": "markers"}
    bpp.reconcile_arm_frames(arm, {"exists": True, "frames": 12})
    assert arm["frames"] == 24 and arm["frames_source"] == "markers"


@needs_ffmpeg
def test_describe_output_marks_missing_and_undecodable_files(tmp_path: Path) -> None:
    missing = bpp.describe_output(tmp_path / "nope.mp4")
    assert missing["exists"] is False and missing["frames"] is None
    junk = _write_dummy(tmp_path / "junk.mp4", b"fake-restored")
    info = bpp.describe_output(junk)
    assert info["exists"] is True and info["frames"] is None and info["probe_error"]


def test_vmaf_floor_default_and_range_validation() -> None:
    parser = bpp.build_parser()
    assert parser.parse_args(["--arm", "a=python"]).min_vmaf == 50.0
    with pytest.raises(bpp.UsageError):
        bpp.prepare(parser.parse_args(["--arm", "a=python", "--min-vmaf", "150"]))


def _patch_quality(monkeypatch: pytest.MonkeyPatch, mean: float | None) -> None:
    monkeypatch.setattr(bpp, "probe_video", _fake_probe)
    monkeypatch.setattr(bpp, "compute_vmaf", lambda *a, **k: {"mean": mean, "frames": 12, "error": None})
    monkeypatch.setattr(bpp, "compute_psnr", lambda *a, **k: {"psnr_avg_mean": 40.0, "inf_frames": 0,
                                                             "frames": 12, "error": None})
    monkeypatch.setattr(bpp, "run_face_gate", lambda argv, out_dir: {"pass": True, "exit_code": 0})


# R2 #5: a real VMAF floor. A 0.0 mean is a real (failing) score, not a pass.
@pytest.mark.parametrize("mean, expect_pass", [(0.0, False), (49.9, False), (50.0, True), (95.0, True)])
def test_vmaf_floor_gate_rejects_zero_and_low_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     mean: float, expect_pass: bool) -> None:
    _patch_quality(monkeypatch, mean)
    gt = _write_dummy(tmp_path / "in" / "gt.mp4")
    mos = _write_dummy(tmp_path / "in" / "mos.mp4")
    res = _write_dummy(tmp_path / "run" / "after.restored.mp4")
    result = bpp.run_quality(output=res, ground_truth=gt, mosaic=mos, qdir=tmp_path / "q", yunet=None,
                             embedder=None, vmaf_threads=1, min_vmaf=50.0)
    assert result["gates"]["vmaf_not_none"] is True  # the old gate was satisfied by 0.0
    assert result["gates"]["vmaf_mean_at_least_min"] is expect_pass
    assert result["pass"] is expect_pass
    assert result["min_vmaf"] == 50.0


# R2 #6: nvidia-smi is pinned to one GPU index in both call sites.

def test_sampler_command_pins_gpu_index() -> None:
    assert bpp.sampler_command("nvidia-smi")[1:3] == ["-i", "0"]
    cmd = bpp.sampler_command("nvidia-smi", gpu_index=2)
    assert cmd[1:3] == ["-i", "2"] and cmd[3].startswith("--query-gpu=")


def test_query_gpu_identity_passes_dash_i_index(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[str]] = {}

    def fake_run(argv, **kwargs):  # noqa: ANN001 - subprocess.run stand-in
        seen["argv"] = list(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="NVIDIA GeForce RTX 4070, 12282, 555.85\n", stderr="")

    monkeypatch.setattr(bpp, "find_nvidia_smi", lambda: "nvidia-smi")
    monkeypatch.setattr(bpp.subprocess, "run", fake_run)
    gpu = bpp.query_gpu_identity(gpu_index=1)
    assert seen["argv"][1:3] == ["-i", "1"]
    assert gpu == {"name": "NVIDIA GeForce RTX 4070", "memory_total_mb": 12282.0, "driver_version": "555.85",
                   "index": 1}


def test_query_gpu_identity_guards_short_rows_and_na_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bpp, "find_nvidia_smi", lambda: "nvidia-smi")

    def query(stdout: str) -> dict:
        monkeypatch.setattr(bpp.subprocess, "run",
                            lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr=""))
        return bpp.query_gpu_identity()

    short = query("NVIDIA GeForce RTX 4070\n")
    assert short["name"] is None and "unexpected" in short["error"]
    na_memory = query("RTX 4070, [N/A], 555.85\n")
    assert na_memory["name"] == "RTX 4070" and na_memory["memory_total_mb"] is None
    na_name = query("[N/A], 12282, 555.85\n")
    assert na_name["name"] is None and na_name["memory_total_mb"] == 12282.0
    bad_number = query("RTX 4070, lots, 555.85\n")
    assert bad_number["name"] is None and bad_number["error"]


def test_gpu_index_must_be_non_negative() -> None:
    with pytest.raises(bpp.UsageError):
        bpp.prepare(bpp.build_parser().parse_args(["--arm", "a=python", "--gpu-index", "-1"]))
    assert bpp.build_parser().parse_args(["--arm", "a=python"]).gpu_index == 0


# R2 #11: nested stage markers restore the enclosing stage instead of clearing it.

def test_nested_stage_markers_restore_enclosing_stage() -> None:
    stack: list[str] = []
    labels = [bpp.apply_stage_marker(stack, kind, name) for kind, name in
              [("START", "outer"), ("START", "inner"), ("END", "inner"), ("END", "outer")]]
    assert labels == ["outer", "inner", "outer", ""]


def test_stage_end_without_matching_start_leaves_label_alone() -> None:
    stack = ["outer"]
    assert bpp.apply_stage_marker(stack, "END", "ghost") == "outer"
    assert stack == ["outer"]


@WINDOWS_ONLY
def test_run_arm_timeout_raises_harness_error_and_reaps_tree(tmp_path: Path) -> None:
    fake = _write_script(tmp_path / "arms", "fake_arm.py", FAKE_ARM_SOURCE)
    sampler = bpp.TelemetrySampler(["nvidia-smi"])
    started = time.monotonic()
    with pytest.raises(bpp.HarnessError, match="exceeded timeout"):
        bpp.run_arm(name="slow", template=_fake_arm_command(fake, "--seconds 60"),
                    placeholders={"output": str(tmp_path / "slow.restored.mp4")}, sampler=sampler,
                    arm_dir=tmp_path / "slow", timeout_s=1.0, settle_s=0.0)
    assert time.monotonic() - started < 30


# R2 #12: baseline must match the mosaic by name, and by size/SHA when recorded.

def test_baseline_input_match_checks_name_size_and_sha_when_recorded(tmp_path: Path) -> None:
    mosaic = _write_dummy(tmp_path / "in" / "First video mosaic revised.mp4", b"abcdef")
    sha = bpp.sha256_file(mosaic)
    name = mosaic.name
    ok = bpp.baseline_input_matches_mosaic({"input_basename": name, "input_size_bytes": 6, "input_sha256": sha},
                                           mosaic)
    assert ok["pass"] is True and ok["size_sha_checked"] is True
    assert bpp.baseline_input_matches_mosaic({"input_basename": "other.mp4"}, mosaic)["pass"] is False
    assert bpp.baseline_input_matches_mosaic({"input_basename": name, "input_size_bytes": 7}, mosaic)["pass"] is False
    assert bpp.baseline_input_matches_mosaic({"input_basename": name, "input_sha256": "0" * 64},
                                             mosaic)["pass"] is False
    name_only = bpp.baseline_input_matches_mosaic({"input_basename": name}, mosaic)
    assert name_only["pass"] is True and name_only["size_sha_checked"] is False


def test_load_baseline_json_keeps_recorded_input_size_and_sha(tmp_path: Path) -> None:
    path = _write_script(tmp_path, "run.json", json.dumps({
        "input": "m.mp4", "input_size_bytes": 6, "input_sha256": "ab" * 32, "stages": []}))
    base = bpp.load_baseline_json(path)
    assert base["input_size_bytes"] == 6 and base["input_sha256"] == "ab" * 32


def test_compare_runs_frame_mismatch_nulls_speedup_and_reports_fps_ratio() -> None:
    base = {"name": "baseline", "wall_time_s": 2160.0, "frames": 577, "stages": []}
    after = {"name": "after", "wall_time_s": 540.0, "frames": 576, "stages": []}
    cmp_ = bpp.compare_runs(base, after)
    assert cmp_["speedup_x"] is None
    assert cmp_["frame_count_mismatch"] is True
    assert cmp_["fps_ratio"] == pytest.approx((576 / 540.0) / (577 / 2160.0))


def test_compare_runs_matching_frames_keep_speedup() -> None:
    base = {"name": "baseline", "wall_time_s": 2160.0, "frames": 577, "stages": []}
    after = {"name": "after", "wall_time_s": 540.0, "frames": 577, "stages": []}
    cmp_ = bpp.compare_runs(base, after)
    assert cmp_["speedup_x"] == pytest.approx(4.0)
    assert cmp_["frame_count_mismatch"] is False
    assert cmp_["fps_ratio"] == pytest.approx(cmp_["speedup_x"])


# R2 #13: VFR-safe trim and a settled post-release VRAM sample.

def test_lossless_trim_uses_passthrough_fps_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[str]] = {}

    def fake_run(argv, **kwargs):  # noqa: ANN001 - _run stand-in
        seen["argv"] = list(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(bpp, "_run", fake_run)
    monkeypatch.setattr(bpp, "probe_video", lambda p: {"frames": 12})
    dst = tmp_path / "trim.mp4"
    result = bpp._lossless_trim(tmp_path / "src.mp4", dst, 12, {"pix_fmt": "yuv420p", "color": {}})
    argv = seen["argv"]
    assert argv[argv.index("-fps_mode") + 1] == "passthrough"
    assert argv.index("-fps_mode") < argv.index(str(dst))
    assert result["frames"] == 12


def test_post_release_vram_uses_settled_sample_when_given() -> None:
    samples = [_sample(0.1, mem=5000.0), _sample(0.3, mem=4000.0), _sample(0.6, mem=800.0)]
    at_exit = bpp.window_stats(samples, 0.0, 0.2, idle_vram_mb=500.0, cpu_s=None, elapsed_s=0.2, ncpu=4)
    assert at_exit["vram_after_release_mb"] == 4000.0
    settled = bpp.window_stats(samples, 0.0, 0.2, idle_vram_mb=500.0, cpu_s=None, elapsed_s=0.2, ncpu=4,
                               after_t=0.5)
    assert settled["vram_after_release_mb"] == 800.0


@WINDOWS_ONLY
def test_run_arm_settles_before_recording_post_release_time(tmp_path: Path) -> None:
    fake = _write_script(tmp_path / "arms", "fake_arm.py", FAKE_ARM_SOURCE)
    sampler = bpp.TelemetrySampler(["nvidia-smi"])
    raw = bpp.run_arm(name="quick", template=_fake_arm_command(fake, "--seconds 0.2"),
                      placeholders={"output": str(tmp_path / "quick.restored.mp4")}, sampler=sampler,
                      arm_dir=tmp_path / "quick", timeout_s=60, settle_s=0.3)
    assert raw["post_release_settle_s"] == 0.3
    assert raw["t_settled"] - raw["t_exit"] >= 0.25


# End to end: the output gate, the zero-marker gate and its opt-out, on real subprocess arms.

@WINDOWS_ONLY
@needs_nvsmi
def test_end_to_end_undecodable_output_fails_output_gate_exit_3(tmp_path: Path) -> None:
    fake = _write_script(tmp_path / "arms", "fake_arm.py", FAKE_ARM_SOURCE)
    code = bpp.main(["--arm", f"junk={_fake_arm_command(fake)}", "--output-dir", str(tmp_path / "out"),
                     "--idle-seconds", "0.5", "--settle-s", "0.0"])
    assert code == bpp.EXIT_GATES_FAILED
    report = json.loads(next((tmp_path / "out").rglob("pipeline_perf.json")).read_text(encoding="utf-8"))
    failed = {g["name"] for g in report["gates"] if not g["pass"]}
    assert "restored_output_valid" in failed
    assert report["arms"][0]["frames"] == 24  # from the stage markers, never from a mosaic probe


@WINDOWS_ONLY
@needs_nvsmi
@needs_ffmpeg
def test_end_to_end_zero_markers_fail_then_pass_only_when_opted_out(tmp_path: Path) -> None:
    (tmp_path / "arms").mkdir(parents=True, exist_ok=True)
    clip = tmp_path / "arms" / "restored_source.mp4"
    _make_clip(clip, 12)
    script = _write_script(tmp_path / "arms", "copy_arm.py", NO_MARKER_SOURCE)
    template = f'"{sys.executable}" "{script}" "{clip}" {{output}}'
    base_args = ["--idle-seconds", "0.5", "--settle-s", "0.0"]
    code = bpp.main(["--arm", f"quiet={template}", "--output-dir", str(tmp_path / "out")] + base_args)
    assert code == bpp.EXIT_GATES_FAILED
    code = bpp.main(["--arm", f"quiet={template}", "--output-dir", str(tmp_path / "out2"),
                     "--allow-no-stage-markers"] + base_args)
    assert code == bpp.EXIT_PASS
    report = json.loads(next((tmp_path / "out2").rglob("pipeline_perf.json")).read_text(encoding="utf-8"))
    assert report["arms"][0]["frames"] == 12
    assert "output" in report["arms"][0]["frames_source"]
