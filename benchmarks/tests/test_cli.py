"""CLI tests for plan, measure, validate, and render (no real inference)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

import benchmark_cases
import benchmark_schema as schema
import run_benchmark
from benchmark_cases import CANONICAL_CASES, BenchmarkCase, build_plan, get_case
from benchmark_schema import validate_plan, validate_record


STAGE1_PAYLOAD = {
    "benchmark": "nirmal-stage1-scan",
    "schema_version": 1,
    "media": {"frame_count": 24},
    "spans": {
        "total": 1,
        "counts_by_kind": {
            "clean_passthrough": 1,
            "mosaic_ltx": 0,
            "prior_demosaic_rescue": 0,
        },
    },
    "throughput": {
        "frames_per_second_including_probe_decode_and_scan": 12.5,
        "detector_calls": 4,
        "detector_calls_per_second_excluding_decode": 20.0,
    },
    "timing": {
        "scan_elapsed_seconds": 1.92,
        "model_load_seconds": 0.5,
        "detector_inference_seconds": 0.2,
    },
    "software": {
        "python": "3.12.10",
        "implementation": "CPython",
        "nirmal_core": "0.1.0",
        "torch": "2.14.0+cu130",
        "numpy": "2.5.5",
    },
    "settings": {"device": "cuda", "coarse_stride": 6},
}


def _write_fixture_command(tmp_path: Path) -> Path:
    script = tmp_path / "fake_stage_command.py"
    script.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "import sys\n"
        "result_path = Path(sys.argv[1])\n"
        "output_path = Path(sys.argv[2])\n"
        "mode = sys.argv[3] if len(sys.argv) > 3 else 'ok'\n"
        "payload = " + repr(STAGE1_PAYLOAD) + "\n"
        "if mode == 'ok':\n"
        "    result_path.write_text(json.dumps(payload), encoding='utf-8')\n"
        "    output_path.write_bytes(b'measured stage output')\n"
        "elif mode == 'fail':\n"
        "    result_path.write_text(json.dumps(payload), encoding='utf-8')\n"
        "    output_path.write_bytes(b'partial stage output')\n"
        "    print('simulated benchmark failure', file=sys.stderr)\n"
        "    raise SystemExit(3)\n"
        "elif mode == 'no-result':\n"
        "    output_path.write_bytes(b'output without result')\n"
        "elif mode == 'no-output':\n"
        "    result_path.write_text(json.dumps(payload), encoding='utf-8')\n"
        "elif mode == 'malformed-result':\n"
        "    result_path.write_text('{not json', encoding='utf-8')\n"
        "    output_path.write_bytes(b'output with malformed result')\n"
        "elif mode == 'wrong-payload':\n"
        "    result_path.write_text(json.dumps({'benchmark': 'other'}), encoding='utf-8')\n"
        "    output_path.write_bytes(b'output with wrong payload')\n"
        "else:\n"
        "    raise SystemExit(f'unknown mode {mode}')\n",
        encoding="utf-8",
    )
    return script


def _measure_argv(
    tmp_path: Path,
    script: Path,
    *,
    mode: str = "ok",
    out_name: str = "record.json",
    result_name: str = "stage1.result.json",
    output_name: str = "stage1.output.bin",
    case_id: str = "test-fixture.stage1.measure",
    application: str | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    input_file = tmp_path / "input.bin"
    if not input_file.exists():
        input_file.write_bytes(b"benchmark input")
    argv = [
        "measure",
        "--case",
        case_id,
        "--stage",
        "stage1_scan",
        "--input",
        str(input_file),
        "--output",
        str(tmp_path / output_name),
        "--result-json",
        str(tmp_path / result_name),
        "--out",
        str(tmp_path / out_name),
        "--sample-interval-seconds",
        "0.02",
    ]
    if application is not None:
        argv.extend(["--application", application])
    if extra:
        argv.extend(extra)
    argv.extend([
        "--command",
        "--",
        sys.executable,
        str(script),
        str(tmp_path / result_name),
        str(tmp_path / output_name),
        mode,
    ])
    return argv


def test_plan_stdout_and_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_benchmark.main(["plan"]) == 0
    payload = json.loads(capsys.readouterr().out)
    validate_plan(payload)
    assert len(payload["records"]) == len(CANONICAL_CASES)
    assert all(record["status"] == "not_run" for record in payload["records"])

    plan_path = tmp_path / "plan.json"
    assert run_benchmark.main(["plan", "--out", str(plan_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["plan_path"] == str(plan_path.resolve())
    assert summary["records"] == len(CANONICAL_CASES)
    assert summary["statuses"] == ["not_run"]
    assert json.loads(plan_path.read_text(encoding="utf-8"))["document_type"] == schema.PLAN_TYPE

    output_dir = tmp_path / "user-selected-output"
    assert run_benchmark.main(["plan", "--dry-run", "--output-dir", str(output_dir)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["plan_path"] == str((output_dir / "benchmark-plan.json").resolve())
    assert (output_dir / "benchmark-plan.json").is_file()

    assert run_benchmark.main(["--dry-run", "--case", "nirmal.stage1.scan.ts-zero-frames"]) == 0
    dry_plan = json.loads(capsys.readouterr().out)
    assert dry_plan["records"][0]["execution_state"] == "skipped"

    assert run_benchmark.main(["plan", "--out", str(plan_path)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert run_benchmark.main(["plan", "--out", str(plan_path), "--force"]) == 0
    capsys.readouterr()
    assert json.loads(plan_path.read_text(encoding="utf-8"))["document_type"] == schema.PLAN_TYPE


def test_plan_subset_unknown_case_and_read_only_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_benchmark.main([
        "plan",
        "--case",
        "nirmal.upscale.representative",
        "--case",
        "comparison.nirmal-vs-kukkiri.representative",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [record["case_id"] for record in payload["records"]] == [
        "nirmal.upscale.representative",
        "comparison.nirmal-vs-kukkiri.representative",
    ]

    assert run_benchmark.main(["plan", "--case", "does.not.exist"]) == 2
    assert "unknown benchmark case" in capsys.readouterr().err

    read_only = tmp_path / "readonly"
    read_only.mkdir()
    assert run_benchmark.main([
        "plan",
        "--out",
        str(read_only / "plan.json"),
        "--read-only-root",
        str(read_only),
    ]) == 2
    assert "outside read-only root" in capsys.readouterr().err
    assert not (read_only / "plan.json").exists()


def test_validate_plan_record_and_record_array(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = build_plan(generated_at="2026-12-29T00:00:00Z")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    assert run_benchmark.main(["validate", str(plan_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["valid"] is True
    assert summary["validation"] == "strict-python-schema"
    assert summary["records"] == len(CANONICAL_CASES)
    assert summary["documents"][0]["kind"] == "plan"

    single_path = tmp_path / "record.json"
    single_path.write_text(json.dumps(plan["records"][0]), encoding="utf-8")
    assert run_benchmark.main(["validate", str(single_path)]) == 0
    assert json.loads(capsys.readouterr().out)["documents"][0]["kind"] == "record"
    assert run_benchmark.main(["--validate-only", str(single_path)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True

    array_path = tmp_path / "records.json"
    array_path.write_text(json.dumps(plan["records"][:2]), encoding="utf-8")
    assert run_benchmark.main(["validate", str(array_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["documents"][0]["kind"] == "record_list"
    assert summary["records"] == 2

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"unrelated": True}), encoding="utf-8")
    assert run_benchmark.main(["validate", str(bad_path)]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["valid"] is False
    assert "neither a benchmark record nor a benchmark plan" in error["errors"][0]["error"]

    invalid_record = dict(plan["records"][0])
    invalid_record["prerequisites"] = []
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text(json.dumps(invalid_record), encoding="utf-8")
    assert run_benchmark.main(["validate", str(plan_path), str(invalid_path)]) == 2
    error = json.loads(capsys.readouterr().err)
    assert len(error["errors"]) == 1
    assert error["errors"][0]["path"] == str(invalid_path)


def test_measure_end_to_end_publishes_valid_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    argv = _measure_argv(tmp_path, script)
    assert run_benchmark.main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "measured"
    assert summary["case_id"] == "test-fixture.stage1.measure"
    assert summary["stage"] == "stage1_scan"
    assert summary["application"] == "nirmal"
    assert summary["source_frames"] == 24
    assert summary["skipped_frames"] == 0
    assert summary["wall_seconds"] > 0
    assert summary["frames_per_second"] == pytest.approx(24 / summary["wall_seconds"], rel=1e-5)

    record_path = tmp_path / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    validate_record(record)
    assert record["run_id"].startswith("run-")
    assert record["case_id"].startswith("test-fixture.")
    assert record["command"][0] == sys.executable
    assert "measure" not in record["command"]
    assert record["runtime"]["source"] == "stage_payload"
    assert record["runtime"]["python"] == "3.12.10"
    assert record["settings"] == {"device": "cuda", "coarse_stride": 6}
    assert record["timing"]["reported"]["scan_elapsed_seconds"] == 1.92
    assert record["throughput"]["stage_reported_frames_per_second"] == 12.5
    assert record["throughput"]["detector_calls"] == 4
    assert record["result"]["kind"] == "stage1_scan"
    assert {artifact["role"] for artifact in record["artifacts"]} == {
        "input",
        "output",
        "result",
    }
    output_artifact = next(a for a in record["artifacts"] if a["role"] == "output")
    assert output_artifact["path"] == str((tmp_path / "stage1.output.bin").resolve())
    assert output_artifact["size_bytes"] == len(b"measured stage output")
    assert record["disk_footprint"]["input_bytes"] == len(b"benchmark input")
    assert record["disk_footprint"]["output_bytes"] == output_artifact["size_bytes"]
    assert record["disk_footprint"]["model_bytes"] == 0
    assert record["quality"]["status"] == "not_applicable"
    assert record["memory"]["peak_vram"]["value"] is None
    assert record["memory"]["peak_vram"]["reason"]

    forged_canonical = dict(record)
    forged_canonical["case_id"] = "nirmal.stage1.scan.representative"
    with pytest.raises(schema.BenchmarkValidationError, match="canonical case is gated"):
        validate_record(forged_canonical)

    assert run_benchmark.main(["validate", str(record_path)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True


def test_measure_dry_run_does_not_execute_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    argv = _measure_argv(tmp_path, script, extra=["--dry-run"])
    assert run_benchmark.main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["dry_run"] is True
    assert summary["execution"] == "not_started"
    assert not (tmp_path / "stage1.result.json").exists()
    assert not (tmp_path / "stage1.output.bin").exists()
    assert not (tmp_path / "record.json").exists()

    output_dir = tmp_path / "selected-run-dir"
    argv = _measure_argv(
        tmp_path,
        script,
        out_name="unused.json",
        result_name="unused-result.json",
        extra=["--dry-run"],
    )
    for flag in ("--result-json", "--out"):
        flag_index = argv.index(flag)
        del argv[flag_index : flag_index + 2]
    argv[argv.index("--command"):argv.index("--command")] = ["--output-dir", str(output_dir)]
    command_index = argv.index("--command")
    result_index = argv.index(str(tmp_path / "unused-result.json"), command_index)
    argv[result_index] = "{result_json}"
    assert run_benchmark.main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["result_json_path"] == str((output_dir / "stage-result.json").resolve())
    assert summary["record_path"] == str((output_dir / "benchmark-record.json").resolve())
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "case_id",
    [
        "nirmal.stage1.scan.representative",
        "nirmal.stage1.scan.ts-zero-frames",
    ],
)
def test_canonical_gated_or_skipped_case_cannot_publish_measured_record(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case_id: str,
) -> None:
    script = _write_fixture_command(tmp_path)
    argv = _measure_argv(tmp_path, script, case_id=case_id)
    assert run_benchmark.main(argv) == 2
    error = capsys.readouterr().err
    assert "only a ready canonical case can produce a measured record" in error
    assert not (tmp_path / "record.json").exists()
    assert not (tmp_path / "stage1.result.json").exists()
    assert not (tmp_path / "stage1.output.bin").exists()

    dry_argv = _measure_argv(
        tmp_path,
        script,
        case_id=case_id,
        out_name="dry-record.json",
        result_name="dry-result.json",
        output_name="dry-output.bin",
        extra=["--dry-run"],
    )
    assert run_benchmark.main(dry_argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["dry_run"] is True
    assert summary["execution"] == "not_started"
    assert not (tmp_path / "dry-record.json").exists()


def test_ready_model_dependent_case_requires_model_artifact_provenance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _write_fixture_command(tmp_path)
    case = get_case("nirmal.stage1.scan.representative")
    ready_case = BenchmarkCase(
        case_id="test-fixture.ready-model-dependent.stage1",
        title="Synthetic ready model-dependent test case",
        stage=case.stage,
        application=case.application,
        execution_state="ready",
        prerequisites=case.prerequisites,
        notes=case.notes,
        requires_model_artifact=True,
    )
    canonical_ready_case = BenchmarkCase(
        case_id=case.case_id,
        title=case.title,
        stage=case.stage,
        application=case.application,
        execution_state="ready",
        prerequisites=case.prerequisites,
        notes=case.notes,
        requires_model_artifact=True,
    )
    monkeypatch.setitem(benchmark_cases._BY_ID, canonical_ready_case.case_id, canonical_ready_case)
    monkeypatch.setitem(benchmark_cases._BY_ID, ready_case.case_id, ready_case)

    argv = _measure_argv(tmp_path, script, case_id=canonical_ready_case.case_id)
    assert run_benchmark.main(argv) == 2
    assert "requires at least one --model-artifact" in capsys.readouterr().err
    assert not (tmp_path / "record.json").exists()

    empty_model = tmp_path / "empty-model-fixture.bin"
    empty_model.write_bytes(b"")
    argv = _measure_argv(
        tmp_path,
        script,
        case_id=canonical_ready_case.case_id,
        out_name="empty-model-record.json",
        result_name="empty-model-result.json",
        output_name="empty-model-output.bin",
        extra=["--model-artifact", str(empty_model)],
    )
    assert run_benchmark.main(argv) == 2
    assert "requires a non-empty model artifact file" in capsys.readouterr().err
    assert not (tmp_path / "empty-model-record.json").exists()

    model = tmp_path / "model-fixture.bin"
    model.write_bytes(b"test model artifact fixture")
    argv = _measure_argv(
        tmp_path,
        script,
        case_id=ready_case.case_id,
        extra=["--model-artifact", str(model), "--note", "Synthetic test fixture only."],
    )
    assert run_benchmark.main(argv) == 0
    capsys.readouterr()
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    validate_record(record)
    model_record = next(artifact for artifact in record["artifacts"] if artifact["role"] == "model")
    assert model_record["path"] == str(model.resolve())
    assert model_record["size_bytes"] == len(b"test model artifact fixture")
    assert record["disk_footprint"]["model_bytes"] == len(b"test model artifact fixture")

    record["case_id"] = canonical_ready_case.case_id
    record["artifacts"] = [artifact for artifact in record["artifacts"] if artifact["role"] != "model"]
    record["disk_footprint"]["model_bytes"] = 0
    with pytest.raises(schema.BenchmarkValidationError, match="require at least one model artifact"):
        validate_record(record)


def test_measure_samples_user_supplied_temp_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    temp_dir = tmp_path / "bench-temp"
    temp_dir.mkdir()
    (temp_dir / "observed.bin").write_bytes(b"temp footprint")
    argv = _measure_argv(tmp_path, script, extra=["--temp-dir", str(temp_dir)])
    assert run_benchmark.main(argv) == 0
    capsys.readouterr()
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    assert record["disk_footprint"]["peak_temp_dir"]["value"] >= len(b"temp footprint")
    assert record["disk_footprint"]["peak_temp_dir"]["reason"] is None


def test_comparison_requires_matching_measured_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    nirmal_args = _measure_argv(
        tmp_path,
        script,
        case_id="test.nirmal.stage1",
        out_name="nirmal.record.json",
        result_name="nirmal.result.json",
        output_name="nirmal.output.bin",
    )
    assert run_benchmark.main(nirmal_args) == 0
    capsys.readouterr()
    kukkiri_args = _measure_argv(
        tmp_path,
        script,
        case_id="test.kukkiri.stage1",
        application="kukkiri",
        out_name="kukkiri.record.json",
        result_name="kukkiri.result.json",
        output_name="kukkiri.output.bin",
    )
    assert run_benchmark.main(kukkiri_args) == 0
    capsys.readouterr()

    assert run_benchmark.main([
        "compare",
        "--nirmal",
        str(tmp_path / "nirmal.record.json"),
        "--kukkiri",
        str(tmp_path / "kukkiri.record.json"),
    ]) == 0
    markdown = capsys.readouterr().out
    assert "# Measured benchmark comparison" in markdown
    assert (
        "Both records passed harness validation and use matching input hashes, "
        "settings, hardware, and source frame counts."
    ) in markdown
    assert "Fixture SHA-256" in markdown

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(build_plan()), encoding="utf-8")
    assert run_benchmark.main([
        "compare",
        "--nirmal",
        str(plan_path),
        "--kukkiri",
        str(tmp_path / "kukkiri.record.json"),
        "--out",
        str(tmp_path / "must-not-exist.md"),
    ]) == 2
    assert "one record document" in capsys.readouterr().err
    assert not (tmp_path / "must-not-exist.md").exists()


def test_measure_accepts_repeated_artifacts_settings_and_notes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    model = tmp_path / "model.bin"
    model.write_bytes(b"model-weights")
    metadata = tmp_path / "model.json"
    metadata.write_text('{"name": "test"}', encoding="utf-8")
    settings = tmp_path / "settings.json"
    settings.write_text('{"coarse_stride": 12, "custom": true}', encoding="utf-8")
    argv = _measure_argv(
        tmp_path,
        script,
        extra=[
            "--model-artifact",
            str(model),
            "--metadata-artifact",
            str(metadata),
            "--settings-json",
            str(settings),
            "--note",
            "first note",
            "--note",
            "second note",
            "--runtime-exe",
            sys.executable,
        ],
    )
    assert run_benchmark.main(argv) == 0
    capsys.readouterr()
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    validate_record(record)
    assert {artifact["role"] for artifact in record["artifacts"]} == {
        "input",
        "model",
        "model_metadata",
        "output",
        "result",
    }
    assert record["settings"] == {"device": "cuda", "coarse_stride": 12, "custom": True}
    assert record["notes"] == ["first note", "second note"]
    assert record["disk_footprint"]["model_bytes"] == len(b"model-weights") + len(
        b'{"name": "test"}'
    )


def test_measure_rejects_nonzero_exit_and_does_not_publish(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    assert run_benchmark.main(_measure_argv(tmp_path, script, mode="fail")) == 2
    err = capsys.readouterr().err
    assert "exited with code 3" in err
    assert not (tmp_path / "record.json").exists()


def test_measure_rejects_missing_or_invalid_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)

    assert run_benchmark.main(_measure_argv(
        tmp_path,
        script,
        mode="no-result",
        result_name="missing.result.json",
        output_name="missing.output.bin",
        out_name="missing.record.json",
    )) == 2
    assert "did not produce the declared stage result JSON" in capsys.readouterr().err
    assert not (tmp_path / "missing.record.json").exists()

    assert run_benchmark.main(_measure_argv(
        tmp_path,
        script,
        mode="no-output",
        result_name="noout.result.json",
        output_name="noout.output.bin",
        out_name="noout.record.json",
    )) == 2
    assert "did not produce the declared stage output" in capsys.readouterr().err
    assert not (tmp_path / "noout.record.json").exists()

    assert run_benchmark.main(_measure_argv(
        tmp_path,
        script,
        mode="malformed-result",
        result_name="bad.result.json",
        output_name="bad.output.bin",
        out_name="bad.record.json",
    )) == 2
    assert "could not read JSON file" in capsys.readouterr().err
    assert not (tmp_path / "bad.record.json").exists()

    assert run_benchmark.main(_measure_argv(
        tmp_path,
        script,
        mode="wrong-payload",
        result_name="wrong.result.json",
        output_name="wrong.output.bin",
        out_name="wrong.record.json",
    )) == 2
    assert "benchmark" in capsys.readouterr().err
    assert not (tmp_path / "wrong.record.json").exists()


def test_measure_rejects_stale_result_and_output_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    stale_result = tmp_path / "stale.result.json"
    stale_result.write_text("{}", encoding="utf-8")
    assert run_benchmark.main(_measure_argv(
        tmp_path,
        script,
        result_name="stale.result.json",
        out_name="stale.record.json",
    )) == 2
    assert "already exists" in capsys.readouterr().err
    assert not (tmp_path / "stale.record.json").exists()
    assert (tmp_path / "stage1.output.bin").exists() is False

    stale_output = tmp_path / "stale.output.bin"
    stale_output.write_bytes(b"old output")
    assert run_benchmark.main(_measure_argv(
        tmp_path,
        script,
        result_name="fresh.result.json",
        output_name="stale.output.bin",
        out_name="stale-output.record.json",
    )) == 2
    assert "already exists" in capsys.readouterr().err
    assert not (tmp_path / "stale-output.record.json").exists()
    assert (tmp_path / "fresh.result.json").exists() is False


def test_measure_rejects_read_only_root_and_protected_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    read_only = tmp_path / "readonly"
    read_only.mkdir()

    argv = _measure_argv(tmp_path, script, extra=["--read-only-root", str(read_only)])
    assert run_benchmark.main(argv) == 0
    capsys.readouterr()

    root_argv = _measure_argv(
        tmp_path,
        script,
        result_name="inside.result.json",
        out_name="inside.record.json",
    )
    command_index = root_argv.index("--command")
    result_flag_index = root_argv.index("--result-json")
    root_argv[result_flag_index + 1] = str(read_only / "inside.result.json")
    root_argv[command_index:command_index] = ["--read-only-root", str(read_only)]
    assert run_benchmark.main(root_argv) == 2
    assert "outside read-only root" in capsys.readouterr().err
    assert not (read_only / "inside.result.json").exists()

    existing_out = tmp_path / "record.json"
    assert existing_out.exists()
    assert run_benchmark.main(_measure_argv(
        tmp_path,
        script,
        result_name="force.result.json",
        output_name="force.output.bin",
        out_name="record.json",
    )) == 2
    assert "already exists" in capsys.readouterr().err

    assert run_benchmark.main(_measure_argv(
        tmp_path,
        script,
        result_name="force2.result.json",
        output_name="force2.output.bin",
        out_name="record.json",
        extra=["--force"],
    )) == 0
    capsys.readouterr()
    record = json.loads(existing_out.read_text(encoding="utf-8"))
    validate_record(record)
    assert record["artifacts"][-1]["role"] == "result"
    assert record["artifacts"][-2]["role"] == "output"
    assert record["artifacts"][-2]["path"] == str((tmp_path / "force2.output.bin").resolve())


def test_measure_rejects_missing_or_mismatched_metadata_and_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    input_file = tmp_path / "input.bin"
    input_file.write_bytes(b"input")

    comparison_argv = [
        "measure",
        "--case",
        "comparison.nirmal-vs-kukkiri.representative",
        "--input",
        str(input_file),
        "--result-json",
        str(tmp_path / "cmp.result.json"),
        "--out",
        str(tmp_path / "cmp.record.json"),
        "--command",
        "--",
        sys.executable,
        str(script),
        str(tmp_path / "cmp.result.json"),
        str(tmp_path / "cmp.output.bin"),
        "ok",
    ]
    assert run_benchmark.main(comparison_argv) == 2
    assert "comparison cases cannot be measured directly" in capsys.readouterr().err
    assert not (tmp_path / "cmp.record.json").exists()

    mismatch_argv = [
        "measure",
        "--case",
        "nirmal.stage1.scan.representative",
        "--stage",
        "stage2_restore",
        "--input",
        str(input_file),
        "--result-json",
        str(tmp_path / "mismatch.result.json"),
        "--out",
        str(tmp_path / "mismatch.record.json"),
        "--command",
        "--",
        sys.executable,
        str(script),
        str(tmp_path / "mismatch.result.json"),
        str(tmp_path / "mismatch.output.bin"),
        "ok",
    ]
    assert run_benchmark.main(mismatch_argv) == 2
    assert "does not match canonical case stage" in capsys.readouterr().err

    unknown_case_argv = [
        "measure",
        "--case",
        "test.unknown",
        "--input",
        str(input_file),
        "--result-json",
        str(tmp_path / "unknown.result.json"),
        "--out",
        str(tmp_path / "unknown.record.json"),
        "--command",
        "--",
        sys.executable,
        str(script),
        str(tmp_path / "unknown.result.json"),
        str(tmp_path / "unknown.output.bin"),
        "ok",
    ]
    assert run_benchmark.main(unknown_case_argv) == 2
    assert "--stage is required" in capsys.readouterr().err

    no_input_argv = [
        "measure",
        "--case",
        "test-fixture.stage1.measure",
        "--stage",
        "stage1_scan",
        "--result-json",
        str(tmp_path / "noinput.result.json"),
        "--out",
        str(tmp_path / "noinput.record.json"),
        "--command",
        "--",
        sys.executable,
        str(script),
        str(tmp_path / "noinput.result.json"),
        str(tmp_path / "noinput.output.bin"),
        "ok",
    ]
    assert run_benchmark.main(no_input_argv) == 2
    assert "at least one --input artifact" in capsys.readouterr().err

    no_command_argv = [
        "measure",
        "--case",
        "test-fixture.stage1.measure",
        "--stage",
        "stage1_scan",
        "--input",
        str(input_file),
        "--result-json",
        str(tmp_path / "nocmd.result.json"),
        "--out",
        str(tmp_path / "nocmd.record.json"),
    ]
    assert run_benchmark.main(no_command_argv) == 2
    assert "--command requires" in capsys.readouterr().err


def test_render_plan_and_measured_record_without_invented_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _write_fixture_command(tmp_path)
    assert run_benchmark.main(_measure_argv(tmp_path, script)) == 0
    capsys.readouterr()
    record_path = tmp_path / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))

    plan = build_plan(generated_at="2026-12-29T00:00:00Z")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    assert run_benchmark.main([
        "render",
        "--input",
        str(plan_path),
        "--input",
        str(record_path),
    ]) == 0
    markdown = capsys.readouterr().out
    assert "### `comparison.nirmal-vs-kukkiri.representative`" in markdown
    assert "— GATED" in markdown
    assert "Verified selectable restoration and upscaling artifacts" in markdown
    assert "| `test-fixture.stage1.measure` | stage1_scan | nirmal | MEASURED |" in markdown
    assert f"{record['timing']['wall_seconds']:.6f}" in markdown
    assert str(record["artifacts"][0]["sha256"]) in markdown
    assert "Peak VRAM: unavailable" in markdown
    assert "No Nirmal-versus-Kukkiri ratio is computed here" in markdown
    assert "Nirmal-vs-Kukkiri" not in markdown.replace("Nirmal-versus-Kukkiri", "")
    # The comparison row must remain NOT RUN even alongside a measured record.
    comparison_section = markdown.split(
        "### `comparison.nirmal-vs-kukkiri.representative`"
    )[1].split("\n### ")[0]
    assert "MEASURED" not in comparison_section
    assert "Status: `GATED` (NOT RUN)" in comparison_section

    report_path = tmp_path / "report.md"
    assert run_benchmark.main([
        "render",
        "--input",
        str(plan_path),
        "--out",
        str(report_path),
    ]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["records"] == len(CANONICAL_CASES)
    assert summary["not_run"] == len(CANONICAL_CASES)
    assert summary["measured"] == 0
    assert report_path.read_text(encoding="utf-8").startswith("# Nirmal benchmark results")

    assert run_benchmark.main([
        "render",
        "--input",
        str(plan_path),
        "--out",
        str(report_path),
    ]) == 2
    assert "already exists" in capsys.readouterr().err
    assert run_benchmark.main([
        "render",
        "--input",
        str(plan_path),
        "--out",
        str(report_path),
        "--force",
    ]) == 0
    capsys.readouterr()

    read_only = tmp_path / "readonly"
    read_only.mkdir()
    assert run_benchmark.main([
        "render",
        "--input",
        str(plan_path),
        "--out",
        str(read_only / "report.md"),
        "--read-only-root",
        str(read_only),
    ]) == 2
    assert "outside read-only root" in capsys.readouterr().err
    assert not (read_only / "report.md").exists()


def test_render_rejects_invalid_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"record_type": schema.RECORD_TYPE}), encoding="utf-8")
    out_path = tmp_path / "report.md"
    assert run_benchmark.main([
        "render",
        "--input",
        str(bad_path),
        "--out",
        str(out_path),
    ]) == 2
    assert not out_path.exists()
    assert "failed:" in capsys.readouterr().err
