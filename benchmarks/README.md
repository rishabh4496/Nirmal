# Nirmal benchmark harness

The unified CLI defines canonical Stage 1–4, upscaler, Kukkiri, and comparison cases. A canonical case can be measured only after its state is changed to `ready`; gated and skipped canonical cases cannot produce measured records, even if a command emits a valid result payload. A ready model-dependent case must include at least one hashed, non-empty `--model-artifact`. Measured records include wrapper wall time, frames and throughput, host and GPU probes, peak process RAM, best-effort per-process VRAM, peak size under an optional temporary directory, quality values reported by Stage 3 or the upscaler, and SHA-256 identities.

## Plan and dry run

Write the case matrix to a user-chosen directory:

```powershell
F:/Nirmal/nirmal-core/.venv/Scripts/python.exe benchmarks/run_benchmark.py --dry-run --output-dir D:/NirmalBenchmarks/run-001
```

The output is `benchmark-plan.json`. Each case is explicitly `ready`, `gated`, or `skipped`; plans contain no timings, scores, or hardware results. A ready plan entry still has `status: not_run` until the measurement command completes. The zero-decodable-frame `.ts` case is `skipped` as a regression/rejection case. The sparse approximately 70%-clean and prior-demosaiced rescue cases are `gated` until documented fixtures are supplied. `measure --dry-run` remains available for gated and skipped cases and never publishes a measured record.

## Measure a real stage command

The stage command must write its genuine JSON result to `--result-json`; list each produced artifact with `--output`. Supply `--input`, model artifacts, and metadata artifacts so their SHA-256 identities are recorded. Model artifacts are mandatory for ready canonical cases marked model-dependent. The command is invoked without a shell.

```powershell
F:/Nirmal/nirmal-core/.venv/Scripts/python.exe benchmarks/run_benchmark.py measure `
  --case nirmal.stage1.scan.representative `
  --input D:/media/fixture.mkv `
  --model-artifact D:/models/detector.safetensors `
  --metadata-artifact D:/models/detector.json `
  --output-dir D:/NirmalBenchmarks/run-001 `
  --temp-dir D:/NirmalBenchmarks/run-001/temp `
  --command -- F:/Nirmal/nirmal-core/.venv/Scripts/python.exe benchmarks/run_stage1_scan.py `
    --input D:/media/fixture.mkv `
    --weights-root D:/models `
    --output-json {result_json}
```

The canonical Stage 1 representative case is currently gated, so the example
cannot publish a measured record until that case is marked `ready` after its
prerequisites are verified. Dry-run inspection still works while the case is
gated. Synthetic CLI and schema tests use the reserved `test-fixture.*` case-id
prefix; their fixture commands exercise record formatting and validation only
and are not application benchmark measurements.

`--temp-dir` must already exist; the CLI sets `TMP`, `TEMP`, and `TMPDIR` for the command and samples its recursive regular-file size. Without it, the record explains that this measurement is unavailable. Use `measure --dry-run` to inspect the command and paths without executing it.

The Stage 4 assembly driver reports diagnostic elapsed time for one assembly
API call. Its Stage 2 spill files and Stage 3 checkpoint are not authenticated
as outputs of those product stages, so the result is marked diagnostic-only and
the benchmark schema rejects it as product performance evidence. The canonical
Stage 4 benchmark remains gated until an independently attested pipeline
provenance contract exists.

## Validate and compare

`--validate-only record.json` runs strict Python schema validation. `validate --verify-artifacts record.json` also checks that each artifact still exists and matches the recorded size and SHA-256. The JSON Schema is at `benchmarks/schema/benchmark.schema.json` and its structure is checked against the Python validator in unit tests.

`compare --nirmal ... --kukkiri ...` produces a comparison only when both inputs are measured records for the same stage, identical input hashes, settings, hardware (including RAM total and GPU probe details), and `frames.source_frames`. The case plan remains gated until real runs exist.

`run_stage1_scan.py` remains the direct Stage 1 scanner entry point. Neither CLI chooses a fixed output or temp directory; provide locations outside source media and read-only model roots. Keep generated media, weights, result files, and temporary data outside the repository.
