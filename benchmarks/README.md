# Nirmal benchmark harness

The unified CLI defines canonical Stage 1–4, upscaler, Kukkiri, and comparison cases. It records a measured row only after a real command exits successfully, emits a stage result payload, and supplies input/model/output artifact provenance. Measured records include wrapper wall time, frames and throughput, host and GPU probes, peak process RAM, best-effort per-process VRAM, peak size under an optional temporary directory, quality values reported by Stage 3 or the upscaler, and SHA-256 identities.

## Plan and dry run

Write the case matrix to a user-chosen directory:

```powershell
F:/Nirmal/nirmal-core/.venv/Scripts/python.exe benchmarks/run_benchmark.py --dry-run --output-dir D:/NirmalBenchmarks/run-001
```

The output is `benchmark-plan.json`. Each case is explicitly `gated` or `skipped`; plans contain no timings, scores, or hardware results. The zero-decodable-frame `.ts` case is `skipped` as a regression/rejection case. The sparse approximately 70%-clean and prior-demosaiced rescue cases are `gated` until documented fixtures are supplied.

## Measure a real stage command

The stage command must write its genuine JSON result to `--result-json`; list each produced artifact with `--output`. Supply `--input`, model artifacts, and metadata artifacts so their SHA-256 identities are recorded. The command is invoked without a shell.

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

`--temp-dir` must already exist; the CLI sets `TMP`, `TEMP`, and `TMPDIR` for the command and samples its recursive regular-file size. Without it, the record explains that this measurement is unavailable. Use `measure --dry-run` to inspect the command and paths without executing it.

## Validate and compare

`--validate-only record.json` runs strict Python schema validation. `validate --verify-artifacts record.json` also checks that each artifact still exists and matches the recorded size and SHA-256. The JSON Schema is at `benchmarks/schema/benchmark.schema.json` and its structure is checked against the Python validator in unit tests.

`compare --nirmal ... --kukkiri ...` produces a comparison only when both inputs are measured records for the same stage, identical input hashes, settings, and hardware. The case plan remains gated until real runs exist.

`run_stage1_scan.py` remains the direct Stage 1 scanner entry point. Neither CLI chooses a fixed output or temp directory; provide locations outside source media and read-only model roots. Keep generated media, weights, result files, and temporary data outside the repository.
