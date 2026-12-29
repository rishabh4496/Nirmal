# Nirmal benchmark report

Date: 2026-12-29

## Measurement status

No real Nirmal stage benchmark, real model inference benchmark, GPU performance run, or Kukkiri pipeline benchmark was run for this report. No timings, quality scores, or performance comparisons are reported.

The benchmark CLI dry run `F:/Nirmal/.venv/Scripts/python.exe benchmarks/run_benchmark.py --dry-run` completed with exit code `0`. Its exact plan summary was: `document_type=nirmal-benchmark-plan`, `records=11`, `gated=10`, `skipped=1`, `ready=0`, `measured=0`, `command_executed=false`. No stage command or inference ran. A single-case dry run for `nirmal.stage1.scan.representative` also exited `0` and emitted `status=not_run`, `execution_state=gated`, and an empty command.

The benchmark harness suite ran after the schema parity and dependency changes with `uv run --locked --project nirmal-core --extra test --extra video --extra subtitle pytest benchmarks/tests -q`: **85 passed**. Its synthetic commands and temporary artifacts use the reserved `test-fixture.*` case-id prefix to check parsing, provenance, path safety, resource sampling, and comparison gates. Fixture records can have `status=measured` to exercise the record schema, but they are not application benchmark measurements and none of their values are reported here.

The same validation session installed the locked `upscale` extra into Nirmal's isolated `.venv` and ran a CUDA runtime smoke on the RTX 4070: Python `3.12.10`, PyTorch `2.14.0+cu130`, CUDA `13.0`, Spandrel `0.4.2`, and a finite FP16 CUDA matrix product. This confirms the CUDA runtime, not video restoration or upscaler inference. A read-only inventory of `F:\kukkiri\models` found about `17.09 GB` of files, including a `13,364,075,432`-byte LTX transformer; there is no eligible Spandrel upscaler artifact, and the ambiguous Kukkiri artifacts remain unavailable under the artifact-license gate.

The full core and repository integration suite later passed with **865 passed, 13 skipped, 64 warnings in 56.72s** (`uv run --locked --project nirmal-core --extra test --extra video --extra subtitle pytest nirmal-core/tests tests benchmarks/tests -q`). The skip gates and synthetic fixtures do not establish a production executor, real model inference, complete Stage 4 output, or a performance comparison.

## Case status

| Case | State | Gate or skip reason |
| --- | --- | --- |
| `nirmal.stage1.scan.representative` | GATED | Representative 720p/1080p fixtures and verified detector artifacts are not attached to this report. |
| `nirmal.stage1.scan.sparse-70-clean` | GATED | Requires an annotated source whose clean-frame proportion is verified independently. |
| `nirmal.stage1.scan.ts-zero-frames` | SKIPPED | Regression/rejection case; it must not produce performance or quality measurements. |
| `nirmal.stage1.scan.prior-demosaiced-rescue` | GATED | Requires an independently confirmed prior-demosaiced fixture and annotations. |
| `nirmal.stage2.restore.representative` | GATED | Requires the Stage 2 driver, manifest, and verified local restoration model. |
| `nirmal.stage3.verify.representative` | GATED | Requires paired real restored frames and calibrated production thresholds. |
| `nirmal.stage4.assemble.representative` | GATED | Direct assembly-driver timings use unattested Stage 2/3 artifacts and are diagnostic-only; an independently attested product pipeline result is required. |
| `nirmal.upscale.representative` | GATED | Requires a verified selectable upscaler artifact and real model execution. |
| `nirmal.end-to-end.representative` | GATED | The integrated scan-to-output driver is not available in the benchmark contract. |
| `kukkiri.end-to-end.representative` | GATED | No Kukkiri run on the same representative fixture was made. |
| `comparison.nirmal-vs-kukkiri.representative` | GATED | Both measured application records, with identical inputs, settings, and hardware, are required. |

**Real-model GPU inference: NOT MEASURED / GATED.**

**Kukkiri head-to-head: NOT MEASURED / GATED.** The comparison command refuses planned, missing, unaligned, or otherwise unmeasured records.

## Record template

Fill this section from validated measured record JSON only. Leave fields unreported until a real run exists.

| Field | Value |
| --- | --- |
| Case ID | Not measured |
| Run ID | Not measured |
| Input artifact SHA-256 | Not measured |
| Model artifact SHA-256 | Not measured |
| Hardware and runtime | Not measured |
| Wall time and throughput | Not measured |
| Peak RAM, VRAM, and temp footprint | Not measured |
| Quality metrics | Not measured |
| Output artifact SHA-256 | Not measured |
| Command | Not measured |

The machine-readable record schema is `benchmarks/schema/benchmark.schema.json`. Validate records with `python benchmarks/run_benchmark.py --validate-only <record.json>`; use `validate --verify-artifacts <record.json>` when artifact files are available for hash rechecking.
