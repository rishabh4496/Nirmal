# Nirmal benchmark report

Date: 2026-12-29

## Measurement status

No real Nirmal stage benchmark, real model inference benchmark, GPU performance run, or Kukkiri pipeline benchmark was run for this report. No timings, quality scores, or performance comparisons are reported.

The benchmark CLI dry run completed with exit code `0`. It emitted `11` planned cases: `10` gated and `1` skipped. This was a plan generation check and did not execute a stage command or inference.

The requested command `F:/Nirmal/nirmal-core/.venv/Scripts/python.exe -m pytest benchmarks/tests -q` completed with `50 passed in 7.79s`. The suite exercises the measurement wrapper with synthetic result payloads and temporary fixture files to validate parsing, provenance, path safety, resource sampling, and comparison gates. Its generated fixture values are not benchmark results.

## Case status

| Case | State | Gate or skip reason |
| --- | --- | --- |
| `nirmal.stage1.scan.representative` | GATED | Representative 720p/1080p fixtures and verified detector artifacts are not attached to this report. |
| `nirmal.stage1.scan.sparse-70-clean` | GATED | Requires an annotated source whose clean-frame proportion is verified independently. |
| `nirmal.stage1.scan.ts-zero-frames` | SKIPPED | Regression/rejection case; it must not produce performance or quality measurements. |
| `nirmal.stage1.scan.prior-demosaiced-rescue` | GATED | Requires an independently confirmed prior-demosaiced fixture and annotations. |
| `nirmal.stage2.restore.representative` | GATED | Requires the Stage 2 driver, manifest, and verified local restoration model. |
| `nirmal.stage3.verify.representative` | GATED | Requires paired real restored frames and calibrated production thresholds. |
| `nirmal.stage4.assemble.representative` | GATED | Requires verified replacement frames and a real assembly result. |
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
