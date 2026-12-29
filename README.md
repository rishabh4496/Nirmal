# Nirmal

Nirmal is a local-first Windows video restoration and upscale workstation in active development. The repository contains the desktop Studio shell, a FastAPI core, a Stage 1 continuous-span scanner, a Stage 4 muxing library, experimental LoRA/NeMo utilities, and benchmark tooling.

## Current implementation status

- **Stage 0:** repository, architecture contract, Kukkiri source audit, and local environment notes.
- **Stage 1:** authenticated loopback API, SQLite job state, capability probes, continuous-span scanning, and a real RF-DETR benchmark CLI.
- **Stage 2:** the scanner and muxer pieces exist, and an isolated LTX worker boundary is available. It is not connected to scan manifests or output assembly, so there is no integrated Nirmal restore job yet. The LTX smoke result used Kukkiri's separate interpreter.
- **Stage 3:** verification metrics and gates are partial; calibrated production thresholds and a full restore retry loop are not complete.
- **Stage 4:** mux planning and A/V verification code exist, but end-to-end output assembly with the restoration worker is not complete.
- **Upscaling:** API and Studio design work exists on separate feature branches. It is not yet a runnable inference path in the integrated application.
- **Studio and release:** the Tauri/React application is a development shell. A production Windows installer, portable distribution, and private release are not available yet.

See [`docs/benchmark_report.md`](docs/benchmark_report.md) for measured Stage 1 runs and the small external LTX smoke test, including scope and limitations. No full Nirmal video restoration or Kukkiri head-to-head benchmark is reported there.

## Repository layout

- `nirmal-core/` — Python service and processing libraries.
- `nirmal-studio/` — Tauri and React desktop client.
- `benchmarks/` — repeatable real-media benchmark commands and reports.
- `scripts/` — setup and developer utilities.
- `docs/` — RFC, architecture audit, runtime notes, and stage reports.
- `reference/kukkiri/` — optional read-only upstream source checkout; it is gitignored.

## Development setup

Use the repository's isolated Python 3.12 environment. From the repository root:

```powershell
uv sync --project nirmal-core --extra test --extra detect --extra video --extra upscale --extra cuda-windows
uv run --project nirmal-core --extra test pytest nirmal-core/tests tests -q
```

Run the focused subtitle engine tests with their optional runtime dependencies:

```powershell
uv run --project nirmal-core --extra test --extra subtitle pytest nirmal-core/tests/test_subtitles_engine.py -q
```

For Studio checks:

```powershell
Push-Location nirmal-studio
npm ci
npm run typecheck
npm run build
Pop-Location
cargo check --manifest-path nirmal-studio/src-tauri/Cargo.toml
cargo test --manifest-path nirmal-studio/src-tauri/Cargo.toml
```

The benchmark CLI uses the configured, locally available RF-DETR checkpoint and writes a JSON report:

```powershell
uv run --project nirmal-core --extra video python benchmarks/run_stage1_scan.py --input input.mp4 --weights-root F:\kukkiri\models --output-json temp\scan-report.json
```

The configured weights root is opened read-only. Benchmark output must point to a writable Nirmal-owned directory.

## Runtime and weights

Nirmal does not bundle model weights. Configure local model paths explicitly. Do not point write caches or output directories into a Kukkiri installation; model imports are read-only. Current LTX and upscaler capabilities are reported as unavailable unless their isolated runtime and verified model artifacts are configured.

## Legal and build notes

- [Project license](LICENSE)
- [Third-party and model notices](NOTICE.md)
- [Benchmark procedure](benchmarks/README.md)
- [Windows packaging status](packaging/README.md)
