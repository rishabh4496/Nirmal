# Nirmal Core

The Python package provides the authenticated loopback HTTP/WebSocket service, durable SQLite state, Stage 1 scan dispatch, processing capability checks, and Stage 4 muxer libraries. Protocol v1 supports the current scan-only workflow; protocol v2 exposes batch preflight and upscaler metadata.

The repository also contains an isolated LTX subprocess boundary. It is not wired to the scanner manifest or muxer, and this build has no connected v2 processing worker. The server therefore reports `processing_workers_ready: false` and refuses to queue v2 processing requests with `503 workers_not_ready`. This avoids leaving accepted jobs permanently queued.

## Install

From the repository root, create or sync the isolated environment with the optional runtime stacks used by the scanner, benchmark, tests, and upscaler registry:

```powershell
uv sync --project nirmal-core --extra test --extra detect --extra video --extra upscale --extra cuda-windows
```

This installs Python dependencies only. It does not download model weights or build the Windows desktop installer. See the root README and `docs/benchmark_report.md` for current runtime limits.

Run the core HTTP/WebSocket smoke check from the repository root with the project's environment:

```powershell
uv run --project nirmal-core python scripts/smoke_core.py
```

Run the Python checks from the repository root:

```powershell
uv run --project nirmal-core --extra test --extra detect --extra video --extra upscale pytest nirmal-core/tests tests -q
```

Run the focused subtitle engine tests with their optional runtime dependencies:

```powershell
uv run --project nirmal-core --extra test --extra subtitle pytest nirmal-core/tests/test_subtitles_engine.py -q
```
