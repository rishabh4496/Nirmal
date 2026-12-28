# Nirmal

Nirmal is an in-progress local-first Windows desktop project intended for GPU-assisted video restoration, temporal reconstruction, and lossless passthrough of clean spans.

## Development status

Stage 0 covers the architecture contract and reference audit. Stage 1 provides the Python core service: an authenticated loopback HTTP and WebSocket server, SQLite job persistence, and capability reporting. Stage workers and inference are not implemented, so accepted jobs remain queued and the pipeline is reported as unavailable.

The desktop studio and Windows packaging are not implemented. This repository does not establish that any model works or report performance results.

## Repository layout

- `nirmal-core/` contains the Stage 1 Python service.
- `scripts/` contains the core setup helper and smoke check.
- `docs/` contains development and runtime notes.
- `reference/` is gitignored and holds local upstream checkouts used as reference material.

## Set up and run the core

From the repository root, the core-only developer setup script creates `.venv` and installs `nirmal-core`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1
```

The package README at [`nirmal-core/README.md`](nirmal-core/README.md) also documents a `uv sync` setup command. That command requires `uv` to be installed.

After setup, run the HTTP/WebSocket smoke check with the created environment:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_core.py
```

## Tests

The pytest suite in [`tests/`](tests/) covers the Stage 1 domain models, the SQLite store, and the HTTP API. It uses the real `nirmal-core` code, with no inference. Test-only packages are pinned in [`tests/requirements.txt`](tests/requirements.txt). From the repository root, with the `.venv` created above (or the one created by the commands in [`tests/README.md`](tests/README.md)):

```powershell
.\.venv\Scripts\python.exe -m pip install -e nirmal-core -r tests\requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

This README does not report test results.

## Legal and build notes

- [Project license](LICENSE)
- [Third-party and model-weight notices](NOTICE.md)
- [Benchmark procedure](benchmarks/README.md)
- [Packaging instructions](packaging/README.md)
