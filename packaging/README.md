# Packaging instructions

## Developer setup

From the repository root, the existing core-only setup helper creates `.venv` and installs the editable `nirmal-core` package:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1
```

[`nirmal-core/README.md`](../nirmal-core/README.md) also documents a `uv sync --project nirmal-core --locked --extra detect --extra video --extra cuda-windows` command. This setup path requires `uv` to be installed.

## Build the core distribution

With `uv` installed, build the source distribution and wheel from the repository root:

```powershell
uv build --project nirmal-core
```

BM-1's report in [`docs/stage1_runtime.md`](../docs/stage1_runtime.md) records that this command succeeded. It was not rerun for this documentation change.

## Windows delivery status

No Windows installer, Tauri bundle, or signed package exists yet. These instructions cover developer setup and building the Python core distribution only.
