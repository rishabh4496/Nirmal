# Nirmal Core

The Nirmal Core package hosts the local authenticated HTTP and WebSocket service,
SQLite job persistence, and runtime capability reporting for Nirmal Studio.

Stage 1 provides the service and durable queue only. Video scanning, model
inference, verification, and muxing are added in later stages; accepted jobs remain
queued while the stage workers are unavailable.

Create the isolated environment from the repository root with:

```powershell
uv sync --project nirmal-core --locked --extra detect --extra video --extra cuda-windows
```

Run the real HTTP/WebSocket smoke check from the repository root with:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_core.py
```
