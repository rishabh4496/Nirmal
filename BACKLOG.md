# Nirmal project backlog

Updated: 2026-12-29 (Asia/Calcutta)

This file tracks implementation and verification work. A task is `DONE` only after its code is inspected, its relevant checks pass, and its branch is merged into `main`. Real GPU inference, model availability, and release claims require observed runtime evidence; test doubles never qualify.

## Verified baseline checkpoint

- Core suite: `394 passed, 9 skipped` (`nirmal-core/.venv/Scripts/python.exe -m pytest -q`). Skips include unavailable verified upscale artifacts and Windows symlink privileges.
- Studio: `npm run typecheck` and `npm run build` passed.
- Tauri: `cargo check` passed; `cargo test` passed (`8 passed`).
- `processing_workers_ready` remains false. No real v2 restoration/upscale processing is represented as available.

## Work items

| ID | Status | Scope / acceptance evidence |
| --- | --- | --- |
| NIR-001 | PENDING | Connect API v2 durable jobs to a real processing dispatcher with startup recovery and lifecycle controls. Keep readiness false unless a usable real worker and selectable verified model are present. Add API integration tests for success and unavailable-worker behavior. |
| NIR-002 | PENDING | Complete the real Spandrel video upscale path from verified artifact load through frame windows, output verification, and publication. Do not add a fake product adapter or pin unknown artifact metadata. If no verified artifact is available locally, document the exact external dependency and leave readiness gated. |
| NIR-003 | PENDING | Add API v2 WebSocket subscription/event parsing and robust reconnect/cursor behavior in the Studio API client. Cover event contracts with tests and keep bearer tokens out of URLs/logs. |
| NIR-004 | PENDING | Wire real v2 batch/job state, stop/pause/resume, per-item progress, speed/ETA, and partial-output visibility into the Studio queue and telemetry UI without fabricated progress. |
| NIR-005 | PENDING | Close remaining Stage 3/4 dispatcher lifecycle findings: bounded assembly progress events, pause/cancel race handling, durable replacement recovery, and cleanup. Add regression tests for each behavior changed. |
| NIR-006 | PENDING | Review and finish the separate optional NeMo LLM/VLM LoRA module. Verify installed CLI/API behavior before integration; expose an honest capability/preflight boundary and keep it independent of video restoration adapters. |
| NIR-007 | PENDING | Finish Windows runtime bootstrap and packaging checks for the Tauri app and isolated Python core. Verify actual installer/portable outputs and document missing prerequisites rather than claiming release readiness. |
| NIR-008 | PENDING | Add a reproducible Stage 1–4 and upscaler benchmark harness/report that records real timings, quality metrics, memory, and artifact provenance. Do not publish comparisons without measured runs. |
| NIR-009 | PENDING | Build a non-mocked end-to-end API/Studio integration verification path for v2 jobs, telemetry, control, partial outputs, and safe output publication. Include a real inference run only when a verified model artifact and supported GPU/runtime are available. |
| NIR-010 | PENDING | Audit and implement the remaining model-hub provenance/import work: read-only Kukkiri weight discovery, SHA-256 and license evidence, and explicit selectable/unavailable states. Never copy weights into Git. |
| NIR-011 | PENDING | Verify and complete single-GPU and dual-GPU dispatch/resource guards on supported NVIDIA hardware; record actual hardware and measurements. No simulated GPU pass counts. |
| NIR-012 | PENDING | Complete final merge review, full regression/build gates, private repository/release state, and operator documentation. A release is complete only after artifacts and privacy are verified. |

## Worker slots

| Slot | Provider | Model | Task ID | Child thread ID | Status | Updated |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | pending | pending | — | — | EMPTY | 2026-12-29 |
| 2 | pending | pending | — | — | EMPTY | 2026-12-29 |
| 3 | pending | pending | — | — | EMPTY | 2026-12-29 |
| 4 | pending | pending | — | — | EMPTY | 2026-12-29 |
| 5 | pending | pending | — | — | EMPTY | 2026-12-29 |
| 6 | pending | pending | — | — | EMPTY | 2026-12-29 |
| 7 | pending | pending | — | — | EMPTY | 2026-12-29 |
| 8 | pending | pending | — | — | EMPTY | 2026-12-29 |
| 9 | pending | pending | — | — | EMPTY | 2026-12-29 |

## Blockers and external evidence

- No verified selectable upscaler model is currently recorded in the registry; the single Real-ESRGAN candidate lacks a pinned artifact revision/hash and cannot be enabled.
- No connected API v2 processing worker is ready. API v2 submission stays disabled in Studio.
- No real GPU inference benchmark has been run as part of this checkpoint.
- The current host's remaining token/quota counters are not exposed by T3; delegated terminal status and errors are the observable health signals.
