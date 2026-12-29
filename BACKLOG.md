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
| NIR-006 | DONE | NeMo plans now require both a ready container runtime and the requested image to be cached; unsafe adapter paths are rejected and docs distinguish observed help output from unverified NeMo container flags/configs. Merged as `67eeb29`; post-merge focused tests: `69 passed, 1 skipped`; worker full-core suite: `400 passed, 9 skipped`. Live training remains externally blocked on Docker, WSL, NVIDIA container runtime, and a pinned image. |
| NIR-007 | PENDING | Finish Windows runtime bootstrap and packaging checks for the Tauri app and isolated Python core. Verify actual installer/portable outputs and document missing prerequisites rather than claiming release readiness. |
| NIR-008 | PENDING | Add a reproducible Stage 1–4 and upscaler benchmark harness/report that records real timings, quality metrics, memory, and artifact provenance. Do not publish comparisons without measured runs. |
| NIR-009 | PENDING | Build a non-mocked end-to-end API/Studio integration verification path for v2 jobs, telemetry, control, partial outputs, and safe output publication. Include a real inference run only when a verified model artifact and supported GPU/runtime are available. |
| NIR-010 | PENDING | Add a read-only Kukkiri weight discovery service that inventories configured/install roots and hashes local files without copying them or asserting unverified license/provenance. Expose candidates as unverified until pinned metadata is supplied. Never copy weights into Git. |
| NIR-011 | PENDING | Verify and complete single-GPU and dual-GPU dispatch/resource guards on supported NVIDIA hardware; record actual hardware and measurements. No simulated GPU pass counts. |
| NIR-012 | PENDING | Complete final merge review, full regression/build gates, private repository/release state, and operator documentation. A release is complete only after artifacts and privacy are verified. |

## Worker slots

| Slot | Provider | Model | Task ID | Child thread ID | Status | Updated |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | claudeAgent | claude-haiku-5-5 (high) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A631ccb90-745f-4b6c-a0fc-b5afb30e263b` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A631ccb90-745f-4b6c-a0fc-b5afb30e263b` | RUNNING (NIR-005) | 2026-12-29T13:44:17+05:30 |
| 2 | claudeAgent | claude-haiku-5-5 (high) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A7fdc0c49-0953-4d8d-b44f-bca878ac2ac0` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A7fdc0c49-0953-4d8d-b44f-bca878ac2ac0` | RUNNING (NIR-010) | 2026-12-29T13:51:35+05:30 |
| 3 | codex_2 | gpt-6-luna (xhigh) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A12dde8e9-f763-41b0-af21-1340841a218b` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A12dde8e9-f763-41b0-af21-1340841a218b` | RUNNING (NIR-001) | 2026-12-29T13:45:03+05:30 |
| 4 | codex | gpt-6-luna (xhigh) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3Aeddcbf69-88ad-4bbe-ad8d-59a37a702761` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3Aeddcbf69-88ad-4bbe-ad8d-59a37a702761` | RUNNING (NIR-002) | 2026-12-29T13:45:24+05:30 |
| 5 | antigravity | gemini-helium (high) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3Adf089069-a346-4504-82cc-b82737181560` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3Adf089069-a346-4504-82cc-b82737181560` | RUNNING (NIR-003) | 2026-12-29T13:45:46+05:30 |
| 6 | antigravity | gemini-helium (high) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3Abf1be961-0309-42c6-8953-0f4c13e8bd90` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3Abf1be961-0309-42c6-8953-0f4c13e8bd90` | RUNNING (NIR-004) | 2026-12-29T13:46:12+05:30 |
| 7 | antigravity | gemini-helium (high) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A713c9cbb-0256-495f-bcad-cf26c1dbbe3a` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A713c9cbb-0256-495f-bcad-cf26c1dbbe3a` | RUNNING (NIR-007) | 2026-12-29T13:46:32+05:30 |
| 8 | opencode | opencode/deepseek-v4.1-flash-free (high) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3Ad1b6cfca-d881-46fd-88d5-bef8c4c4035f` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3Ad1b6cfca-d881-46fd-88d5-bef8c4c4035f` | RUNNING (NIR-008) | 2026-12-29T13:46:50+05:30 |
| 9 | opencode | opencode/deepseek-v4.1-flash-free (high) | `node:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A7c98b164-0e3a-4684-bd51-8e2430706702` | `thread:delegated-task:command%3Amcp%3A1726b8f6-cfcf-476b-93bd-c52dcb09d431%3Adelegate-task%3A7c98b164-0e3a-4684-bd51-8e2430706702` | RUNNING (NIR-009) | 2026-12-29T13:47:17+05:30 |

## Blockers and external evidence

- No verified selectable upscaler model is currently recorded in the registry; the single Real-ESRGAN candidate lacks a pinned artifact revision/hash and cannot be enabled.
- No connected API v2 processing worker is ready. API v2 submission stays disabled in Studio.
- No real GPU inference benchmark has been run as part of this checkpoint.
- The current host's remaining token/quota counters are not exposed by T3; delegated terminal status and errors are the observable health signals.
- Provider steering recorded 2026-12-29: new Antigravity/Gemini workers use `antigravity_antigravity_premlata` with the advertised `gemini-helium` model. Existing workers retain their launch-time provider; their work is not migrated mid-run.
