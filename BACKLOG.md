# Nirmal project backlog

Updated: 2026-12-29T21:38:45+05:30 (Asia/Calcutta)

This backlog records implementation and evidence. `DONE` means the scoped code is merged and its real checks passed. A test fixture or a CUDA matmul smoke does not count as video inference or performance evidence.

## Verified checkpoint

- Main: `08c5aad` (`docs: record verified telemetry integration`).
- Core + repository integration suite, before this UI-only merge: `865 passed, 13 skipped, 64 warnings in 56.72s`; the same core source includes the checkpoint-hash fix at `3a9ec0b`.
- Subtitle engine focused tests after the hash fix: `25 passed`.
- Studio after NIR-021 integration: `npm test` `71 passed`; `npm run typecheck` passed; `npm run build` passed (489 modules).
- Tauri: `cargo test --locked` `13 passed`.
- NVIDIA RTX 4070 CUDA runtime smoke passed earlier (`torch 2.14.0+cu130`), but no Nirmal model/video inference ran.
- Read-only inspection of `F:\kukkiri\models` found the complete Kiyo LTX v1.2 inventory. All 11 artifacts in Nirmal's pinned Kiyo LTX registry (including detector, restorer, transformer, VAE, prompt, LoRA, and ONNX exports) matched expected byte counts and SHA-256 values. Registry `license_status` remains `unverified` because the checked-in Kukkiri sources conflict and do not bind an artifact-scoped license to these hashes; no inference ran.
- Benchmark harness: `85 passed`; records remain gated and no Nirmal-vs-Kukkiri or real media timings were measured.
- `processing_workers_ready` remains false. Production has no bound v2 executor and no verified selectable restoration/upscaler artifacts.
- NSIS/MSI and portable ZIP currently in build output predate current main. They are unsigned and must be rebuilt; installed first-run, read-only MSI startup, and clean-machine checks are outstanding.

## Work items

| ID | Status | Current evidence / remaining work |
| --- | --- | --- |
| NIR-001 | BLOCKED | Capability response details missing executor/scanner/restore/upscale/subtitle/verifier/muxer/scheduler bindings. Local Kiyo LTX artifacts match all 11 byte/hash pins but remain license-unverified, so no model is eligible for selection and readiness stays false until artifact-scoped licensing and production bindings exist. |
| NIR-002 | BLOCKED | Spandrel engine code and contract tests exist. No eligible, pinned, license-verified upscaler artifact is available; no real upscaler inference. |
| NIR-003 | DONE | Typed API v2 WebSocket parsing/subscription and cursor handling merged and covered by Studio contract tests. |
| NIR-004 | PARTIAL | Queue, controls, telemetry display and progress truthfulness tests exist. No live processing events from a production worker. |
| NIR-005 | DONE | Dispatcher shutdown cancellation fixes merged; current full suite passed. The late-cancel regression keeps the cancellation blocked through close timeout and checks worker/slot ownership before releasing it. |
| NIR-006 | BLOCKED | NeMo adapter/planner guardrails exist; real optional training cannot run without supported Docker/WSL/NVIDIA container runtime and cached image. |
| NIR-007 | IN_PROGRESS | Independent review reproduced first-run bootstrap mutation of the hashed core (relaunch fails; read-only MSI bootstrap fails). Review also found inherited `UV_*`/`PYTHON*`/`PIP_*` settings and `NIRMAL_SUBTITLE_MODEL_ROOT` can leak into packaged runtime. Isolated P0 fix worker active; installers are stale. |
| NIR-008 | PARTIAL | Reproducible harness and schema tests pass. No real stage benchmark or head-to-head Kukkiri result. |
| NIR-009 | DONE | Startup cleanup preserves primary errors and records cleanup failure; integrated tests pass. |
| NIR-010 | DONE | Iterative Kukkiri model traversal and lease fixes merged and tested. |
| NIR-011 | PARTIAL | Scheduler/resource guards and RTX 4070 plumbing evidence exist. RTX 3060 6 GB, dual-GPU contention and production inference remain unverified. |
| NIR-012 | IN_PROGRESS | Installer construction works from the earlier source revision, but package is unsigned/stale and no clean installed launch/uninstall is verified. |
| NIR-013 | PARTIAL | Pinned multilingual faster-whisper engine and fail-closed provenance checks exist. Readiness now rehashes pinned checkpoint bytes on every check; focused 25 tests and full suite pass. No subtitle weights or actual transcription/translation inference. |
| NIR-014 | PARTIAL | Subtitle batch/API/persistence and stop dispatch contract merged, with tests. No production executor invokes the engine or produces final/partial assembled output. |
| NIR-015 | PARTIAL | Studio subtitle controls/modes/templates/skip-state parsing integrated from reviewed branch. 62 Studio tests, typecheck and build pass. UI gates submission while workers/model are unavailable; full three-operation combined execution is still unsupported by backend. |
| NIR-016 | PARTIAL | Distinct animated Studio theme and responsive/reduced-motion behavior are merged. No claim of a completed 3D production workstation or end-to-end processing UI. |
| NIR-017 | IN_PROGRESS | Independent review found paused-stop resumability, resume idempotency, stopped/cancelled status, interrupted-part reconciliation, post-stop part creation, GPU guard and partial-output contract gaps. Isolated lifecycle/RFC remediation worker active. |
| NIR-018 | PARTIAL | Stage 4 evidence-gated driver/harness tests are merged. No real verified frames or production mux assembly is connected. |
| NIR-019 | DONE | Ambiguous Kukkiri artifact license/provenance gates fail closed; direct RF-DETR gate test and conflict documentation merged. Local Kiyo detector/restoration/LTX bytes match registry pins but remain non-selectable until artifact-scoped license evidence resolves the conflict. |
| NIR-020 | DONE | Stale broad license claims and local artifact claims corrected; tests and independent review passed. |
| NIR-021 | DONE | Merged as `b34051f`. Stage telemetry uses real event contracts, clears stale/cross-stage samples, expires stalled ETA/FPS, keeps ETA units consistent, and exposes component-level pipeline blockers. Main verification: Studio `71 passed`, typecheck and build passed. |

## Current workers

Provider quota counters are not exposed. Two isolated worktree workers are active; NIR-021 is merged and verified.

| Slot | Provider/model | Scope | Task ID | Child thread ID | Status | Updated |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | codex_2 / gpt-6-luna (xhigh) | NIR-017 lifecycle semantics, regression tests, RFC correction | `node:delegated-task:command%3Amcp%3Adaf8dbc2-f729-4a45-ad57-425c97aff9c7%3Adelegate-task%3A84512d49-dcb7-4f24-80d5-6c5113b919c7` | `thread:delegated-task:command%3Amcp%3Adaf8dbc2-f729-4a45-ad57-425c97aff9c7%3Adelegate-task%3A84512d49-dcb7-4f24-80d5-6c5113b919c7` | running | 2026-12-29T21:20+05:30 |
| 2 | codex_2 / gpt-6-luna (xhigh) | NIR-007 immutable packaged core bootstrap and hash regression | `node:delegated-task:command%3Amcp%3Adaf8dbc2-f729-4a45-ad57-425c97aff9c7%3Adelegate-task%3Ac5fd27fd-833a-4d46-b756-a4778c9e0ba8` | `thread:delegated-task:command%3Amcp%3Adaf8dbc2-f729-4a45-ad57-425c97aff9c7%3Adelegate-task%3Ac5fd27fd-833a-4d46-b756-a4778c9e0ba8` | running | 2026-12-29T21:27+05:30 |
| 3 | antigravity / gemini-helium (high) | NIR-021 truthful adaptive telemetry, capability detail and regression tests | `node:delegated-task:command%3Amcp%3Adaf8dbc2-f729-4a45-ad57-425c97aff9c7%3Adelegate-task%3Ad6557364-25a6-40fd-b08c-1f7052e15027` | `thread:delegated-task:command%3Amcp%3Adaf8dbc2-f729-4a45-ad57-425c97aff9c7%3Adelegate-task%3Ad6557364-25a6-40fd-b08c-1f7052e15027` | merged as `b34051f`; 71 Studio tests/typecheck/build passed | 2026-12-29T21:35+05:30 |

The rish.royal Gemini Helium workers for review have completed. Their findings are recorded in this thread; new Antigravity work will use `providerInstanceId=antigravity`, `model=gemini-helium`, `thought_level=high`.

### Latest independent NIR-007 review

The completed Gemini Helium review independently reproduced the P0 bootstrap mutation in a staged payload: 93 files were added under the staged core, its digest stopped matching the manifest, and the asset validator rejected the result. A read-only staged core also failed bootstrap while creating `nirmal_core.egg-info`. It confirmed current MSI/NSIS/portable artifacts predate current main and cannot serve as release evidence. Additional review items include denylisting `NIRMAL_SUBTITLE_MODEL_ROOT` and isolating inherited package/runtime variables. The active NIR-007 worker is addressing the immutable-core P0 and targeted regression; remaining environment-isolation items need integration review after its result.

## Release and product blockers

1. No production v2 executor connects the UI/API to the restore, upscale, subtitle, verifier, and mux stages.
2. No eligible verified upscaler or restoration weights are available; subtitle weights are absent too.
3. Subtitle/restore/upscale combined API contract still lacks the full restore-then-upscale-plus-subtitle path.
4. V2 stop/resume/part reconciliation and partial assembly semantics are under remediation; no partial output is produced by a real worker.
5. Packaged bootstrap must stop mutating its hash-pinned source; clean installed launch on both NSIS and MSI is not yet proven.
6. Benchmark harness tests are not application measurements; no real Kukkiri comparison or model quality evidence exists.
7. No private release asset has been signed or published.
