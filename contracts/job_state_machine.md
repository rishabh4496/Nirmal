# Nirmal job and stage state contract

**Owner:** Main orchestrator
**Status:** Frozen contract for subsequent implementation work
**Runtime binding:** Not yet imported by the API, executor, or Studio

## State vocabularies

`CanonicalJobState` is the normalized UI/domain vocabulary from `AGENTS.md`:

```text
IDLE | QUEUED | PROBING | DETECTING | RECONSTRUCTING | UPSCALING | MUXING |
PAUSED | STOPPING | CANCELLING | CANCELLED | DONE | FAILED
```

`STOPPING` is an explicit API v2 projection extension for the non-destructive
graceful Stop operation. It is not the `CANCELLING` state and does not imply
discarding work.

The API and SQLite wire/storage values are versioned and remain authoritative:

- **v1 job state:** `queued`, `probing`, `scanning`, `restoring`, `verifying`,
  `assembling`, `paused`, `cancelling`, `completed`, `failed`, `cancelled`.
- **v1 stage:** `scan`, `restore`, `verify`, `assemble`.
- **v2 job state:** `queued`, `probing`, `scanning`, `restoring`, `verifying`,
  `upscaling`, `output_verifying`, `assembling`, `paused`, `stopping`, `stopped`,
  `cancelling`, `completed`, `failed`, `cancelled`.
- **v2 stage:** `scan`, `restore`, `verify`, `upscale`, `assemble`, `output_verify`.
- **v2 part state:** `queued`, `processing`, `finalizing`, `ready`,
  `partial_ready`, `failed`.

Do not rename, collapse, or rewrite persisted v1/v2 values to make them look like
the canonical domain names. API version-specific values must remain observable.

## Canonical projection

| Persisted value | Canonical `job_state` |
| --- | --- |
| no persisted job | `IDLE` |
| `queued` | `QUEUED` |
| `probing` | `PROBING` |
| `scanning` | `DETECTING` |
| `restoring` | `RECONSTRUCTING` |
| `verifying` | `RECONSTRUCTING` |
| `upscaling` | `UPSCALING` |
| `output_verifying`, `assembling` | `MUXING` |
| `paused` | `PAUSED` |
| `stopping` | `STOPPING` plus `run_control_state=stopping` |
| `cancelling` | `CANCELLING` plus `run_control_state=none` |
| `stopped` | `PAUSED` plus `run_control_state=stopped` |
| `completed` | `DONE` |
| `cancelled` | `CANCELLED` |
| `failed` | `FAILED` |

`run_control_state` is required alongside canonical `job_state` for v2 Stop
semantics. A stopped run is terminal for that attempt, retains committed usable
parts, and may be resumed from a durable checkpoint. It is not cancellation and
must not be presented as `CANCELLED`. Snapshot and event consumers must retain
the original persisted value and derive the canonical projection without
discarding fields.

## Transition and stage rules

- A newly accepted job starts `queued`; only an admitted executor may advance it.
- Active work follows the mode-specific stage plan. The common v2 order is
  `scan → restore → verify → upscale → assemble → output_verify`; a skipped
  stage must carry a persisted reason. Restore-only and upscale-only plans follow
  `docs/nirmal_rfc_v2_upscaler.md`.
- Pause records a resumable checkpoint and enters `paused`. Resume validates job,
  settings, input, stage/attempt, part/window and artifact identity before
  dispatching from that checkpoint.
- Stop first prevents new parts, then drains owned work to a safe boundary,
  retains committed parts, and persists the `stopped` result. Cancel is a
  separate v1 operation with the `cancelling → cancelled` lifecycle. The v2
  `/cancel` route is a compatibility alias for graceful Stop and follows
  `stopping → stopped`; it does not produce a cancellation transition.
- Completion is published only after worker ownership ends, output evidence and
  cleanup decisions are durable, and required output verification passes.
- Failure retains typed error details and must not publish unverified output or
  mark a part ready.
- Startup recovery treats durable state as authoritative and follows the v2 RFC;
  it does not claim a restarted worker is still running.

## Readiness boundary

Service readiness is not processing readiness. API health reports local service
status alongside live 4-Rung GPU preflight (`RUNG_1_TENSORRT_RTX` through
`RUNG_4_DIAGNOSTIC_CPU`) and per-mode readiness. Submission remains fail-closed
when required verified weights or GPU runtimes are absent, and silent CPU
fallback is forbidden when a healthy CUDA GPU is present.

## Revamp v2 Verification & Coverage Policy

- **Non-destructive verification default (`telemetry_only`, `strict_auto_revert=false`):**
  Stage 3 verification computes span quality metrics and attaches review badges
  to the timeline/job result, without silently discarding restored spans or
  reverting them to degraded source frames unless `strict_auto_revert=true` is
  explicitly requested.
- **Coverage modes:** Jobs and Instant Frame requests declare one of
  `auto_spans`, `manual_brush`, or `full_frame`.
- **Instant Frame WebSocket:** `/api/v2/preview/ws` uses monotonic
  `request_seq: uint64` cancellation with two-tier progressive output
  (`tier: 1` fast pass, `tier: 2` 9-to-17-frame temporal pass).
- **VRAM tiers:** Legacy canonical tiers (`TIER_6GB_RTX3060`, `TIER_12GB_RTX4070`)
  are preserved alongside revamp v2 capacity tiers (`TIER_8GB`, `TIER_12GB`,
  `TIER_16GB`, `TIER_24GB_PLUS`) for resident model pool budgeting.
