# Nirmal agent operating rules

## Safety and evidence
- Preserve existing working features, uncommitted changes, model files, and user data. Never wipe or restart the project.
- Do not change source code until Phase 0, Phase 1, and Phase 1.5 are green and the shared contracts are frozen.
- Do not weaken or delete tests, substitute mocked inference, or report a result without its actual command and output.
- Before proposing a merge, run a cleanup pass and record changed files, exact commands, exit codes, and measured results.
- Each worker owns an isolated worktree and an exclusive file scope. Shared IPC, state, frame, and telemetry contracts are owned only by the lead.
- Windows process, GPU, and media behavior must be verified on Windows. Never pass live CUDA tensors, open handles, or unpicklable closures across process boundaries.

## Canonical domain terms
- job_state: IDLE | QUEUED | PROBING | DETECTING | RECONSTRUCTING | UPSCALING | MUXING | PAUSED | CANCELLING | CANCELLED | DONE | FAILED
- API v2 adds `STOPPING` for graceful, non-destructive Stop; it is not cancellation.
- mosaic_mask: per-frame binary or confidence mask for pixelated or smeared regions.
- skip_bypass: lossless passthrough for frames below the mosaic threshold.
- hysteresis_window: temporal smoothing window that prevents one-frame boundary flicker.
- vram_tier: TIER_12GB_RTX4070 or TIER_6GB_RTX3060.
- telemetry_frame: structured heartbeat with current and average FPS, VRAM, stage and overall progress, ETA, skipped and reconstructed frame counts, bottleneck, and worker PID.
- error_envelope: typed non-crashing error with code, stage, recoverability, message, remediation, and trace ID.

## Windows invariants
- All worker entry points must guard with if __name__ == "__main__": and call multiprocessing.freeze_support().
- Cancellation and shutdown must clean up the full child process tree, including FFmpeg and inference workers.
- Between model stages, explicitly release model and GPU allocations and verify the RTX 3060 profile does not exceed its configured memory cap.
- Validate frame count, timestamps, audio duration, color metadata, and clean process exit from real media runs.
- Keep offline execution local: no cloud APIs, uploads, or paid inference services.

## Phase gates
- Phase 0 is pickup and safety setup.
- Phase 1 is a read-only handler and integration audit.
- Phase 1.5 freezes shared contracts and provisions worktrees.
- Phase 2 source edits are blocked until those gates pass.
- Frozen contract owners and references: `contracts/ipc_schema.json`, `contracts/pipeline_types.py`, `nirmal-studio/src/lib/telemetry_types.ts`, and `contracts/job_state_machine.md`; only the lead may change them.
- Version-specific persisted states and event envelopes remain authoritative. The canonical `job_state` is a projection; consumers must retain the original v1/v2 value and the separate v2 `run_control_state` for Stop semantics.
- `TelemetryFrame` and `ErrorEnvelope` define shared shapes, not proof of a live worker or producer. Keep service readiness distinct from processing readiness.
