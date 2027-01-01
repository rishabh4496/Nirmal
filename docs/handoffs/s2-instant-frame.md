# Handoff: `s2-instant-frame` (SA-09-AG1A)

- **Branch / Worktree:** `t3/sa-09-ag1a-stage-2-two-tier-instant` (`F:\T3-worktrees\Nirmal\t3-2afee7bf-97b743c205800e39`)
- **Stage:** Stage 2 (`s2-instant-frame`, Pillar C §1–§3)
- **Status:** COMPLETE

## Owned Files Changed / Created
- [preview.py](file:///F:/T3-worktrees/Nirmal/t3-2afee7bf-97b743c205800e39/nirmal-core/nirmal/api/preview.py) — Two-Tier Progressive Temporal Instant Frame Engine v2, persistent warm VRAM preview session, 9–17 frame native-resolution ring buffer, full still-image support (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`), `/api/v2/preview/ws` binary WebSocket transport with monotonic `request_seq` atomic cancellation, and 2D raised-cosine ROI/brush feather blending via `nirmal.restore.roi`.
- [previewClient.ts](file:///F:/T3-worktrees/Nirmal/t3-2afee7bf-97b743c205800e39/nirmal-studio/src/lib/previewClient.ts) — Preserved all legacy HTTP preview exports and added `PREVIEW_WS_PATH`, `isStillImagePath`, `probeMediaPreview`, `encodeInstantFrameBinaryPacket`, `parseInstantFrameBinaryPacket`, and `InstantFrameSessionClient` (binary WS lifecycle, monotonic `nextRequestSeq()`, stale request drop/cancellation, progressive Tier 1 -> Tier 2 Blob object URLs with deterministic `URL.revokeObjectURL` cleanup, and graceful HTTP fallback).
- [compareRuns.ts](file:///F:/T3-worktrees/Nirmal/t3-2afee7bf-97b743c205800e39/nirmal-studio/src/lib/compareRuns.ts) — ReCast `runs.ts`-inspired Pinned Snapshot & Run-vs-Run comparison manager (`CompareRunSnapshot`, `CompareMode`, `createCompareRunsManager`) supporting Snapshot A/B pinning, `source_vs_live` / `snapshot_vs_live` / `snapshot_a_vs_b` mode resolution, bounded snapshot retention, and deterministic `URL.revokeObjectURL` cleanup on eviction, unpin, clear, and media switch.
- [test_instant_frame_ws_v2.py](file:///F:/T3-worktrees/Nirmal/t3-2afee7bf-97b743c205800e39/nirmal-core/tests/test_instant_frame_ws_v2.py) — Backend test suite for WS auth, binary framing, still-image probing/rendering, 9–17 frame native ring buffer caching, zero pre-downscaling, manual brush / ROI feathering, Tier 2 temporal LTX context, atomic `request_seq` cancellation, and fail-closed license gating.
- [instantFrameAndCompareRuns.test.ts](file:///F:/T3-worktrees/Nirmal/t3-2afee7bf-97b743c205800e39/nirmal-studio/tests/instantFrameAndCompareRuns.test.ts) — Frontend Node test suite covering legacy export preservation, still-image helpers, binary packet parsing/validation, `InstantFrameSessionClient` lifecycle/cancellation/URL revocation/HTTP fallback, and `createCompareRunsManager`.
- [s2-instant-frame.md](file:///F:/T3-worktrees/Nirmal/t3-2afee7bf-97b743c205800e39/docs/handoffs/s2-instant-frame.md) — This handoff report.

## Summary of Changes

### 1. Two-Tier Progressive Temporal Instant Frame Backend (`nirmal-core/nirmal/api/preview.py`)
- **Zero-touch router alignment with `app.py`:** `create_preview_router()` now returns a root `APIRouter` composing both the existing `/api/v1/preview/*` router and the additive `/api/v2/preview/ws` WebSocket endpoint without editing `app.py`.
- **Fail-closed WebSocket authentication:** `/api/v2/preview/ws` resolves the active `session_token` from `app.user_middleware` (`_SecurityMiddleware`) or an explicit `session_token` parameter and authenticates via `Authorization: Bearer <token>`, `X-Nirmal-Token`, or the v2 first-frame JSON auth handshake (`{"type": "auth", "protocol_version": 2, "token": "..."}` -> `{"type": "auth.ok", "session_id": "..."}`), closing with `1008` on missing/invalid tokens.
- **Video + Still Image support:** Added `SUPPORTED_STILL_IMAGE_EXTENSIONS`, `is_still_image_path()`, `_probe_still_image()`, and `_decode_still_image_native()` (EXIF-oriented RGB uint8 at 1:1 native resolution). Both `/api/v1/preview/probe` / `/api/v1/preview/frame` and `/api/v2/preview/ws` handle `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, and `.tiff` cleanly.
- **Persistent Warm VRAM Session & 9–17 Frame Native Ring Buffer:** Added `_WarmPreviewSession` and `_NativeTemporalRingBuffer` (default `9`, max `17` frames centered around the playhead `[t-8 ... t ... t+8]`, or 1 native frame for still images). Input frames are **never** pre-downscaled or JPEG-degraded before mosaic/blur detection or specialist inference. `/api/v1/preview/unload` releases both `_CACHE` and `_WARM_SESSION`.
- **Binary WebSocket framing & Monotonic `request_seq` cancellation:**
  - Deterministic wire framing: `[4-byte big-endian uint32 JSON header length][UTF-8 InstantFrameWsResponseHeader JSON][raw WebP Q96/lossless or PNG bytes]`.
  - `_WsPreviewSessionState` tracks monotonic `request_seq` per connection; newer requests atomically trip cancellation flags checked between decoded frames, coverage/ROI steps, Tier 1, Tier 2, and encoding, emitting `preview.cancelled` for superseded or stale requests without wasting GPU cycles.
  - **Tier 1 (`tier: 1`):** Fast interactive pass on active coverage (`auto_spans`, `manual_brush`, or `full_frame`) using `nirmal.restore.roi` 2D raised-cosine feather compositing (CUDA tensor path when CUDA is active) + live `gpu_rung` from `probe_gpu_preflight()`.
  - **Tier 2 (`tier: 2`):** Full spatio-temporal pass over the native 9–17 frame temporal window (or full still image) with lossless WebP/PNG output for smooth cross-fade.

### 2. Binary WebSocket Frontend Client (`nirmal-studio/src/lib/previewClient.ts`)
- Preserved 100% of existing exports, constants, types, and HTTP preview functions.
- Added `PREVIEW_WS_PATH = '/api/v2/preview/ws'`, `STILL_IMAGE_EXTENSIONS`, `isStillImagePath()`, `probeMediaPreview()`, `encodeInstantFrameBinaryPacket()`, `parseInstantFrameBinaryPacket()`, and `InstantFrameSessionClient`.
- `InstantFrameSessionClient` connects without placing credentials in URLs, authenticates via v2 JSON handshake, enforces monotonic `nextRequestSeq()`, drops stale frames without allocating object URLs, revokes superseded per-tier Blob URLs deterministically (and on `close()`/`dispose()`), redacts session tokens in error strings, and falls back gracefully to HTTP `renderPreviewFrame` on unexpected non-1008 WebSocket closes.

### 3. Pinned Snapshot & Run-vs-Run Compare Manager (`nirmal-studio/src/lib/compareRuns.ts`)
- Implemented `createCompareRunsManager` with `CompareRunSnapshot`, `CompareMode` (`source_vs_live` | `snapshot_vs_live` | `snapshot_a_vs_b`), Slot A / Slot B pinning, `resolveComparePair()`, bounded snapshot retention, and deterministic `URL.revokeObjectURL` cleanup on eviction, unpin, clear, media switch (`setActiveMedia`), and disposal.

## Verification Commands, Exit Codes & Measured Results

1. **Python Syntax Compile (`py_compile`):**
   ```powershell
   & "F:\Nirmal\.venv\Scripts\python.exe" -m py_compile nirmal-core/nirmal/api/preview.py nirmal-core/tests/test_instant_frame_ws_v2.py
   ```
   - **Exit code:** `0`

2. **Backend Pytest Suite (against worktree `nirmal-core` on NVIDIA GeForce RTX 4070 / `RUNG_2_TORCH_COMPILE_OR_ORT_CUDA`):**
   ```powershell
   $env:PYTHONPATH = "$PWD\nirmal-core"; & "F:\Nirmal\.venv\Scripts\python.exe" -m pytest -q nirmal-core/tests/test_instant_frame_ws_v2.py nirmal-core/tests/test_preview_api.py nirmal-core/tests/test_preview_lifecycle_smoke.py nirmal-core/tests/test_preview_media_and_instant.py
   ```
   - **Exit code:** `0`
   - **Result:** `52 passed, 1 skipped, 1 warning in 9.48s` (the 1 skip is the existing optional local Spandrel weights check in `test_preview_api.py`).

3. **Frontend Node Test Suite (`nirmal-studio/tests/instantFrameAndCompareRuns.test.ts`):**
   ```powershell
   Set-Location nirmal-studio; node --test tests/instantFrameAndCompareRuns.test.ts
   ```
   - **Exit code:** `0`
   - **Result:** `11 passed, 0 failed, 4 suites (154.58ms)`.

4. **Strict TypeScript Check (`tsc --noEmit` via TypeScript 7.1.2):**
   - Verified `src/lib/previewClient.ts`, `src/lib/compareRuns.ts`, `src/lib/telemetry_types.ts`, `src/components/ProStudioWorkspace.tsx`, and `src/components/TopBarGpuPill.tsx` against `nirmal-studio/tsconfig.json` (resolving `node_modules` from `F:/Nirmal/nirmal-studio/node_modules`).
   - **Exit code:** `0` (0 TypeScript errors).

## Notes for Stage 3 Integrators (`SA-03-CLAUDE2A`, `SA-04-CLAUDE2B`)
- `OpticalStage` / `CompareOverlay` can instantiate `InstantFrameSessionClient` from `src/lib/previewClient.ts` and `createCompareRunsManager()` from `src/lib/compareRuns.ts` directly.
- When pinning an `InstantFrameDelivered` result into `compareRuns.pinSnapshot(...)`, pass its `blob`: `compareRuns.ts` mints an independent owned object URL so live scrubber URL revocation inside `InstantFrameSessionClient` never invalidates a pinned Snapshot A/B.
- No lockfiles (`docs/.gpu_bench.lock`) were left on disk, and zero files outside the 6 owned paths were modified.
