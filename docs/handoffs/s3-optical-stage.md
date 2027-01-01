# s3-optical-stage — SA-03-CLAUDE2A handoff

Branch: `t3/sa-03-claude2a-stage-3-opticalstage` (base `8d79d2d`). Status: implementation complete, not yet integrated with the sibling Stage 3 branches.

## Delivered

| File | LOC | Role |
|---|---|---|
| `src/stage/OpticalStage.tsx` | 169 | Viewer composition (video and still image) |
| `src/stage/useInstantFrameBridge.ts` | 284 | Instant Frame session ⇄ stores |
| `src/stage/viewport.ts` | 227 | Pan/zoom via CSS variables in RAF |
| `src/stage/StageChrome.tsx` | 126 | Instant Frame HUD, viewer toolbar |
| `src/stage/{useMediaSource,useVideoSync,useCompareRuns,useSpanManifest}.ts` | 56–101 | Source URL, video sync, snapshots, span manifest |
| `src/stage/{transport,paintStrokes,diagnostics,baseStyles}.ts` | 67–146 | Shared helpers |
| `src/stage/SpanTrack.tsx` | 152 | Magnetic scrubber, heatmap, trim handles |
| `src/compare/CompareOverlay.tsx` | 236 | Split curtain, loupe |
| `src/paint/{PaintSurface,PaintBar,CropFrame}.tsx` | 169 / 67 / 115 | Brush, controls, region box |
| `src/editor/TimelineStrip.tsx` | 152 | Bottom dock |
| `src/jobs/StageSteps.tsx` | 71 | Pipeline pills |
| `src/drawers/{ProblemFinder,LiveTerminal}Drawer.tsx` | 65 / 126 | Drawers |

No forbidden path was edited.

## Integration notes

### Shell (SA-01)
- Set `stageStore.activeMedia` (`id`, `path`, `mediaKind`, `width`, `height`, `fps`, `frameCount`). The stage resets the playhead, spans, strokes, crop and preview once per new `id`; do not reset them elsewhere.
- Mount `OpticalStage`, `TimelineStrip`, `ProblemFinderDrawer` and `LiveTerminalDrawer`. The strip only calls `onSelectDrawer`; the shell decides which drawer is open.
- The components read `connection` fields, so a new object with the same endpoint does not restart the session.
- `trimInFrame` / `trimOutFrame` are written to `timelineStore`. Nothing submits them to a job yet.

### Stores, deck and queue (SA-04)
- `stageStore.cropBox` is `[x0, y0, x1, y1]`. The core's `roi_box` is `[x, y, width, height]`. The preview bridge converts; **job submission must convert too.**
- The bridge clears `telemetryStore.isInferring` only if it set it. If a queue job also writes the flag during a preview, the preview finishing will clear it.
- Span include/exclude is persisted with `patchJobSpan` only when a `queueStore.batches` item for the same input has a v1 span manifest. Otherwise it is local: it suppresses the preview for that span and **does not affect export**.
- Problem Finder shows `telemetryStore.problems` plus items derived from GPU preflight, VRAM, preview errors, proxy notices, batch item errors and spans.
- `data-testid` values from the stubs are kept.

### Styles (SA-02)
- `src/stage/baseStyles.ts` injects fallback styles. Visual rules use `:where()` (zero specificity), so any unlayered class rule overrides them.
- Plain class rules there are structural (world transform, layers, clip-paths, dividers, track). Override with care.
- Hooks: `.op-hud`, `.op-toolbar`, `.op-paint-bar`, `.op-glass`, `.op-btn`, `.op-step`, `.op-track`, `.op-span[data-kind]`, `.op-drawer`, `.op-problem`, `.op-log-line`, `--op-mode-accent`.

## Choices made where the brief was open
- `stageStore.zoom` is device pixels per source pixel (1 = true 100%).
- "Magnetic" brush: the brush rim snaps to frame and region-box edges; Alt disables. No detected-ROI geometry reaches the UI, so it cannot snap to detections.
- Propagated strokes cover the selected or containing span, otherwise the trim range.
- `non_commercial_accepted` is sent from `licenseAccepted()`, as the current app does.
- No preview is requested in `convert_subtitles` mode, during playback, or inside an excluded span.

## Verification (Windows, run from `nirmal-studio/` with a temporary `node_modules` junction, since removed)

| Command | Exit | Result |
|---|---|---|
| `npm run typecheck` | 0 | no errors |
| `npm run build` | 0 | built. The legacy `App.tsx` does not import these components, so see the next row |
| `vite build --config .qa-harness/vite.config.ts` (temporary) | 0 | 53 modules, production bundle of the new components |
| `npm test` | 0 | 338 pass, 0 fail. No existing test covers the new components |

### Browser smoke test
Temporary Vite harness (deleted) in headless/automated Chromium against the real `nirmal.api.server` from `F:\Nirmal\.venv`, with generated `testsrc2` media and an **empty models root**.

- WebSocket auth, Tier 1 then Tier 2 delivery for video and still image; Tier 1 only while scrubbing; `[1,2]` on release.
- Real error replies shown in the HUD and Problem Finder (`model_weights_missing`, `non_commercial_acceptance_required` before the license flag fix).
- Stroke payloads and the converted ROI accepted by server validation.
- Cursor-anchored wheel zoom, 100% preset, middle-drag and space-drag pan, split drag, A vs B, loupe, brush/eraser/magnet, crop drag, keyboard transport, span jump/exclude, media switching, terminal stream.
- React Profiler: 1 commit per component over 1 s of playback (22 frames); timeline strip 0 commits over 60 scrub moves; 0 commits during a wheel gesture. The stage subtree committed 38 times over that scrub (13 preview requests; HUD and preview updates).

Successful previews used `manual_brush` with no strokes, which returns the source frame without running a model.

## Not verified
- Real restoration output (no model weights loaded; no GPU benchmark run, so `.gpu_bench.lock` was not taken).
- Tauri/WebView2 shell, including `convertFileSrc` still images and the CSP.
- Touch pinch, 120 Hz frame pacing, HTTP fallback path, span `PATCH` against a real job.
- Appearance with SA-02's stylesheets and layout inside SA-01's shell.

## Known limits
- A transcoded playback proxy is at most 1280 px, so the **source** side is not native resolution for those codecs. Preview frames are.
- In a plain browser, still images load through the core's 1280 px decode; the desktop shell uses the original file.
- HTTP fallback has no coverage mode or brush mask; the HUD says so when it is used.
