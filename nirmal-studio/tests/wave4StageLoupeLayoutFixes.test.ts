/**
 * Wave 4 stage, loupe, video-sync, splash and layout fixes. Pure helpers and stores run directly. Component
 * wiring and CSS cannot load under Node's type stripping (no JSX), so they are checked against their source,
 * the same way the earlier wave suites guard component wiring.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, it } from 'node:test'

import { frameAtTime } from '../src/stage/useVideoSync.ts'
import { clampTrimIn, clampTrimOut } from '../src/stage/transport.ts'
import { INITIAL_TELEMETRY_STATE, telemetryActions, telemetryStore } from '../src/stores/telemetryStore.ts'

const root = fileURLToPath(new URL('../', import.meta.url))
const read = (file: string) => readFileSync(join(root, file), 'utf8')
const lineCount = (file: string) => read(file).split('\n').length

describe('W4-UI-02: playhead frame boundaries tolerate a microsecond', () => {
  it('maps a time a hair under a frame boundary onto that frame', () => {
    assert.equal(frameAtTime(0.99999999, 24, 100), 24)
    assert.equal(frameAtTime(1, 24, 100), 24)
    assert.equal(frameAtTime(0.5, 24, 100), 12)
  })

  it('still clamps to the frame bound and the zero floor', () => {
    assert.equal(frameAtTime(99, 24, 48), 47)
    assert.equal(frameAtTime(-0.000001, 24, null), 0)
  })

  it('applies the same epsilon to the trim-out check in the playback tick', () => {
    const src = read('src/stage/useVideoSync.ts')
    assert.match(src, /const FRAME_EPSILON = 1e-6/)
    assert.match(src, /const exact = video\.currentTime \* fps \+ FRAME_EPSILON/)
  })
})

describe('W4-UI-07: trim handles keep at least a one-frame range', () => {
  it('keeps a trim-in one frame before the out point on a multi-frame clip', () => {
    assert.equal(clampTrimIn(90, 40, 240), 39)
    assert.equal(clampTrimIn(12, 40, 240), 12)
    assert.equal(clampTrimIn(5, 0, 240), 0)
  })

  it('keeps a trim-out one frame after the in point and inside the clip', () => {
    assert.equal(clampTrimOut(10, 40, 240), 41)
    assert.equal(clampTrimOut(300, 40, 240), 239)
    assert.equal(clampTrimOut(50, 40, 240), 50)
  })

  it('never collapses the range for any sampled drag position', () => {
    for (const frame of [0, 5, 100, 239]) {
      for (const out of [1, 40, 239]) {
        assert.ok(clampTrimIn(frame, out, 240) < out, `in ${frame} must stay before out ${out}`)
      }
      for (const inFrame of [0, 40, 238]) {
        assert.ok(clampTrimOut(frame, inFrame, 240) > inFrame, `out ${frame} must stay after in ${inFrame}`)
      }
    }
  })

  it('keeps the plain bound on single-frame and unknown-length clips', () => {
    assert.equal(clampTrimIn(5, 0, 1), 0)
    assert.equal(clampTrimOut(3, 0, 1), 3)
    assert.equal(clampTrimOut(3, 0, 0), 3)
  })

  it('routes the span track drag through the clamps', () => {
    const src = read('src/stage/SpanTrack.tsx')
    assert.match(src, /clampTrimIn\(frame, state\.trimOutFrame, totalFrames\)/)
    assert.match(src, /clampTrimOut\(frame, state\.trimInFrame, totalFrames\)/)
  })
})

describe('W4-UI-04: batch inference and Instant Frame both pause the scene', () => {
  it('starts with no batch inference and resets it', () => {
    assert.equal(INITIAL_TELEMETRY_STATE.batchInferring, false)
    telemetryActions.setBatchInferring(true)
    telemetryActions.reset()
    assert.equal(telemetryStore.getState().batchInferring, false)
    assert.equal(telemetryStore.getState().isInferring, false)
  })

  it('reports batch work as inference on its own', () => {
    telemetryActions.reset()
    telemetryActions.setBatchInferring(true)
    assert.equal(telemetryStore.getState().batchInferring, true)
    assert.equal(telemetryStore.getState().isInferring, true)
    telemetryActions.setBatchInferring(false)
    assert.equal(telemetryStore.getState().isInferring, false)
  })

  it('composes batch work, Instant Frame work and the job state with OR', () => {
    telemetryActions.reset()
    telemetryActions.setPreviewInferring(true)
    telemetryActions.setBatchInferring(true)
    telemetryActions.setBatchInferring(false)
    assert.equal(telemetryStore.getState().isInferring, true, 'Instant Frame keeps the scene paused')
    telemetryActions.setPreviewInferring(false)
    assert.equal(telemetryStore.getState().isInferring, false)

    telemetryActions.setBatchInferring(true)
    telemetryActions.setJobState('DONE')
    assert.equal(telemetryStore.getState().isInferring, true, 'batch work keeps the scene paused over a DONE job')
    telemetryActions.setBatchInferring(false)
    telemetryActions.setJobState('UPSCALING')
    assert.equal(telemetryStore.getState().isInferring, true)
    telemetryActions.reset()
  })

  it('drives the queue subscription through the setter, not a direct isInferring write', () => {
    const src = read('src/layout/Studio.tsx')
    assert.match(src, /telemetryActions\.setBatchInferring\(next\.batches\.some\(batchHasActiveWork\)\)/)
    assert.doesNotMatch(src, /telemetryStore\.setState\(\{ isInferring/)
  })
})

describe('W4-UI-01 / W4-UI-11 / W4-UI-13: loupe and split curtain', () => {
  const css = read('src/styles/compare.css')
  const overlay = read('src/compare/CompareOverlay.tsx')

  it('sizes the loupe from its two cells instead of a fixed 180px square', () => {
    const loupe = css.match(/\.op-loupe \{([^}]*)\}/)
    assert.ok(loupe, 'the .op-loupe rule must exist')
    assert.match(loupe[1], /width: auto;/)
    assert.match(loupe[1], /height: auto;/)
    assert.match(loupe[1], /border-radius: 14px;/)
    assert.doesNotMatch(css, /op-loupe-size/)
    assert.match(loupe[1], /var\(--op-compare-stroke\)/)
  })

  it('never lets the loupe rule set its own transform (the inline cursor transform owns it)', () => {
    const loupe = css.match(/\.op-loupe \{([^}]*)\}/)
    assert.ok(loupe)
    assert.doesNotMatch(loupe[1], /transform/)
  })

  it('animates only opacity in the loupe entrance keyframe', () => {
    const start = css.indexOf('@keyframes op-loupe-in')
    assert.ok(start >= 0)
    const keyframes = css.slice(start, css.indexOf('@media', start))
    assert.match(keyframes, /from \{\s*opacity: 0;\s*\}/)
    assert.match(keyframes, /to \{\s*opacity: 1;\s*\}/)
    assert.doesNotMatch(keyframes, /transform/)
  })

  it('draws both magnification cells at one fixed edge, passed to draw() and the canvas style', () => {
    assert.match(overlay, /const CELL_PX = 140/)
    assert.doesNotMatch(overlay, /LENS_PX/)
    assert.match(overlay, /const size = Math\.round\(CELL_PX \* dpr\)/)
    assert.equal(overlay.split('style={{ width: CELL_PX, height: CELL_PX }}').length - 1, 2)
  })

  it('shows a pending state on the right side of the split instead of an empty or base-frame curtain', () => {
    assert.match(overlay, /rightUrl \? layer\(rightUrl\) : <span className="op-compare-pending" role="status">Restored frame pending<\/span>/)
    assert.match(css, /\.op-compare-pending \{/)
  })

  it('drops the dead compare-overlay selectors that nothing renders', () => {
    for (const dead of [
      'op-compare-layer', 'op-split-divider', 'op-compare-label', 'op-loupe-anchor',
      'op-loupe__readout', 'op-compare-bar', 'op-snapshot-pill', 'data-animate',
    ]) {
      assert.doesNotMatch(css, new RegExp(dead), `${dead} should be gone from compare.css`)
    }
  })
})

describe('W4-UI-03: staged browser-unplayable files fall back to the core stream', () => {
  it('no longer lets a bin thumbnail stand in for the video source', () => {
    const src = read('src/stage/useMediaSource.ts')
    assert.doesNotMatch(src, /thumbnailUrl/)
  })

  it('keeps the pre-staging blob and data branch and the core stream fallback on a decode error', () => {
    const src = read('src/stage/useMediaSource.ts')
    assert.match(src, /path\.startsWith\('data:'\) \|\| path\.startsWith\('blob:'\)/)
    assert.match(src, /retry: attempt > 0 && polls === 0/)
    assert.match(src, /setAttemptState\(\{ id, count: 1 \}\)/)
  })
})

describe('W4-UI-05: a rejected splash transition re-arms its retry', () => {
  it('schedules another completeTransition attempt from the catch block', () => {
    const src = read('splash/splash.ts')
    assert.match(src, /catch \{[\s\S]*?fallbackTimer = window\.setTimeout\(\(\) => \{[\s\S]*?void completeTransition\(\)[\s\S]*?\}, 1000\)/)
  })

  it('keeps every milestone label the installer test mirrors', () => {
    const src = read('splash/splash.ts')
    assert.match(src, /ready: 'Core service ready'/)
    assert.match(src, /degraded_ready: 'Studio ready · processing setup needed'/)
  })
})

describe('W4-UI-06: span manifest toggles survive job-state changes', () => {
  it('clears the manifest only when the job changes', () => {
    const src = read('src/stage/useSpanManifest.ts')
    assert.match(src, /useEffect\(\(\) => \{\s*manifest\.current = null\s*setNotice\(null\)\s*\}, \[jobId\]\)/)
    assert.equal((src.match(/manifest\.current = null/g) ?? []).length, 1)
  })

  it('treats a 404 from the spans endpoint as an empty manifest instead of an error notice', () => {
    const src = read('src/stage/useSpanManifest.ts')
    assert.match(src, /error instanceof SpanClientError && error\.status === 404/)
    assert.match(src, /adopt\(\{ jobId, revision: 0, spans: \[\] \}\)/)
  })
})

describe('W4-UI-08 / W4-UI-09: still images use their decoded size', () => {
  it('prefers the decoded natural size over the EXIF-unrotated probe', () => {
    const src = read('src/stage/OpticalStage.tsx')
    assert.match(src, /const decoded = isImage && fallback && fallback\.w > 1 && fallback\.h > 1 \? fallback : null/)
    assert.match(src, /const width = decoded\?\.w \?\? \(media\?\.width \|\| fallback\?\.w \|\| 0\)/)
  })

  it('writes the decoded size back to the bin when the probe disagreed', () => {
    const src = read('src/stage/OpticalStage.tsx')
    assert.match(src, /onLoad=\{onImageLoad\}/)
    assert.match(src, /stageActions\.patchMedia\(mediaId, \{ width: w, height: h \}\)/)
  })

  it('stretches each layer to the world box with an explicit object-fit', () => {
    const src = read('src/stage/baseStyles.ts')
    assert.match(src, /\.op-world \.op-layer\{[^}]*object-fit:fill\}/)
  })

  it('keeps OpticalStage under its 500-line cap', () => {
    assert.ok(lineCount('src/stage/OpticalStage.tsx') < 500)
  })
})

describe('W4-UI-10 / W4-UI-16: bottom drawer clamp and splitter', () => {
  it('keeps at least 360px for the stage at a 960x640 window, with the panel minimum as the floor', () => {
    const src = read('src/layout/Studio.tsx')
    assert.match(src, /const bottomMax = Math\.max\(PANEL_LIMITS\.bottom\.min, Math\.min\(PANEL_LIMITS\.bottom\.max, viewportHeight - 360\)\)/)
  })

  it('passes the clamped height to the splitter so a drag starts at the drawer that is on screen', () => {
    const src = read('src/layout/Studio.tsx')
    assert.match(src, /label="Resize bottom drawer"\s+valuePx=\{drawerHeight\}/)
  })

  it('keeps Studio.tsx under the 350-line cap', () => {
    assert.ok(lineCount('src/layout/Studio.tsx') < 350)
  })
})

describe('W4-UI-12 / W4-UI-15 / W4-UI-17 / W4-UI-20: layering, dead CSS and media bin thumbnails', () => {
  it('wraps the injected stage base styles in @layer base', () => {
    const src = read('src/stage/baseStyles.ts')
    assert.match(src, /const CSS = `\s*@layer base \{/)
  })

  it('removes the dead crop-frame, brush-anchor and crop-handle modifier selectors', () => {
    const paint = read('src/styles/paint.css')
    assert.doesNotMatch(paint, /op-crop-handle--|op-brush-anchor|op-crop-frame/)
    assert.match(paint, /\.op-paint-surface \{/)
    assert.match(paint, /\.op-crop-handle \{/)
  })

  it('removes the dead canvas-wrap and preview-layer selectors from stage.css', () => {
    const stage = read('src/styles/stage.css')
    assert.doesNotMatch(stage, /op-stage-canvas|op-stage-layer/)
    assert.match(stage, /\.op-optical-stage\[data-has-media='true'\] \{/)
  })

  it('removes the unused .sr-only selector from app.css and keeps .visually-hidden', () => {
    const app = read('src/styles/app.css')
    assert.doesNotMatch(app, /\.sr-only/)
    assert.match(app, /\.visually-hidden \{/)
  })

  it('renders a compact thumbnail in each media bin row', () => {
    const src = read('src/layout/MediaBinSidebar.tsx')
    assert.match(src, /className="op-media-thumb"/)
    assert.match(src, /export function binThumbSrc\(item: MediaBinItem\): string \| null/)
    assert.match(read('src/styles/app.css'), /\.op-media-thumb \{/)
  })

  it('keeps MediaBinSidebar under its 350-line cap and moves its styles out of the component', () => {
    assert.ok(lineCount('src/layout/MediaBinSidebar.tsx') < 350)
    assert.doesNotMatch(read('src/layout/MediaBinSidebar.tsx'), /BIN_STYLES/)
  })
})

describe('component line caps', () => {
  it('keeps every owned .tsx component under 350 lines', () => {
    for (const file of [
      'src/compare/CompareOverlay.tsx',
      'src/layout/MediaBinSidebar.tsx',
      'src/layout/Studio.tsx',
      'src/stage/SpanTrack.tsx',
    ]) {
      assert.ok(lineCount(file) < 350, `${file} has ${lineCount(file)} lines`)
    }
  })
})
