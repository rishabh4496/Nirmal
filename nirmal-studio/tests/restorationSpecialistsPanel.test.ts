import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'
import type {
  RestorationSpecialistsPanelProps,
  RestorationSpecialistsValue,
} from '../src/components/RestorationSpecialistsPanel.tsx'

async function withStudioServer<T>(
  fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>,
): Promise<T> {
  const server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  try {
    return await fn(server)
  } finally {
    await server.close()
  }
}

async function loadModule(server: Awaited<ReturnType<typeof createServer>>) {
  return server.ssrLoadModule('/src/components/RestorationSpecialistsPanel.tsx')
}

function makeValue(
  overrides: Partial<RestorationSpecialistsValue> = {},
): RestorationSpecialistsValue {
  return {
    performance_mode: 'balanced',
    restore_general_enabled: true,
    face_enhancement_enabled: false,
    face_backend: 'gfpgan',
    face_identity_lock_enabled: false,
    allow_non_commercial_identity_models: false,
    identity_anchor_mode: 'auto_closeups',
    reference_face_path: null,
    reference_face_preview_url: null,
    ...overrides,
  }
}

function baseProps(
  overrides: Partial<RestorationSpecialistsPanelProps> = {},
): RestorationSpecialistsPanelProps {
  const noop = () => undefined
  return {
    value: makeValue(),
    onChange: noop,
    ltxAcknowledged: false,
    onPickReferenceFace: noop,
    onRemoveReferenceFace: noop,
    gpuReadiness: {
      ready: true,
      label: 'GPU Ready',
      detail: 'CUDA available',
      trtAvailable: false,
    },
    disabled: false,
    ...overrides,
  }
}

function extractIds(markup: string): string[] {
  return [...markup.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]!)
}

function extractLabelTargets(markup: string): string[] {
  return [...markup.matchAll(/\bfor="([^"]+)"/g)].map((match) => match[1]!)
}

describe('RestorationSpecialistsPanel pure helpers', () => {
  it('exports the expected default state with zero blockers', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const defaults: RestorationSpecialistsValue = mod.DEFAULT_RESTORATION_SPECIALISTS

      assert.equal(defaults.performance_mode, 'balanced')
      assert.equal(defaults.restore_general_enabled, true)
      assert.equal(defaults.face_enhancement_enabled, false)
      assert.equal(defaults.face_backend, 'gfpgan')
      assert.equal(defaults.face_identity_lock_enabled, false)
      assert.equal(defaults.allow_non_commercial_identity_models, false)
      assert.equal(defaults.identity_anchor_mode, 'auto_closeups')
      assert.equal(defaults.reference_face_path, null)
      assert.deepEqual(mod.getRestorationBlockers(defaults, false), [])
      assert.equal(mod.formatRestorationSummary(defaults), 'Balanced · Mosaic')
    })
  })

  it('orders all 4 blocker states strictly by priority', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)

      // (1) All 3 disabled is highest priority
      const noneActive = mod.getRestorationBlockers(
        makeValue({
          restore_general_enabled: false,
          face_enhancement_enabled: false,
          face_identity_lock_enabled: false,
          performance_mode: 'cinema',
        }),
        false,
      )
      assert.deepEqual(
        noneActive.map((b: { code: string }) => b.code),
        ['no_specialist_active', 'cinema_ltx_unaccepted'],
      )

      // (2) Unchecked identity opt-in precedes (3) cinema LTX and (4) missing photo
      const allRemaining = mod.getRestorationBlockers(
        makeValue({
          restore_general_enabled: true,
          face_identity_lock_enabled: true,
          allow_non_commercial_identity_models: false,
          performance_mode: 'cinema',
          identity_anchor_mode: 'custom_reference',
          reference_face_path: null,
        }),
        false,
      )
      assert.deepEqual(
        allRemaining.map((b: { code: string }) => b.code),
        [
          'identity_license_unaccepted',
          'cinema_ltx_unaccepted',
          'missing_reference_photo',
        ],
      )

      // Accepting identity opt-in leaves (3) then (4)
      const cinemaAndPhoto = mod.getRestorationBlockers(
        makeValue({
          face_identity_lock_enabled: true,
          allow_non_commercial_identity_models: true,
          performance_mode: 'cinema',
          identity_anchor_mode: 'custom_reference',
          reference_face_path: '   ',
        }),
        false,
      )
      assert.deepEqual(
        cinemaAndPhoto.map((b: { code: string }) => b.code),
        ['cinema_ltx_unaccepted', 'missing_reference_photo'],
      )

      // Accepting LTX leaves only (4)
      const photoOnly = mod.getRestorationBlockers(
        makeValue({
          face_identity_lock_enabled: true,
          allow_non_commercial_identity_models: true,
          performance_mode: 'cinema',
          identity_anchor_mode: 'custom_reference',
          reference_face_path: '',
        }),
        true,
      )
      assert.deepEqual(
        photoOnly.map((b: { code: string }) => b.code),
        ['missing_reference_photo'],
      )

      // Supplying a reference path resolves everything
      const clear = mod.getRestorationBlockers(
        makeValue({
          face_identity_lock_enabled: true,
          allow_non_commercial_identity_models: true,
          performance_mode: 'cinema',
          identity_anchor_mode: 'custom_reference',
          reference_face_path: 'F:\\faces\\anchor.png',
        }),
        true,
      )
      assert.deepEqual(clear, [])
    })
  })

  it('resets allow_non_commercial_identity_models when turning Face Identity Lock off', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const accepted = makeValue({
        face_identity_lock_enabled: true,
        allow_non_commercial_identity_models: true,
      })

      const turnedOff: RestorationSpecialistsValue = mod.updateRestorationSpecialists(accepted, {
        face_identity_lock_enabled: false,
      })
      assert.equal(turnedOff.face_identity_lock_enabled, false)
      assert.equal(turnedOff.allow_non_commercial_identity_models, false)

      // Even if a caller passes both false and true together, legal safety forces false
      const forcedSafe: RestorationSpecialistsValue = mod.updateRestorationSpecialists(accepted, {
        face_identity_lock_enabled: false,
        allow_non_commercial_identity_models: true,
      })
      assert.equal(forcedSafe.allow_non_commercial_identity_models, false)
    })
  })

  it('formats concise tabular summaries across modes and specialist combinations', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)

      assert.equal(mod.formatRestorationSummary(makeValue()), 'Balanced · Mosaic')
      assert.equal(
        mod.formatRestorationSummary(
          makeValue({
            performance_mode: 'turbo_trt',
            face_enhancement_enabled: true,
            face_backend: 'gfpgan',
          }),
        ),
        'Turbo TRT · Mosaic + Face (GFPGAN)',
      )
      assert.equal(
        mod.formatRestorationSummary(
          makeValue({
            performance_mode: 'balanced',
            restore_general_enabled: false,
            face_enhancement_enabled: true,
            face_backend: 'codeformer',
          }),
        ),
        'Balanced · Face (CodeFormer)',
      )
      assert.equal(
        mod.formatRestorationSummary(
          makeValue({
            performance_mode: 'cinema',
            restore_general_enabled: true,
            face_enhancement_enabled: true,
            face_backend: 'codeformer',
            face_identity_lock_enabled: true,
          }),
        ),
        'Cinema LTX · Mosaic + Face + ID Lock',
      )
      assert.equal(
        mod.formatRestorationSummary(
          makeValue({
            restore_general_enabled: false,
            face_enhancement_enabled: false,
            face_identity_lock_enabled: false,
          }),
        ),
        'No specialist active',
      )
    })
  })

  it('handles radiogroup keyboard navigation with wrapping', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const modes = ['turbo_trt', 'balanced', 'cinema'] as const

      assert.equal(mod.getNextRadioValue(modes, 'balanced', 'ArrowRight'), 'cinema')
      assert.equal(mod.getNextRadioValue(modes, 'cinema', 'ArrowRight'), 'turbo_trt')
      assert.equal(mod.getNextRadioValue(modes, 'turbo_trt', 'ArrowLeft'), 'cinema')
      assert.equal(mod.getNextRadioValue(modes, 'balanced', 'Home'), 'turbo_trt')
      assert.equal(mod.getNextRadioValue(modes, 'balanced', 'End'), 'cinema')
      assert.equal(mod.getNextRadioValue(modes, 'balanced', 'Enter'), null)
    })
  })
})

describe('RestorationSpecialistsPanel SSR, ARIA, and design hygiene', () => {
  it('renders default balanced state with radiogroup, GPU strip, checkboxes, and zero role="switch"', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const html = renderToStaticMarkup(createElement(mod.RestorationSpecialistsPanel, baseProps()))

      // GPU readiness strip
      assert.match(html, /GPU Ready/)
      assert.match(html, /CUDA available/)

      // Performance Mode segmented group with roving tabIndex
      assert.match(html, /role="group"[^>]*aria-label="Performance mode"/)
      assert.match(html, /Turbo GPU\/TRT/)
      assert.match(html, /Balanced Hybrid/)
      assert.match(html, /Cinema LTX/)
      assert.equal(html.match(/aria-pressed="true"/g)?.length, 1)
      assert.equal(html.match(/aria-pressed="false"/g)?.length, 2)
      assert.equal(html.match(/tabindex="0"/g)?.length, 1)
      assert.equal(html.match(/tabindex="-1"/g)?.length, 2)

      // 3 specialist checkboxes and deliberately ZERO role="switch"
      assert.doesNotMatch(html, /role="switch"/)
      assert.equal(html.match(/type="checkbox"/g)?.length, 3)
      assert.match(html, /General Mosaic &amp; Blur Restoration/)
      assert.match(html, /Face Enhancement/)
      assert.match(html, /Face Identity Lock/)

      // Face backend & identity drawers hidden by default
      assert.doesNotMatch(html, /GFPGAN \(Apache-2\.0\)/)
      assert.doesNotMatch(html, /ResearchRAIL/)
      assert.doesNotMatch(html, /role="alert"/)
    })
  })

  it('reveals GFPGAN and CodeFormer backend selector when Face Enhancement is on', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const html = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({
              face_enhancement_enabled: true,
              face_backend: 'codeformer',
            }),
          }),
        ),
      )

      assert.match(html, /GFPGAN \(Apache-2\.0\)/)
      assert.match(html, /CodeFormer \(Non-Commercial\)/)
      assert.match(html, /Auto \(CodeFormer preferred\)/)
      assert.match(html, /non-commercial use/i)

      const autoHtml = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({
              face_enhancement_enabled: true,
              face_backend: 'auto',
            }),
          }),
        ),
      )
      assert.match(autoHtml, /Auto \(CodeFormer preferred\)/)
      assert.match(autoHtml, /Prefers CodeFormer \(Non-Commercial\) when available locally/)
    })
  })

  it('renders non-commercial license drawer naming all three identity models and anchor radiogroup', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const html = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({
              face_identity_lock_enabled: true,
              allow_non_commercial_identity_models: false,
              identity_anchor_mode: 'auto_closeups',
            }),
          }),
        ),
      )

      assert.match(html, /InsightFace ArcFace \(Non-Commercial\)/)
      assert.match(html, /HyperSwap 1a \(ResearchRAIL\)/)
      assert.match(html, /XSeg 3 \(GPL-3\.0\)/)
      assert.match(html, /role="group"[^>]*aria-label="Identity anchor mode"/)
      assert.match(html, /Auto from close-ups/)
      assert.match(html, /Custom Reference Photo/)
      assert.match(html, /role="alert"/)
      assert.doesNotMatch(html, /role="switch"/)
      // 3 specialists + 1 opt-in acknowledgment checkbox
      assert.equal(html.match(/type="checkbox"/g)?.length, 4)
    })
  })

  it('renders custom reference photo picker with fixed 44x44 preview slot in empty and loaded states', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)

      const emptyHtml = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({
              face_identity_lock_enabled: true,
              allow_non_commercial_identity_models: true,
              identity_anchor_mode: 'custom_reference',
              reference_face_path: null,
            }),
          }),
        ),
      )
      assert.match(emptyHtml, /Browse Photo/)
      assert.match(emptyHtml, /No photo selected/)
      assert.match(emptyHtml, /nrm-restoration-thumb/)
      assert.match(emptyHtml, /Select a reference face photo/)
      assert.doesNotMatch(emptyHtml, /Replace/)

      const loadedHtml = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({
              face_identity_lock_enabled: true,
              allow_non_commercial_identity_models: true,
              identity_anchor_mode: 'custom_reference',
              reference_face_path: 'F:\\refs\\portrait.png',
              reference_face_preview_url: 'data:image/png;base64,iVBORw0KGgo=',
            }),
          }),
        ),
      )
      assert.match(loadedHtml, /portrait\.png/)
      assert.match(loadedHtml, /width="44"/)
      assert.match(loadedHtml, /height="44"/)
      assert.match(loadedHtml, /<img[^>]*src="data:image\/png;base64,iVBORw0KGgo="/)
      assert.match(loadedHtml, /Replace/)
      assert.match(loadedHtml, /Remove/)
      assert.doesNotMatch(loadedHtml, /role="switch"/)
    })
  })

  it('shows danger recovery banner with Enable General Mosaic button when all 3 toggles are off', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const html = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({
              restore_general_enabled: false,
              face_enhancement_enabled: false,
              face_identity_lock_enabled: false,
            }),
          }),
        ),
      )

      assert.match(html, /role="alert"/)
      assert.match(html, /nrm-restoration-banner-danger/)
      assert.match(html, /Enable General Mosaic/)
      assert.match(html, /No specialist active/)
    })
  })

  it('shows cinema LTX blocker when cinema mode is selected without acknowledgment', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const blockedHtml = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({ performance_mode: 'cinema' }),
            ltxAcknowledged: false,
          }),
        ),
      )
      assert.match(blockedHtml, /role="alert"/)
      assert.match(blockedHtml, /LTX-2\.x Non-Commercial §2\.2/)

      const clearHtml = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({ performance_mode: 'cinema' }),
            ltxAcknowledged: true,
          }),
        ),
      )
      assert.doesNotMatch(clearHtml, /role="alert"/)
    })
  })

  it('does not emit an LTX blocker in turbo_trt mode while still enforcing Face Identity Lock opt-in', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)

      assert.deepEqual(
        mod.getRestorationBlockers(makeValue({ performance_mode: 'turbo_trt' }), false),
        [],
      )
      const turboHtml = renderToStaticMarkup(
        createElement(
          mod.RestorationSpecialistsPanel,
          baseProps({
            value: makeValue({ performance_mode: 'turbo_trt' }),
            ltxAcknowledged: false,
          }),
        ),
      )
      assert.doesNotMatch(turboHtml, /role="alert"/)
      assert.doesNotMatch(turboHtml, /LTX-2\.x Non-Commercial §2\.2/)

      const turboIdentityBlockers = mod.getRestorationBlockers(
        makeValue({
          performance_mode: 'turbo_trt',
          face_identity_lock_enabled: true,
          allow_non_commercial_identity_models: false,
        }),
        false,
      )
      assert.deepEqual(
        turboIdentityBlockers.map((b: { code: string }) => b.code),
        ['identity_license_unaccepted'],
      )

      const workspaceMod = await server.ssrLoadModule('/src/components/ProStudioWorkspace.tsx')
      const typesMod = await server.ssrLoadModule('/src/components/upscale/types.ts')
      const v2Mod = await server.ssrLoadModule('/src/lib/upscaleApiV2.ts')
      const noop = () => undefined
      const baseWsProps = {
        sources: [{ id: 'src-1', kind: 'file', path: 'F:\\Videos\\clip.mkv' }],
        mode: 'restore_only',
        upscaleSettings: typesMod.createDefaultUpscaleSettings(),
        restorationSettings: { ...v2Mod.DEFAULT_RESTORATION_SETTINGS_V2, model_id: 'kiyo-ltx-v1.2', non_commercial_accepted: false },
        subtitleWorkflow: typesMod.createDefaultSubtitleWorkflowSettings(),
        outputSettings: typesMod.createDefaultOutputSettings(),
        connection: { connected: false, port: null, sessionToken: null, statusMessage: 'offline' },
        canSubmit: true,
        submitBlocker: null,
        onBrowseFiles: noop,
        onBrowseFolder: noop,
        onAddPaths: noop,
        onRemoveSource: noop,
        onClearSources: noop,
        onApplyProfile: noop,
        onModeChange: noop,
        onUpscaleSettingsChange: noop,
        onRestorationSettingsChange: noop,
        onSubtitleWorkflowChange: noop,
        onOutputSettingsChange: noop,
        onBrowseOutputRoot: noop,
        onStartSingle: noop,
        onSubmitBatch: noop,
        onOpenQueue: noop,
        onOpenScan: noop,
        onOpenModels: noop,
      }
      const turboWsHtml = renderToStaticMarkup(
        createElement(workspaceMod.ProStudioWorkspace, { ...baseWsProps, performanceMode: 'turbo_trt' }),
      )
      assert.doesNotMatch(turboWsHtml, /LTX-2\.x non-commercial license notice/)

      const balancedWsHtml = renderToStaticMarkup(
        createElement(workspaceMod.ProStudioWorkspace, { ...baseWsProps, performanceMode: 'balanced' }),
      )
      assert.match(balancedWsHtml, /LTX-2\.x non-commercial license notice/)
    })
  })

  it('generates zero duplicate IDs and valid htmlFor targets when mounted twice', async () => {
    await withStudioServer(async (server) => {
      const mod = await loadModule(server)
      const html = renderToStaticMarkup(
        createElement(
          'div',
          null,
          createElement(mod.RestorationSpecialistsPanel, baseProps()),
          createElement(
            mod.RestorationSpecialistsPanel,
            baseProps({
              value: makeValue({
                performance_mode: 'cinema',
                face_enhancement_enabled: true,
                face_identity_lock_enabled: true,
                identity_anchor_mode: 'custom_reference',
              }),
            }),
          ),
        ),
      )

      const ids = extractIds(html)
      assert.ok(ids.length >= 12, `expected at least 12 ids, got ${ids.length}`)
      assert.equal(
        new Set(ids).size,
        ids.length,
        `duplicate IDs found: ${ids.filter((id, i) => ids.indexOf(id) !== i).join(', ')}`,
      )

      const idSet = new Set(ids)
      for (const target of extractLabelTargets(html)) {
        assert.ok(idSet.has(target), `label htmlFor="${target}" has no matching id`)
      }
    })
  })

  it('contains zero emojis, raw hex colors, backdrop-filter, or role="switch" in component source and .nrm-restoration-* CSS', () => {
    const componentPath = new URL(
      '../src/components/RestorationSpecialistsPanel.tsx',
      import.meta.url,
    )
    const cssPath = new URL('../src/index.css', import.meta.url)

    const source = readFileSync(componentPath, 'utf8')
    assert.doesNotMatch(source, /#[0-9a-fA-F]{3,8}\b/, 'component must not contain raw hex colors')
    assert.doesNotMatch(source, /role=["']switch["']/, 'component must not use role="switch"')
    assert.doesNotMatch(source, /backdrop-filter/i, 'component must not use backdrop-filter')
    assert.doesNotMatch(source, /purple|violet|fuchsia/i, 'component must not reference purple hues')
    assert.doesNotMatch(
      source,
      /[\p{Extended_Pictographic}]/u,
      'component must not contain emojis',
    )

    const css = readFileSync(cssPath, 'utf8')
    const startIdx = css.indexOf('/* P2-E2: RestorationSpecialistsPanel */')
    assert.ok(startIdx >= 0, 'index.css must contain the P2-E2 restoration styles section')
    const endIdx = css.indexOf('/* /P2-E2: RestorationSpecialistsPanel */', startIdx)
    assert.ok(endIdx > startIdx, 'index.css must close the P2-E2 restoration styles section')
    const section = css.slice(startIdx, endIdx)

    assert.doesNotMatch(section, /#[0-9a-fA-F]{3,8}\b/, 'restoration CSS must use only var(--nrm-*) tokens, no raw hex')
    assert.doesNotMatch(section, /\brgba?\(/i, 'restoration CSS must not hardcode rgb()/rgba() values')
    assert.doesNotMatch(section, /backdrop-filter/i, 'restoration CSS must not use backdrop-filter')
    assert.doesNotMatch(section, /purple|violet|fuchsia/i, 'restoration CSS must not reference purple hues')
  })
})
