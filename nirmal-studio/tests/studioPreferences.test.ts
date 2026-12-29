import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'

async function withStudioServer<T>(fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>): Promise<T> {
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

function createMemoryStorage(initial: Record<string, string> = {}) {
  const data = new Map<string, string>(Object.entries(initial))
  return {
    data,
    getItem(key: string) {
      return data.has(key) ? (data.get(key) ?? null) : null
    },
    setItem(key: string, value: string) {
      data.set(key, value)
    },
  }
}

function createFakeRoot() {
  const attributes: Record<string, string> = {}
  const properties: Record<string, string> = {}
  const style = {
    colorScheme: '',
    setProperty(name: string, value: string) {
      properties[name] = value
    },
  }
  return {
    attributes,
    properties,
    style,
    setAttribute(name: string, value: string) {
      attributes[name] = value
    },
  }
}

describe('NIR-016 StudioPreferencesPanel defaults, persistence, motion, and accessibility', () => {
  it('exposes expected default preferences and bounded font scale clamping', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/StudioPreferencesPanel.tsx')
      const {
        DEFAULT_STUDIO_PREFERENCES,
        FONT_SCALE_MAX,
        FONT_SCALE_MIN,
        PREFERENCES_STORAGE_KEY,
        STUDIO_THEMES,
        clampFontScale,
        formatFontScalePercent,
      } = mod

      assert.equal(PREFERENCES_STORAGE_KEY, 'nirmal.studio-preferences.v1')
      assert.deepEqual(STUDIO_THEMES, ['mineral', 'slate', 'paper', 'high-contrast'])
      assert.deepEqual(DEFAULT_STUDIO_PREFERENCES, {
        theme: 'mineral',
        fontScale: 1,
        density: 'comfortable',
        liteMode: false,
        animation: 'system',
      })

      assert.equal(clampFontScale(0.1), FONT_SCALE_MIN)
      assert.equal(clampFontScale(2.5), FONT_SCALE_MAX)
      assert.equal(clampFontScale(Number.NaN), 1)
      assert.equal(clampFontScale(Number.POSITIVE_INFINITY), 1)
      assert.equal(clampFontScale(1.1500000000000001), 1.15)
      assert.equal(formatFontScalePercent(0.85), '85%')
      assert.equal(formatFontScalePercent(1.35), '135%')
    })
  })

  it('persists only benign allowlisted UI preferences and handles corrupted or unavailable storage', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/StudioPreferencesPanel.tsx')
      const {
        DEFAULT_STUDIO_PREFERENCES,
        PREFERENCES_STORAGE_KEY,
        loadStudioPreferences,
        sanitizeStudioPreferences,
        saveStudioPreferences,
      } = mod

      const sanitized = sanitizeStudioPreferences({
        theme: 'high-contrast',
        fontScale: 1.9,
        density: 'compact',
        liteMode: true,
        animation: 'reduced',
        sessionToken: 'secret-token',
        inputPath: 'F:\\private\\video.mkv',
        weightsRoot: 'F:\\models',
      })
      assert.deepEqual(sanitized, {
        theme: 'high-contrast',
        fontScale: 1.35,
        density: 'compact',
        liteMode: true,
        animation: 'reduced',
      })
      assert.deepEqual(Object.keys(sanitized).sort(), ['animation', 'density', 'fontScale', 'liteMode', 'theme'])

      const storage = createMemoryStorage()
      const saved = saveStudioPreferences({ ...sanitized, sessionToken: 'leaked' }, storage)
      assert.equal(saved, true)
      const storedRaw = storage.getItem(PREFERENCES_STORAGE_KEY)
      assert.ok(storedRaw)
      assert.doesNotMatch(storedRaw, /secret-token|leaked|private|weightsRoot/)
      assert.deepEqual(loadStudioPreferences(storage), sanitized)

      // Corrupted JSON & invalid enums fall back safely
      assert.deepEqual(
        loadStudioPreferences(createMemoryStorage({ [PREFERENCES_STORAGE_KEY]: '{not-json' })),
        DEFAULT_STUDIO_PREFERENCES,
      )
      assert.deepEqual(
        loadStudioPreferences(
          createMemoryStorage({
            [PREFERENCES_STORAGE_KEY]: JSON.stringify({
              theme: 'neon-invalid',
              fontScale: 'huge',
              density: 'ultra',
              liteMode: 'yes',
              animation: 'hyper',
            }),
          }),
        ),
        DEFAULT_STUDIO_PREFERENCES,
      )

      // Missing / throwing storage never crashes
      assert.deepEqual(loadStudioPreferences(null), DEFAULT_STUDIO_PREFERENCES)
      assert.equal(saveStudioPreferences(DEFAULT_STUDIO_PREFERENCES, null), false)
      const throwingStorage = {
        getItem() {
          throw new Error('blocked')
        },
        setItem() {
          throw new Error('quota')
        },
      }
      assert.deepEqual(loadStudioPreferences(throwingStorage), DEFAULT_STUDIO_PREFERENCES)
      assert.equal(saveStudioPreferences(DEFAULT_STUDIO_PREFERENCES, throwingStorage), false)
    })
  })

  it('honors OS prefers-reduced-motion and applies root attributes, colorScheme, and CSS variables', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/StudioPreferencesPanel.tsx')
      const {
        DEFAULT_STUDIO_PREFERENCES,
        applyStudioPreferencesToRoot,
        getPreferenceRootState,
        readOsPrefersReducedMotion,
        resolveEffectiveMotion,
      } = mod

      // OS reduced motion must always be honored
      assert.equal(resolveEffectiveMotion('system', false), 'full')
      assert.equal(resolveEffectiveMotion('system', true), 'reduced')
      assert.equal(resolveEffectiveMotion('full', true), 'reduced')
      assert.equal(resolveEffectiveMotion('full', false), 'full')
      assert.equal(resolveEffectiveMotion('reduced', false), 'reduced')
      assert.equal(resolveEffectiveMotion('off', false), 'off')
      assert.equal(resolveEffectiveMotion('off', true), 'off')

      assert.equal(readOsPrefersReducedMotion({ matchMedia: () => ({ matches: true }) }), true)
      assert.equal(readOsPrefersReducedMotion({ matchMedia: () => ({ matches: false }) }), false)
      assert.equal(readOsPrefersReducedMotion(null), false)

      // Default mineral state leaves font scaling unflagged
      const defaultState = getPreferenceRootState(DEFAULT_STUDIO_PREFERENCES, false)
      assert.equal(defaultState.colorScheme, 'dark')
      assert.equal(defaultState.effectiveMotion, 'full')
      assert.equal(defaultState.attributes['data-nirmal-theme'], 'mineral')
      assert.equal(defaultState.attributes['data-nirmal-density'], 'comfortable')
      assert.equal(defaultState.attributes['data-nirmal-lite'], 'off')
      assert.equal(defaultState.attributes['data-nirmal-motion'], 'full')
      assert.equal(defaultState.attributes['data-nirmal-font-scaled'], 'false')
      assert.equal(defaultState.cssVariables['--nirmal-font-scale'], '1')
      assert.equal(defaultState.cssVariables['--nirmal-base-font-size'], '16px')

      // Paper + scaled + compact + lite + OS reduced motion
      const fakeRoot = createFakeRoot()
      const applied = applyStudioPreferencesToRoot(
        {
          theme: 'paper',
          fontScale: 1.25,
          density: 'compact',
          liteMode: true,
          animation: 'full',
        },
        fakeRoot,
        true,
      )
      assert.equal(applied, 'reduced')
      assert.equal(fakeRoot.style.colorScheme, 'light')
      assert.equal(fakeRoot.attributes['data-nirmal-theme'], 'paper')
      assert.equal(fakeRoot.attributes['data-nirmal-density'], 'compact')
      assert.equal(fakeRoot.attributes['data-nirmal-lite'], 'on')
      assert.equal(fakeRoot.attributes['data-nirmal-motion'], 'reduced')
      assert.equal(fakeRoot.attributes['data-nirmal-motion-pref'], 'full')
      assert.equal(fakeRoot.attributes['data-nirmal-font-scaled'], 'true')
      assert.equal(fakeRoot.properties['--nirmal-font-scale'], '1.25')
      assert.equal(fakeRoot.properties['--nirmal-base-font-size'], '20px')
      assert.equal(fakeRoot.properties['--nirmal-density-scale'], '0.82')
    })
  })

  it('renders keyboard-accessible trigger and dialog semantics with honest capability disclaimers', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/components/StudioPreferencesPanel.tsx')
      const { StudioPreferencesPanel } = mod

      const closedHtml = renderToStaticMarkup(createElement(StudioPreferencesPanel))
      assert.match(closedHtml, /aria-label="Display and accessibility preferences"/)
      assert.match(closedHtml, /aria-expanded="false"/)
      assert.match(closedHtml, /aria-haspopup="dialog"/)
      assert.match(closedHtml, /aria-controls="[^"]+"/)
      assert.doesNotMatch(closedHtml, /role="dialog"/)

      const openHtml = renderToStaticMarkup(createElement(StudioPreferencesPanel, { defaultOpen: true }))
      assert.match(openHtml, /aria-expanded="true"/)
      assert.match(openHtml, /role="dialog"/)
      assert.match(openHtml, /aria-modal="true"/)
      assert.match(openHtml, /aria-labelledby="[^"]+"/)
      assert.match(openHtml, /aria-describedby="[^"]+"/)

      // All 4 themes, including High contrast
      assert.match(openHtml, /Mineral/)
      assert.match(openHtml, /Slate/)
      assert.match(openHtml, /Paper/)
      assert.match(openHtml, /High contrast/)

      // Adaptive font scale range bounds
      assert.match(openHtml, /type="range"/)
      assert.match(openHtml, /min="0\.85"/)
      assert.match(openHtml, /max="1\.35"/)
      assert.match(openHtml, /step="0\.05"/)
      assert.match(openHtml, /aria-label="Decrease text scale"/)
      assert.match(openHtml, /aria-label="Increase text scale"/)

      // Density, lite mode, motion controls, reset & close buttons
      assert.match(openHtml, /Comfortable/)
      assert.match(openHtml, /Compact/)
      assert.match(openHtml, /Lite mode/)
      assert.match(openHtml, /Follow OS/)
      assert.match(openHtml, /Reduced/)
      assert.match(openHtml, /Off/)
      assert.match(openHtml, /Reset defaults/)
      assert.match(openHtml, /Done/)
      assert.match(openHtml, /aria-label="Close display and accessibility preferences"/)

      // Honest disclaimer: never claim processing capabilities
      assert.match(openHtml, /do not configure video processing or indicate backend worker readiness/i)
    })
  })
})
