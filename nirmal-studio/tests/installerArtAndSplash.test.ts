import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'

// nirmal-studio/ root and repository root, resolved from this file (no cwd dependence).
const studioRoot = fileURLToPath(new URL('..', import.meta.url))
const repoRoot = fileURLToPath(new URL('../..', import.meta.url))
const artDir = `${repoRoot}packaging/windows/art/`
const splashDir = `${studioRoot}splash/`

function readText(path: string): string {
  return readFileSync(path, 'utf8')
}

function normalizeValue(value: string): string {
  return value.replace(/\s+/g, ' ').trim().toLowerCase()
}

/** First declaration of a custom property (the dark default theme precedes the light overrides in tokens.css). */
function firstCssVar(css: string, name: string): string | undefined {
  const match = new RegExp(`${name}:\\s*([^;]+);`).exec(css)
  return match ? normalizeValue(match[1]) : undefined
}

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, '')
}

const tokensCss = readText(`${studioRoot}src/styles/tokens.css`)
const themesTs = readText(`${studioRoot}src/scene/themes.ts`)
const splashHtml = readText(`${splashDir}index.html`)
const splashCss = stripCssComments(readText(`${splashDir}splash.css`))
const splashTs = readText(`${splashDir}splash.ts`)
const themeManifest = JSON.parse(readText(`${artDir}bootstrapper-theme.json`)) as Record<string, any>

/** Workflow-mode accents declared in scene/themes.ts (WORKFLOW_MODE_ACCENTS.hex). */
function themeAccents(): Record<string, string> {
  const out: Record<string, string> = {}
  const re = /mode: '([a-z_]+)',\s*label: '[^']*',\s*hex: '(#[0-9A-Fa-f]{6})'/g
  let match: RegExpExecArray | null
  while ((match = re.exec(themesTs)) !== null) out[match[1]] = match[2].toLowerCase()
  return out
}

/** Workflow-mode accents declared in tokens.css ([data-workflow-mode='x'] { --op-accent }). */
function tokenAccents(): Record<string, string> {
  const out: Record<string, string> = {}
  const re = /\[data-workflow-mode='([a-z_]+)'\]\s*\{\s*--op-accent:\s*([^;]+);/g
  let match: RegExpExecArray | null
  while ((match = re.exec(tokensCss)) !== null) out[match[1]] = normalizeValue(match[2])
  return out
}

// ---------------------------------------------------------------------------------------------
// BMP headers + pixels
// ---------------------------------------------------------------------------------------------

interface Bmp {
  buf: Buffer
  fileSize: number
  dataOffset: number
  infoSize: number
  width: number
  height: number
  planes: number
  bpp: number
  compression: number
  rowSize: number
}

function readBmp(file: string): Bmp {
  const buf = readFileSync(file)
  const width = buf.readInt32LE(18)
  const height = buf.readInt32LE(22)
  return {
    buf,
    fileSize: buf.readUInt32LE(2),
    dataOffset: buf.readUInt32LE(10),
    infoSize: buf.readUInt32LE(14),
    width,
    height,
    planes: buf.readUInt16LE(26),
    bpp: buf.readUInt16LE(28),
    compression: buf.readUInt32LE(30),
    rowSize: Math.ceil((width * 3) / 4) * 4,
  }
}

/** RGB triple at top-left-origin (x, y). BMP stores rows bottom-up, BGR, 4-byte aligned. */
function pixel(bmp: Bmp, x: number, y: number): [number, number, number] {
  const row = bmp.height - 1 - y
  const off = bmp.dataOffset + row * bmp.rowSize + x * 3
  return [bmp.buf[off + 2], bmp.buf[off + 1], bmp.buf[off]]
}

/** Count pixels carrying spectral colour (channel spread >= 60), i.e. real prism dispersion, not a flat fill. */
function spectralPixelCount(bmp: Bmp): number {
  let count = 0
  for (let y = 0; y < bmp.height; y += 1) {
    for (let x = 0; x < bmp.width; x += 1) {
      const [r, g, b] = pixel(bmp, x, y)
      if (Math.max(r, g, b) - Math.min(r, g, b) >= 60) count += 1
    }
  }
  return count
}

const BMP_SPECS: ReadonlyArray<{ file: string; width: number; height: number; minSpectral: number }> = [
  { file: 'wizard-banner.bmp', width: 164, height: 314, minSpectral: 400 },
  { file: 'wizard-banner@2x.bmp', width: 328, height: 628, minSpectral: 1600 },
  { file: 'wizard-small.bmp', width: 55, height: 58, minSpectral: 40 },
  { file: 'wizard-small@2x.bmp', width: 110, height: 116, minSpectral: 160 },
]

describe('Inno Setup wizard BMP art (24-bit BI_RGB, #090A0D obsidian canvas)', () => {
  for (const spec of BMP_SPECS) {
    describe(spec.file, () => {
      const bmp = readBmp(`${artDir}${spec.file}`)

      it('has the BM signature (0x42 0x4D) and BITMAPINFOHEADER layout', () => {
        assert.equal(bmp.buf[0], 0x42)
        assert.equal(bmp.buf[1], 0x4d)
        assert.equal(bmp.infoSize, 40)
        assert.equal(bmp.dataOffset, 54)
        assert.equal(bmp.planes, 1)
      })

      it(`is exactly ${spec.width} x ${spec.height} px`, () => {
        assert.equal(bmp.width, spec.width)
        assert.equal(bmp.height, spec.height)
      })

      it('is 24 bits per pixel and uncompressed (BI_RGB = 0)', () => {
        assert.equal(bmp.bpp, 24)
        assert.equal(bmp.compression, 0)
      })

      it('has a consistent file size (header == bytes on disk == offset + padded pixel rows)', () => {
        assert.equal(bmp.fileSize, bmp.buf.length)
        assert.equal(bmp.buf.length, bmp.dataOffset + bmp.rowSize * bmp.height)
      })

      it('has exact #090A0D (9, 10, 13) at all four corner pixels', () => {
        const corners: Array<[number, number]> = [
          [0, 0],
          [bmp.width - 1, 0],
          [0, bmp.height - 1],
          [bmp.width - 1, bmp.height - 1],
        ]
        for (const [x, y] of corners) {
          assert.deepEqual(pixel(bmp, x, y), [9, 10, 13], `corner (${x}, ${y})`)
        }
      })

      it('carries spectral Optical Prism dispersion, not a flat fill', () => {
        assert.ok(
          spectralPixelCount(bmp) >= spec.minSpectral,
          `expected >= ${spec.minSpectral} spectral pixels, got ${spectralPixelCount(bmp)}`,
        )
      })
    })
  }
})

// ---------------------------------------------------------------------------------------------
// bootstrapper-theme.json vs tokens.css / themes.ts
// ---------------------------------------------------------------------------------------------

describe('bootstrapper-theme.json token alignment', () => {
  it('parses as JSON and names the reference-obsidian theme', () => {
    assert.equal(themeManifest.schemaVersion, 1)
    assert.equal(themeManifest.theme, 'reference-obsidian')
  })

  it('backgroundVoid is #090A0D and matches the reference-obsidian surfaceBg in themes.ts', () => {
    assert.equal(themeManifest.backgroundVoid, '#090A0D')
    const match = /id: 'reference-obsidian'[\s\S]*?surfaceBg: '(#[0-9A-Fa-f]{6})'/.exec(themesTs)
    if (match === null) throw new Error('reference-obsidian surfaceBg not found in themes.ts')
    assert.equal(themeManifest.backgroundVoid.toLowerCase(), match[1].toLowerCase())
  })

  const cssBindings: Array<[string, string]> = [
    ['backgroundVoid', '--op-bg-void'],
    ['backgroundMatte', '--op-bg-matte'],
    ['glassSurface1', '--op-glass-1'],
    ['glassSurface2', '--op-glass-2'],
    ['glassSurface3', '--op-glass-3'],
    ['specularRim', '--op-rim-specular'],
    ['borderSubtle', '--op-border-subtle'],
    ['borderStrong', '--op-border-strong'],
    ['inkPrimary', '--op-ink'],
    ['inkMuted', '--op-ink-muted'],
    ['inkFaint', '--op-ink-faint'],
    ['success', '--op-success'],
    ['warning', '--op-warning'],
    ['danger', '--op-danger'],
    ['springCurve', '--op-ease-spring'],
  ]
  for (const [key, cssName] of cssBindings) {
    it(`${key} equals tokens.css ${cssName}`, () => {
      const expected = firstCssVar(tokensCss, cssName)
      assert.ok(expected, `${cssName} not found in tokens.css`)
      assert.equal(normalizeValue(String(themeManifest[key])), expected)
    })
  }

  it('grainOpacity is 0.015 (the 1.5% static micro-grain used by tokens.css)', () => {
    assert.equal(themeManifest.grainOpacity, 0.015)
    assert.match(tokensCss, /opacity='0\.015'/)
  })

  it('accents match the workflow-mode accents in themes.ts (and tokens.css)', () => {
    const fromThemes = themeAccents()
    const fromTokens = tokenAccents()
    const mapping: Array<[string, string]> = [
      ['demosaic', 'demosaic'],
      ['deblur', 'deblur'],
      ['upscale', 'upscale'],
      ['convertSubtitles', 'convert_subtitles'],
    ]
    for (const [jsonKey, mode] of mapping) {
      const hex = String(themeManifest.accents[jsonKey]).toLowerCase()
      assert.equal(hex, fromThemes[mode], `${jsonKey} vs themes.ts ${mode}`)
      assert.equal(hex, fromTokens[mode], `${jsonKey} vs tokens.css ${mode}`)
    }
  })

  it('startupMilestones use the same phases and labels as splash.ts', () => {
    const labels: Record<string, string> = {}
    const re = /^\s+([a-z_]+): '([^']+)',$/gm
    let match: RegExpExecArray | null
    while ((match = re.exec(splashTs)) !== null) labels[match[1]] = match[2]
    const milestones = themeManifest.startupMilestones as Array<{ phase: string; label: string }>
    assert.ok(milestones.length >= 5)
    for (const milestone of milestones) {
      assert.equal(milestone.label, labels[milestone.phase], `label for ${milestone.phase}`)
    }
    assert.deepEqual(
      milestones.map((m) => m.phase).sort(),
      Object.keys(labels).sort(),
    )
  })
})

// ---------------------------------------------------------------------------------------------
// Splash window: CSP, DOM contract, compositor-only motion, token mirroring
// ---------------------------------------------------------------------------------------------

describe('splash/index.html CSP and DOM contract', () => {
  it('has no inline <script> blocks (every script is an external module)', () => {
    const scripts = [...splashHtml.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)]
    assert.ok(scripts.length >= 1, 'expected the splash.ts module script')
    for (const [, attrs, body] of scripts) {
      assert.match(attrs, /\bsrc=/, 'inline script found')
      assert.equal(body.trim(), '', 'script with a body found')
    }
  })

  it('has no <style> blocks and links the external splash.css instead', () => {
    assert.doesNotMatch(splashHtml, /<style\b/i)
    assert.match(splashHtml, /<link rel="stylesheet" href="\.\/splash\.css"\s*\/?>/)
  })

  it('has no inline event handlers, style attributes or javascript: URLs', () => {
    assert.doesNotMatch(splashHtml, /\son[a-z]+\s*=/i)
    assert.doesNotMatch(splashHtml, /\sstyle\s*=/i)
    assert.doesNotMatch(splashHtml, /javascript:/i)
  })

  it("Tauri CSP keeps script-src 'self' with no unsafe-inline/unsafe-eval", () => {
    const tauriConf = JSON.parse(readText(`${studioRoot}src-tauri/tauri.conf.json`)) as {
      app: { security: { csp: string } }
    }
    const directives = tauriConf.app.security.csp.split(';').map((d) => d.trim())
    const scriptSrc = directives.find((d) => d.startsWith('script-src'))
    assert.ok(scriptSrc, 'script-src directive missing')
    assert.match(scriptSrc, /'self'/)
    assert.doesNotMatch(scriptSrc, /'unsafe-inline'|'unsafe-eval'/)
  })

  it('preserves every DOM id that splash.ts queries', () => {
    const ids = [...splashTs.matchAll(/querySelector(?:<[^>]+>)?\(\s*'#([\w-]+)'\s*\)/g)].map((m) => m[1])
    assert.deepEqual([...new Set(ids)].sort(), ['milestone', 'status-meta'])
    for (const id of ids) {
      assert.ok(splashHtml.includes(`id="${id}"`), `#${id} missing from index.html`)
    }
  })

  it('keeps the module entry pointing at splash.ts and the milestone aria-live region', () => {
    assert.match(splashHtml, /<script type="module" src="\.\/splash\.ts"><\/script>/)
    assert.match(splashHtml, /aria-live="polite"/)
  })

  it('has the inline SVG Optical Prism emblem (no external image references)', () => {
    assert.match(splashHtml, /<svg class="emblem"[^>]*viewBox="0 0 512 512"/)
    assert.doesNotMatch(splashHtml, /<img\b/i)
    assert.doesNotMatch(splashHtml, /href="https?:/i)
  })
})

describe('splash/splash.css compositor-only motion and token mirroring', () => {
  it('has no `transition: all` and only transitions transform/opacity', () => {
    const transitionRe = /(?:^|[\s{;])(transition(?:-property)?)\s*:\s*([^;{}]+)/gm
    let match: RegExpExecArray | null
    while ((match = transitionRe.exec(splashCss)) !== null) {
      const props = match[2].split(',').map((part) => part.trim().split(/\s+/)[0])
      for (const prop of props) {
        assert.notEqual(prop, 'all', `transition: all found: ${match[0]}`)
        assert.ok(['transform', 'opacity', 'none'].includes(prop), `non-compositor transition: ${prop}`)
      }
    }
    assert.doesNotMatch(splashCss, /transition:\s*all\b/)
  })

  it('keyframes animate only transform and opacity (no width/height/top/left/margin)', () => {
    const keyframeRe = /@keyframes\s+([\w-]+)\s*\{/g
    let match: RegExpExecArray | null
    let found = 0
    while ((match = keyframeRe.exec(splashCss)) !== null) {
      found += 1
      const keyframeName = match[1]
      let depth = 1
      let i = keyframeRe.lastIndex
      while (i < splashCss.length && depth > 0) {
        if (splashCss[i] === '{') depth += 1
        else if (splashCss[i] === '}') depth -= 1
        i += 1
      }
      const body = splashCss.slice(keyframeRe.lastIndex, i - 1)
      const declRe = /([a-z-]+)\s*:\s*[^;{}]+;/g
      let decl: RegExpExecArray | null
      while ((decl = declRe.exec(body)) !== null) {
        assert.ok(
          ['transform', 'opacity'].includes(decl[1]),
          `keyframes ${keyframeName} animates non-compositor property "${decl[1]}"`,
        )
      }
    }
    assert.ok(found >= 1, 'expected at least one @keyframes block')
  })

  it('never declares width/height/top/left/right/bottom/margin/padding in an animation or transition', () => {
    const animRe = /(?:^|[\s{;])(animation(?:-name)?|transition(?:-property)?)\s*:\s*([^;{}]+)/gm
    let match: RegExpExecArray | null
    while ((match = animRe.exec(splashCss)) !== null) {
      assert.doesNotMatch(match[2], /\b(width|height|top|left|right|bottom|margin|padding)\b/)
    }
  })

  it('beam is a scaleX progress bar anchored to the left edge', () => {
    assert.match(splashCss, /\.beam\s*\{[^}]*transform-origin:\s*left/)
    assert.match(splashCss, /\.beam\s*\{[^}]*transform:\s*scaleX\(0\)/)
    assert.match(splashCss, /\.beam\s*\{[^}]*animation:\s*prism-fill\b/)
  })

  it('has a 1px top specular rim and a static grain tile (neither animated)', () => {
    assert.match(splashCss, /main::after\s*\{[^}]*height:\s*1px/)
    assert.match(splashCss, /main::before\s*\{[^}]*background-image:\s*var\(--op-grain-tile\)/)
  })

  it('tabular-nums is applied to the version and status readouts', () => {
    const versionRule = /\.version\s*\{([^}]*)\}/.exec(splashCss)?.[1] ?? ''
    const metaRule = /\.status-meta\s*\{([^}]*)\}/.exec(splashCss)?.[1] ?? ''
    assert.match(versionRule, /font-variant-numeric:\s*tabular-nums/)
    assert.match(metaRule, /font-variant-numeric:\s*tabular-nums/)
  })

  it('mirrors tokens.css custom properties by name and value', () => {
    const declRe = /(--op-[\w-]+)\s*:\s*([^;]+);/g
    const mirrored = new Set<string>()
    let match: RegExpExecArray | null
    while ((match = declRe.exec(splashCss)) !== null) {
      const name = match[1]
      if (name.startsWith('--op-spectral-')) continue
      const expected = firstCssVar(tokensCss, name)
      assert.ok(expected, `${name} not defined in tokens.css`)
      assert.equal(normalizeValue(match[2]), expected, `${name} drifted from tokens.css`)
      mirrored.add(name)
    }
    for (const name of ['--op-bg-void', '--op-ink', '--op-ink-muted', '--op-ink-faint', '--op-grain-tile', '--op-ease-spring']) {
      assert.ok(mirrored.has(name), `${name} not mirrored`)
    }
  })

  it('spectral beam colours match the workflow-mode accents in themes.ts', () => {
    const accents = themeAccents()
    const spectral: Record<string, string> = {
      '--op-spectral-cyan': accents.demosaic,
      '--op-spectral-amber': accents.deblur,
      '--op-spectral-violet': accents.upscale,
      '--op-spectral-emerald': accents.convert_subtitles,
    }
    for (const [name, hex] of Object.entries(spectral)) {
      const re = new RegExp(`${name}:\\s*([^;]+);`)
      assert.equal(re.exec(splashCss)?.[1].trim().toLowerCase(), hex, `${name}`)
    }
  })
})
