import assert from 'node:assert/strict'
import { readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, it } from 'node:test'

import {
  DEFAULT_OPTICAL_THEME,
  OPTICAL_THEMES,
  OPTICAL_THEME_IDS,
  OPTICAL_THEME_MAP,
  WORKFLOW_MODE_ACCENTS,
  getOpticalTheme,
  getWorkflowModeAccent,
  shouldPauseOpticalScene,
} from '../src/scene/themes.ts'

const STUDIO_ROOT = fileURLToPath(new URL('..', import.meta.url))
const ICONS_DIR = join(STUDIO_ROOT, 'src-tauri', 'icons')
const SCENE_PATH = join(STUDIO_ROOT, 'src', 'scene', 'Scene.tsx')
const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

interface PngInfo {
  width: number
  height: number
  bitDepth: number
  colorType: number
  byteSize: number
}

function parsePngHeader(buf: Buffer): PngInfo {
  assert.ok(buf.length >= 33, `PNG too small: ${buf.length} bytes`)
  assert.ok(buf.subarray(0, 8).equals(PNG_SIGNATURE), 'Invalid PNG signature')
  assert.equal(buf.readUInt32BE(8), 13, 'Unexpected IHDR length')
  assert.equal(buf.subarray(12, 16).toString('ascii'), 'IHDR', 'First chunk must be IHDR')
  return {
    width: buf.readUInt32BE(16),
    height: buf.readUInt32BE(20),
    bitDepth: buf.readUInt8(24),
    colorType: buf.readUInt8(25),
    byteSize: buf.length,
  }
}

describe('Optical Prism theme registry', () => {
  it('defines all 5 switchable Optical Prism backdrops and defaults to reference-obsidian', () => {
    assert.equal(DEFAULT_OPTICAL_THEME, 'reference-obsidian')
    assert.equal(OPTICAL_THEMES.length, 5)
    assert.deepEqual(
      OPTICAL_THEMES.map((t) => t.id),
      [
        'reference-obsidian',
        'prism-caustics',
        'anamorphic-bokeh',
        'pixel-dissolve-lattice',
        'frosted-silica',
      ],
    )
    assert.deepEqual(OPTICAL_THEME_IDS, OPTICAL_THEMES.map((t) => t.id))

    const obsidian = OPTICAL_THEME_MAP['reference-obsidian']
    assert.equal(obsidian.surfaceBg, '#090A0D')
    assert.equal(obsidian.colorScheme, 'dark')
    assert.equal(obsidian.chromaCast, 0)
    assert.equal(obsidian.animated, false)

    const silica = OPTICAL_THEME_MAP['frosted-silica']
    assert.equal(silica.colorScheme, 'light')
    assert.equal(silica.surfaceBg, '#F3F5F8')
    assert.equal(silica.surfaceAlt, '#E7ECF2')
    assert.equal(silica.animated, true)

    for (const id of ['prism-caustics', 'anamorphic-bokeh', 'pixel-dissolve-lattice'] as const) {
      assert.equal(OPTICAL_THEME_MAP[id].colorScheme, 'dark')
      assert.equal(OPTICAL_THEME_MAP[id].animated, true)
    }

    assert.equal(getOpticalTheme('unknown-theme').id, 'reference-obsidian')
    assert.equal(getOpticalTheme('prism-caustics').id, 'prism-caustics')
  })

  it('defines all 4 mode-coded spectral accents', () => {
    assert.equal(WORKFLOW_MODE_ACCENTS.demosaic.hex, '#22D3EE')
    assert.equal(WORKFLOW_MODE_ACCENTS.deblur.hex, '#F59E0B')
    assert.equal(WORKFLOW_MODE_ACCENTS.upscale.hex, '#A78BFA')
    assert.equal(WORKFLOW_MODE_ACCENTS.convert_subtitles.hex, '#10B981')
    assert.equal(getWorkflowModeAccent('unknown').mode, 'demosaic')
    assert.equal(getWorkflowModeAccent('upscale').hex, '#A78BFA')
  })
})

describe('Optical Prism Scene engine & 0%-GPU pause contract', () => {
  it('shouldPauseOpticalScene returns true whenever any pause trigger or static theme is active', () => {
    // Animated themes with all flags clear => animate
    assert.equal(
      shouldPauseOpticalScene({
        theme: 'prism-caustics',
        isInferring: false,
        paused: false,
        documentHidden: false,
        prefersReducedMotion: false,
      }),
      false,
    )
    assert.equal(shouldPauseOpticalScene({ theme: 'anamorphic-bokeh' }), false)
    assert.equal(shouldPauseOpticalScene({ theme: 'pixel-dissolve-lattice' }), false)
    assert.equal(shouldPauseOpticalScene({ theme: 'frosted-silica' }), false)

    // Static reference-obsidian => always paused (0% RAF)
    assert.equal(
      shouldPauseOpticalScene({
        theme: 'reference-obsidian',
        isInferring: false,
        paused: false,
        documentHidden: false,
        prefersReducedMotion: false,
      }),
      true,
    )

    // Each pause trigger independently forces 0%-GPU pause
    assert.equal(shouldPauseOpticalScene({ theme: 'prism-caustics', isInferring: true }), true)
    assert.equal(shouldPauseOpticalScene({ theme: 'anamorphic-bokeh', paused: true }), true)
    assert.equal(shouldPauseOpticalScene({ theme: 'pixel-dissolve-lattice', documentHidden: true }), true)
    assert.equal(shouldPauseOpticalScene({ theme: 'frosted-silica', prefersReducedMotion: true }), true)
  })

  it('keeps Scene.tsx modular (<350 LOC), re-exports helper, and cancels RAF + listeners on pause/unmount', () => {
    const src = readFileSync(SCENE_PATH, 'utf8')
    const lineCount = src.split(/\r?\n/).length
    assert.ok(lineCount < 350, `Expected Scene.tsx < 350 LOC, got ${lineCount}`)
    assert.match(src, /export\s*\{\s*shouldPauseOpticalScene\b/)
    assert.match(src, /cancelAnimationFrame\(/)
    assert.match(src, /requestAnimationFrame\(/)
    assert.match(src, /addEventListener\('visibilitychange'/)
    assert.match(src, /removeEventListener\('visibilitychange'/)
    assert.match(src, /prefers-reduced-motion: reduce/)
    assert.match(src, /disconnect\(\)/)
  })
})

describe('Optical Prism vector, high-DPI PNG, and 7-layer ICO assets', () => {
  it('validates icon.svg geometry and Optical Prism palette', () => {
    const svgPath = join(ICONS_DIR, 'icon.svg')
    const svg = readFileSync(svgPath, 'utf8')
    assert.ok(svg.length > 500, 'icon.svg should be non-trivial')
    assert.match(svg, /viewBox="0 0 512 512"/)
    for (const color of ['#090A0D', '#22D3EE', '#A78BFA', '#F59E0B', '#10B981']) {
      assert.ok(svg.toUpperCase().includes(color), `icon.svg missing spectral color ${color}`)
    }
  })

  it('validates all 6 PNG icons are exact RGBA 8-bit files at required pixel dimensions', () => {
    const expected: Array<[string, number, number]> = [
      ['32x32.png', 32, 32],
      ['64x64.png', 64, 64],
      ['128x128.png', 128, 128],
      ['128x128@2x.png', 256, 256],
      ['256x256.png', 256, 256],
      ['512x512.png', 512, 512],
    ]

    for (const [filename, width, height] of expected) {
      const filePath = join(ICONS_DIR, filename)
      const buf = readFileSync(filePath)
      const info = parsePngHeader(buf)
      assert.equal(info.width, width, `${filename} width mismatch`)
      assert.equal(info.height, height, `${filename} height mismatch`)
      assert.equal(info.bitDepth, 8, `${filename} must be 8-bit`)
      assert.equal(info.colorType, 6, `${filename} must be RGBA (colorType=6)`)
      if (width >= 64) {
        assert.ok(info.byteSize > 1024, `${filename} byte size ${info.byteSize} must be > 1024`)
      } else {
        assert.ok(info.byteSize > 512, `${filename} byte size ${info.byteSize} looks too small`)
      }
    }
  })

  it('validates icon.ico ICONDIR contains all 7 embedded 32-bit RGBA layers', () => {
    const icoPath = join(ICONS_DIR, 'icon.ico')
    const buf = readFileSync(icoPath)
    assert.ok(statSync(icoPath).size > 10_000, 'icon.ico should be non-trivial multi-layer binary')
    assert.equal(buf.readUInt16LE(0), 0, 'ICONDIR idReserved must be 0')
    assert.equal(buf.readUInt16LE(2), 1, 'ICONDIR idType must be 1 (icon)')
    const count = buf.readUInt16LE(4)
    assert.equal(count, 7, `Expected 7 ICO layers, got ${count}`)

    const expectedSizes = [16, 24, 32, 48, 64, 128, 256]
    const seenSizes: number[] = []
    for (let i = 0; i < count; i += 1) {
      const entryOffset = 6 + i * 16
      const wRaw = buf.readUInt8(entryOffset)
      const hRaw = buf.readUInt8(entryOffset + 1)
      const width = wRaw === 0 ? 256 : wRaw
      const height = hRaw === 0 ? 256 : hRaw
      const planes = buf.readUInt16LE(entryOffset + 4)
      const bitCount = buf.readUInt16LE(entryOffset + 6)
      const bytesInRes = buf.readUInt32LE(entryOffset + 8)
      const imageOffset = buf.readUInt32LE(entryOffset + 12)

      assert.equal(width, height, `ICO entry ${i} must be square`)
      assert.equal(planes, 1, `ICO entry ${i} planes must be 1`)
      assert.equal(bitCount, 32, `ICO entry ${i} must be 32-bit RGBA`)
      assert.ok(bytesInRes > 0 && imageOffset + bytesInRes <= buf.length, `ICO entry ${i} out of bounds`)

      const payload = buf.subarray(imageOffset, imageOffset + bytesInRes)
      const png = parsePngHeader(payload)
      assert.equal(png.width, width, `ICO layer ${i} PNG width mismatch`)
      assert.equal(png.height, height, `ICO layer ${i} PNG height mismatch`)
      assert.equal(png.bitDepth, 8, `ICO layer ${i} PNG must be 8-bit`)
      assert.equal(png.colorType, 6, `ICO layer ${i} PNG must be RGBA`)
      seenSizes.push(width)
    }

    assert.deepEqual(seenSizes, expectedSizes)
  })
})
