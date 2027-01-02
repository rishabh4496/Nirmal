/**
 * Wave 5 light-theme focus, LoRA/face deck wrapping, timeline ARIA labels, crop-frame clipping and LoRA timeout fixes.
 * The CSS and TSX components cannot load under Node's type stripping (no JSX), so they are checked against their
 * source, the same way the earlier wave suites guard component wiring. The LoRA client is plain TypeScript and runs
 * directly, with a stubbed fetch and mocked timers standing in for a stalled core.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, it, mock } from 'node:test'

import { fetchLoraModules, LoraClientError } from '../src/lib/loraClient.ts'

const root = fileURLToPath(new URL('../', import.meta.url))
const read = (file: string) => readFileSync(join(root, file), 'utf8')
const lineCount = (file: string) => read(file).split('\n').length
const block = (css: string, selector: string) => css.match(new RegExp(`${selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')} \\{([^}]*)\\}`))?.[1] ?? ''

/** Resolves with the LoraClientError a request rejects with; any other rejection or a resolve fails the test. */
async function rejectionOf(pending: Promise<unknown>): Promise<LoraClientError> {
  try {
    await pending
  } catch (error) {
    if (error instanceof LoraClientError) return error
    throw error
  }
  throw new Error('expected the LoRA request to reject')
}

describe('W5-DCK-01: light-theme focus ring uses the ink accent', () => {
  it('outlines :focus-visible with --op-accent-ink instead of the raw accent', () => {
    const app = read('src/styles/app.css')
    assert.match(app, /:focus-visible \{\s*outline: 2px solid var\(--op-accent-ink\);\s*outline-offset: 2px;\s*\}/)
    assert.doesNotMatch(app, /:focus-visible \{\s*outline: 2px solid var\(--op-accent\);/)
  })

  it('tints a focused splitter pill with the ink accent', () => {
    assert.match(read('src/styles/app.css'), /\.op-splitter:focus-visible \.op-splitter-pill \{\s*background: var\(--op-accent-ink\);\s*\}/)
  })

  it('defines the ink accent token the focus rules depend on', () => {
    assert.match(read('src/styles/tokens.css'), /--op-accent-ink: color-mix\(/)
  })
})

describe('W5-DCK-02: LoRA rows wrap so long .safetensors names never push Remove off the deck', () => {
  it('wraps the row and drops the strength slider to its own line', () => {
    const deck = read('src/styles/deck.css')
    assert.match(deck, /\.op-lora-item \{\s*flex-wrap: wrap;\s*\}/)
    assert.match(deck, /\.op-lora-item > \.op-slider-field \{\s*flex: 1 1 100%;\s*\}/)
  })

  it('lets the toggle label break anywhere and shrink below its content width', () => {
    assert.match(read('src/styles/deck.css'), /\.op-lora-item \.op-toggle > span \{\s*min-width: 0;\s*overflow-wrap: anywhere;\s*\}/)
  })

  it('still renders each adapter as a list item with the Remove button', () => {
    const src = read('src/deck/LoraSection.tsx')
    assert.match(src, /className="op-lora-item"/)
    assert.match(src, />\s*Remove\s*</)
  })
})

describe('W5-DCK-03: long reference face paths wrap inside FaceIdentitySection', () => {
  it('styles .op-reference with wrapping, mono type and the muted ink', () => {
    const decl = block(read('src/styles/deck.css'), '.op-reference')
    assert.ok(decl, '.op-reference rule must exist in deck.css')
    assert.match(decl, /margin: 0;/)
    assert.match(decl, /overflow-wrap: anywhere;/)
    assert.match(decl, /font-family: var\(--op-font-mono\);/)
    assert.match(decl, /font-size: 0\.72rem;/)
    assert.match(decl, /color: var\(--op-ink-muted\);/)
  })

  it('is the class the face reference paragraph renders with', () => {
    assert.match(read('src/deck/FaceIdentitySection.tsx'), /<p className="op-reference" data-testid="face-reference">/)
  })
})

describe('W5-DCK-04: timeline mute and span toggles keep their name and state consistent', () => {
  it('names the mute button with a fixed label and reports muted state through aria-pressed only', () => {
    const src = read('src/editor/TimelineStrip.tsx')
    assert.match(src, /aria-label="Mute audio"\s*\n\s*aria-pressed=\{muted\}/)
    assert.doesNotMatch(src, /aria-label=\{muted \? 'Unmute' : 'Mute'\}/)
  })

  it('does not attach aria-pressed to the span action whose visible verb flips', () => {
    const src = read('src/editor/TimelineStrip.tsx')
    assert.doesNotMatch(src, /aria-pressed=\{!selected\.included\}/)
    assert.match(src, /<button type="button" className="op-btn" onClick=\{\(\) => void toggle\(selected\)\}>/)
    assert.match(src, /\{selected\.included \? 'Exclude span' : 'Include span'\}/)
  })
})

describe('W5-DCK-05/09: crop frame clips at an 8px margin and returns to its exact origin', () => {
  it('clips the layer with an 8px margin so 14px edge handles are not half-cut', () => {
    const src = read('src/paint/CropFrame.tsx')
    assert.match(src, /style=\{\{ pointerEvents: 'none', overflow: 'clip', overflowClipMargin: '8px' \}\}/)
    assert.doesNotMatch(src, /overflow: 'hidden'/)
  })

  it('writes the origin style back to the node when a drag ends exactly where it started', () => {
    const src = read('src/paint/CropFrame.tsx')
    assert.match(
      src,
      /if \(!sameBox\(current\.next, current\.origin\)\) \{\s*stageStore\.setState\(\{ cropBox: current\.next \}\)\s*\} else if \(boxRef\.current\) \{[\s\S]*?Object\.assign\(boxRef\.current\.style, boxStyle\(current\.origin\)\)/,
    )
  })
})

describe('W5-DCK-07: nemo_lora note separates the tooling reason from the next sentence', () => {
  it('keeps a space between the QLoRA reason and the adapter-inference sentence', () => {
    const src = read('src/deck/LoraSection.tsx')
    assert.match(src, /\{status\.nemoFrameworkQlora\.reason\}\{' '\}\s*\n\s*Adapter inference/)
  })
})

describe('W5-DCK-08: a body read that times out is reported as offline, not as invalid JSON', () => {
  const connection = { connected: true, port: 50123, sessionToken: 'test-token', statusMessage: '' }

  // Hangs the body read until the client aborts it. The check covers an abort that fired before json() was called.
  const stalledResponse = (signal: AbortSignal | null | undefined) => ({
    ok: true,
    status: 200,
    json: () => new Promise((_resolve, reject) => {
      const fail = () => reject(new DOMException('The operation was aborted.', 'AbortError'))
      if (signal?.aborted) fail()
      else signal?.addEventListener('abort', fail, { once: true })
    }),
  })

  async function withStubbedFetch<T>(response: (signal: AbortSignal | null | undefined) => unknown, run: () => Promise<T>) {
    const original = globalThis.fetch
    globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => response(init?.signal)) as typeof fetch
    try {
      return await run()
    } finally {
      globalThis.fetch = original
    }
  }

  it('rethrows the 15s request timeout as an offline error with the core-did-not-respond message', async () => {
    mock.timers.enable({ apis: ['setTimeout'] })
    try {
      await withStubbedFetch(
        (signal) => stalledResponse(signal),
        async () => {
          const pending = rejectionOf(fetchLoraModules(connection))
          mock.timers.tick(15_000)
          const error = await pending
          assert.equal(error.kind, 'offline')
          assert.equal(error.message, 'Core API did not respond in time (API may be offline).')
        },
      )
    } finally {
      mock.timers.reset()
    }
  })

  it('still reports a genuinely malformed body as invalid_response', async () => {
    await withStubbedFetch(
      () => ({
        ok: true,
        status: 200,
        json: () => Promise.reject(new SyntaxError('Unexpected token < in JSON')),
      }),
      async () => {
        const error = await rejectionOf(fetchLoraModules(connection))
        assert.equal(error.kind, 'invalid_response')
        assert.match(error.message, /returned non-JSON content/)
      },
    )
  })

  it('reports a caller cancellation during the body read as aborted, not as a timeout', async () => {
    const caller = new AbortController()
    await withStubbedFetch(
      (signal) => stalledResponse(signal),
      async () => {
        const pending = rejectionOf(fetchLoraModules(connection, { signal: caller.signal }))
        caller.abort()
        const error = await pending
        assert.equal(error.kind, 'aborted')
        assert.equal(error.message, 'Request cancelled.')
      },
    )
  })
})

describe('W5 file budgets', () => {
  it('keeps the edited component files under 350 LOC', () => {
    assert.ok(lineCount('src/editor/TimelineStrip.tsx') < 350, 'TimelineStrip.tsx must stay under 350 LOC')
    assert.ok(lineCount('src/paint/CropFrame.tsx') < 350, 'CropFrame.tsx must stay under 350 LOC')
    assert.ok(lineCount('src/deck/LoraSection.tsx') < 350, 'LoraSection.tsx must stay under 350 LOC')
  })
})
