import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { after, afterEach, before, beforeEach, describe, it } from 'node:test'
import { createServer } from 'vite'

let server: Awaited<ReturnType<typeof createServer>>
// Loaded through Vite SSR so the .tsx component and the .ts lib share one module graph.
let studio: Record<string, any>
let originalWindow: unknown

before(async () => {
  server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  const boundary = await server.ssrLoadModule('/src/components/ErrorBoundary.tsx')
  const handlers = await server.ssrLoadModule('/src/lib/globalErrorHandlers.ts')
  studio = { ...boundary, ...handlers }
})

after(async () => {
  await server.close()
})

function Thrower({ error }: { error: Error }): ReactElement {
  throw error
}

/** Builds a real boundary instance, then applies the error state React would set on a caught render error. */
function boundaryWithError(props: Record<string, unknown>, error: Error): any {
  const Boundary = studio.ErrorBoundary
  const instance = new Boundary(props)
  instance.state = { ...instance.state, ...Boundary.getDerivedStateFromError(error) }
  // React's updater is absent outside a mounted tree, so route setState to local state.
  instance.setState = function setState(partial: any) {
    const update = typeof partial === 'function' ? partial(this.state, this.props) : partial
    this.state = { ...this.state, ...update }
  }
  return instance
}

describe('ErrorBoundary', () => {
  it('catches a throwing child and renders a role="alert" fallback', () => {
    const Boundary = studio.ErrorBoundary
    const error = new Error('Preview decode failed')
    // renderToStaticMarkup does not run error boundaries, so the caught state is applied with
    // the same static method React calls on a client-side render error. The child below
    // is the element React would render; it is not rendered here.
    const derived = Boundary.getDerivedStateFromError(error)
    assert.equal(derived.error, error)

    const instance = new Boundary({ scope: 'Preview Monitor', children: createElement(Thrower, { error }) })
    instance.state = { ...instance.state, ...derived }
    const markup = renderToStaticMarkup(instance.render())

    assert.match(markup, /role="alert"/)
    assert.match(markup, /Preview Monitor hit an unexpected error/)
    assert.match(markup, /Preview decode failed/)
    assert.match(markup, />Try Again</)
    assert.match(markup, />Reload Window</)
  })

  it('renders the children unchanged when no error has been caught', () => {
    const Boundary = studio.ErrorBoundary
    const instance = new Boundary({ scope: 'Model Hub', children: createElement('span', null, 'healthy') })
    assert.equal(renderToStaticMarkup(instance.render()), '<span>healthy</span>')
  })

  it('redacts bearer and session tokens from the fallback message', () => {
    const error = new Error('Core request failed: Bearer sk-live-SECRET123 sessionToken=tok_ABCDEF')
    const instance = boundaryWithError({ scope: 'Model Hub', compact: true }, error)
    const markup = renderToStaticMarkup(instance.render())

    assert.doesNotMatch(markup, /SECRET123/)
    assert.doesNotMatch(markup, /tok_ABCDEF/)
    assert.match(markup, /Bearer \[redacted\]/)
  })

  it('omits the window reload action for compact inline fallbacks', () => {
    const instance = boundaryWithError({ scope: 'Preview Monitor', compact: true }, new Error('inline failure'))
    const markup = renderToStaticMarkup(instance.render())
    assert.match(markup, />Try Again</)
    assert.doesNotMatch(markup, />Reload Window</)
  })

  it('uses token-driven CSS variables so the fallback follows the active theme', () => {
    const instance = boundaryWithError({ scope: '3D Pipeline Visualizer' }, new Error('gpu lost'))
    const markup = renderToStaticMarkup(instance.render())
    assert.match(markup, /var\(--nrm-danger/)
    assert.match(markup, /var\(--nrm-text-primary/)
  })

  it('Try Again clears the error state so children render again', () => {
    const instance = boundaryWithError(
      { scope: 'Preview Monitor', children: createElement('span', null, 'recovered') },
      new Error('transient'),
    )
    assert.match(renderToStaticMarkup(instance.render()), /role="alert"/)

    instance.handleTryAgain()
    assert.equal(instance.state.error, null)
    assert.equal(renderToStaticMarkup(instance.render()), '<span>recovered</span>')
  })

  it('resets automatically when resetKey changes and keeps the error for an unchanged key', () => {
    const Boundary = studio.ErrorBoundary
    const error = new Error('clip A failed')
    const state = { error, resetKey: 'clip-a' }

    assert.equal(Boundary.getDerivedStateFromProps({ resetKey: 'clip-a' }, state), null)
    assert.deepEqual(Boundary.getDerivedStateFromProps({ resetKey: 'clip-b' }, state), {
      error: null,
      resetKey: 'clip-b',
    })
    assert.deepEqual(Boundary.getDerivedStateFromProps({ resetKey: 2 }, { error, resetKey: 1 }), {
      error: null,
      resetKey: 2,
    })
  })

  it('forwards caught errors to onError', () => {
    const Boundary = studio.ErrorBoundary
    const calls: Array<{ message: string; componentStack: string | null | undefined }> = []
    const instance = new Boundary({
      scope: 'Nirmal Studio',
      onError: (caught: Error, info: { componentStack?: string | null }) =>
        calls.push({ message: caught.message, componentStack: info.componentStack }),
    })
    instance.componentDidCatch(new Error('render blew up'), { componentStack: '\n    at Preview' })
    assert.deepEqual(calls, [{ message: 'render blew up', componentStack: '\n    at Preview' }])
  })
})

describe('sanitizeRuntimeErrorMessage', () => {
  it('redacts bearer tokens and session fields', () => {
    const out = studio.sanitizeRuntimeErrorMessage('GET failed Authorization: Bearer eyJhbGci.payload-1_2+3/4==')
    assert.doesNotMatch(out, /eyJhbGci/)
    assert.match(out, /Bearer \[redacted\]/)

    const session = studio.sanitizeRuntimeErrorMessage('bad state session_token="live-987654" retry')
    assert.doesNotMatch(session, /live-987654/)
  })

  it('normalizes non-string inputs without throwing', () => {
    assert.equal(studio.sanitizeRuntimeErrorMessage(new Error('plain failure')), 'plain failure')
    assert.equal(studio.sanitizeRuntimeErrorMessage({ message: 'object failure' }), 'object failure')
    assert.equal(studio.sanitizeRuntimeErrorMessage(undefined), 'Unexpected error')
    assert.equal(studio.sanitizeRuntimeErrorMessage('   \n  '), 'Unexpected error')
    const hostile = {
      toString() {
        throw new Error('no string')
      },
    }
    assert.equal(studio.sanitizeRuntimeErrorMessage(hostile), 'Unexpected error')
  })

  it('truncates long messages by code point without splitting surrogate pairs', () => {
    const max = studio.MAX_RUNTIME_ERROR_MESSAGE_LENGTH as number
    const long = studio.sanitizeRuntimeErrorMessage('a'.repeat(2000))
    assert.equal(Array.from(long).length, max)
    assert.ok(long.endsWith('…'))

    const emoji = studio.sanitizeRuntimeErrorMessage('😀'.repeat(600))
    const characters = Array.from(emoji)
    assert.equal(characters.length, max)
    assert.ok(characters.slice(0, -1).every((character) => character === '😀'))
  })
})

describe('installGlobalErrorHandlers', () => {
  let fakeWindow: EventTarget
  let teardown: (() => void) | null

  beforeEach(() => {
    originalWindow = (globalThis as { window?: unknown }).window
    fakeWindow = new EventTarget()
    ;(globalThis as { window?: unknown }).window = fakeWindow
    studio.resetGlobalErrorHistory()
    teardown = null
  })

  afterEach(() => {
    teardown?.()
    if (originalWindow === undefined) {
      delete (globalThis as { window?: unknown }).window
    } else {
      ;(globalThis as { window?: unknown }).window = originalWindow
    }
  })

  function dispatchWindowError(error: unknown, filename = 'file:///app/src/main.tsx') {
    const event = new Event('error')
    Object.defineProperties(event, {
      error: { value: error },
      message: { value: error instanceof Error ? error.message : String(error) },
      filename: { value: filename },
    })
    fakeWindow.dispatchEvent(event)
  }

  function dispatchRejection(reason: unknown) {
    const event = new Event('unhandledrejection')
    Object.defineProperty(event, 'reason', { value: reason })
    fakeWindow.dispatchEvent(event)
  }

  it('captures window error events with sanitized message and source', () => {
    const reports: Array<Record<string, any>> = []
    teardown = studio.installGlobalErrorHandlers((entry: Record<string, any>) => reports.push(entry))

    dispatchWindowError(new Error('boom with Bearer leaked-token-001'))

    assert.equal(reports.length, 1)
    assert.equal(reports[0].kind, 'error')
    assert.equal(reports[0].source, 'file:///app/src/main.tsx')
    assert.doesNotMatch(reports[0].message, /leaked-token-001/)
    assert.match(reports[0].message, /boom with Bearer \[redacted\]/)
    assert.equal(typeof reports[0].timestamp, 'number')
  })

  it('captures unhandled promise rejections', () => {
    const reports: Array<Record<string, any>> = []
    teardown = studio.installGlobalErrorHandlers((entry: Record<string, any>) => reports.push(entry))

    dispatchRejection({ message: 'fetch failed: Bearer rejected-secret-42' })

    assert.equal(reports.length, 1)
    assert.equal(reports[0].kind, 'unhandledrejection')
    assert.equal(reports[0].source, null)
    assert.doesNotMatch(reports[0].message, /rejected-secret-42/)
  })

  it('dispatches nirmal:runtime-error so the Live Terminal can surface crashes', () => {
    const received: Array<Record<string, any>> = []
    fakeWindow.addEventListener(studio.RUNTIME_ERROR_EVENT, (event: Event) => {
      received.push((event as CustomEvent).detail)
    })
    teardown = studio.installGlobalErrorHandlers()

    dispatchWindowError(new Error('terminal surface'))

    assert.equal(received.length, 1)
    assert.equal(received[0].kind, 'error')
    assert.equal(received[0].message, 'terminal surface')
  })

  it('bounds the recent-error history to the newest 50 entries', () => {
    teardown = studio.installGlobalErrorHandlers()

    for (let index = 1; index <= 60; index += 1) {
      dispatchWindowError(new Error(`failure ${index}`))
    }

    const history = studio.getRecentGlobalErrors() as Array<Record<string, any>>
    assert.equal(history.length, studio.MAX_GLOBAL_ERROR_ENTRIES)
    assert.equal(history.length, 50)
    assert.equal(history[0].message, 'failure 11')
    assert.equal(history[49].message, 'failure 60')
  })

  it('removes both listeners on teardown and tolerates a second teardown', () => {
    const reports: Array<Record<string, any>> = []
    const stop = studio.installGlobalErrorHandlers((entry: Record<string, any>) => reports.push(entry))

    dispatchWindowError(new Error('before teardown'))
    stop()
    stop()
    dispatchWindowError(new Error('after teardown'))
    dispatchRejection('after teardown rejection')

    assert.equal(reports.length, 1)
    assert.equal(studio.getRecentGlobalErrors().length, 1)
    teardown = null
  })

  it('keeps capturing when the report callback throws', () => {
    teardown = studio.installGlobalErrorHandlers(() => {
      throw new Error('report sink offline')
    })

    assert.doesNotThrow(() => dispatchWindowError(new Error('still captured')))
    assert.equal(studio.getRecentGlobalErrors().length, 1)
  })
})

describe('PipelineVisualizer3D WebGL cleanup', () => {
  const source = readFileSync(new URL('../src/components/PipelineVisualizer3D.tsx', import.meta.url), 'utf8')

  it('defines a release helper that disposes the renderer then forces context loss', () => {
    const start = source.indexOf('function releaseRendererContext(')
    assert.ok(start >= 0, 'releaseRendererContext helper must exist')
    const body = source.slice(start, source.indexOf('\n}\n', start))
    const disposeAt = body.indexOf('renderer.dispose()')
    const forceAt = body.indexOf('renderer.forceContextLoss()')
    assert.ok(disposeAt >= 0, 'helper must dispose the renderer')
    assert.ok(forceAt > disposeAt, 'forceContextLoss must run after dispose')
    assert.match(body, /typeof renderer\.forceContextLoss === 'function'/)
  })

  it('calls the release helper on unmount and on the failed-init path', () => {
    assert.match(source, /dispose: \(\) => \{[\s\S]*?releaseRendererContext\(renderer\)[\s\S]*?\n {8}\},/)
    assert.match(source, /catch \{[\s\S]*?releaseRendererContext\(renderer\)/)
    assert.doesNotMatch(source, /renderer\?\.dispose\(\)/)
  })
})
