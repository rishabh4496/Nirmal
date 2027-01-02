#!/usr/bin/env node
/**
 * Visual QA runner for nirmal-studio's "Optical Prism Darkroom" UI. Windows-first, zero npm dependencies.
 *
 * Browser drivers (selected with --driver auto|playwright|cdp, default auto):
 *   - playwright: used only when the `playwright` or `playwright-core` package is resolvable
 *     from the repo root or from nirmal-studio/node_modules. Uses --browser / auto-detected
 *     Edge or Chrome when present, otherwise the Playwright-managed Chromium.
 *   - cdp: launches a locally installed Microsoft Edge (or Chrome) headless with
 *     --remote-debugging-port=0 and talks to it over the Chrome DevTools Protocol using the
 *     built-in WebSocket of Node >= 22. Nothing is downloaded or installed.
 *
 * Usage:
 *   node scripts/verify_studio_visual_qa.mjs [--url http://127.0.0.1:PORT]
 *        [--out-dir <path>] [--report-json <path>]
 *        [--driver auto|playwright|cdp] [--browser <exe>]
 *
 * Without --url, `vite preview` is started on a free 127.0.0.1 port serving nirmal-studio/dist
 * and its whole process tree is killed in `finally`.
 *
 * Matrix:
 *   - 3 viewports x 5 Optical Prism themes = 15 Studio combos. Each combo runs DOM checks,
 *     a workflow-mode sweep, Model Hub / bottom-dock drawer / TopBar Terminal tab / InfoTip toggles,
 *     a Scene RAF check and one PNG screenshot named <viewport>-<themeId>.png.
 *   - 1 first-boot splash continuity check at 520x320 (<url>/splash/index.html), one PNG
 *     named splash-optical-prism.png.
 *
 * Exit codes: 0 = every check passed; 1 = any check failed or the run could not complete.
 */
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import http from 'node:http'
import { createRequire } from 'node:module'
import net from 'node:net'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url))
const STUDIO_DIR = path.resolve(SCRIPT_DIR, '..', 'nirmal-studio')
const DEFAULT_OUT_DIR = path.resolve(SCRIPT_DIR, '..', 'temp', 'visual-qa')
const THEME_STORAGE_KEY = 'nirmal.theme-workspace.v1'
const VIEWPORTS = [
  { width: 1480, height: 940 },
  { width: 1280, height: 760 },
  { width: 960, height: 640 },
].map((vp) => ({ ...vp, label: `${vp.width}x${vp.height}` }))
// `animated` mirrors nirmal-studio/src/scene/themes.ts; `expectedDocTheme` mirrors layout/Studio.tsx.
const THEMES = [
  { id: 'reference-obsidian', expectedDocTheme: 'mineral', animated: false },
  { id: 'prism-caustics', expectedDocTheme: 'mineral', animated: true },
  { id: 'anamorphic-bokeh', expectedDocTheme: 'mineral', animated: true },
  { id: 'pixel-dissolve-lattice', expectedDocTheme: 'mineral', animated: true },
  { id: 'frosted-silica', expectedDocTheme: 'paper', animated: true },
]
const WORKFLOW_MODES = ['demosaic', 'deblur', 'upscale', 'convert_subtitles']
const BOTTOM_DRAWERS = ['Queue', 'Problems']
const SPLASH_VIEWPORT = { width: 520, height: 320, label: '520x320' }
const SPLASH_THEME_COLOR = '#090A0D'
const READY_TIMEOUT_MS = 20000
const SETTLE_MS = 400
const ACTION_TIMEOUT_MS = 4000
const RAF_WINDOW_MS = 300

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

// ---------------------------------------------------------------- args

function parseArgs(argv) {
  const opts = { url: null, outDir: null, reportJson: null, driver: 'auto', browser: null, help: false }
  const flags = { '--url': 'url', '--out-dir': 'outDir', '--report-json': 'reportJson', '--driver': 'driver', '--browser': 'browser' }
  for (let i = 0; i < argv.length; i += 1) {
    let flag = argv[i]
    let inline = null
    const eq = flag.indexOf('=')
    if (flag.startsWith('--') && eq > 0) {
      inline = flag.slice(eq + 1)
      flag = flag.slice(0, eq)
    }
    if (flag === '--help' || flag === '-h') {
      opts.help = true
      continue
    }
    const key = flags[flag]
    if (!key) throw new Error(`Unknown argument: ${flag}`)
    const value = inline ?? argv[++i]
    if (value === undefined || value.startsWith('--')) throw new Error(`Missing value for ${flag}`)
    opts[key] = value
  }
  if (!['auto', 'playwright', 'cdp'].includes(opts.driver)) {
    throw new Error(`--driver must be auto, playwright or cdp (got "${opts.driver}")`)
  }
  if (opts.url !== null) {
    const parsed = new URL(opts.url)
    if (parsed.protocol !== 'http:') throw new Error(`--url must be http:// (got "${opts.url}")`)
  }
  return opts
}

function usage() {
  return [
    'Usage: node scripts/verify_studio_visual_qa.mjs [options]',
    '  --url <http://127.0.0.1:PORT>  Test a running server instead of starting vite preview.',
    `  --out-dir <path>               Screenshot directory (default ${DEFAULT_OUT_DIR}).`,
    '  --report-json <path>           JSON report (default <out-dir>/visual-qa-report.json).',
    '  --driver auto|playwright|cdp   Browser driver (default auto: Playwright if installed, else CDP).',
    '  --browser <exe>                Chromium-family executable (default: Edge, then Chrome).',
  ].join('\n')
}

// ---------------------------------------------------------------- process / network helpers

function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.unref()
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address()
      server.close(() => resolve(port))
    })
  })
}

function httpOk(url) {
  return new Promise((resolve) => {
    const req = http.get(url, (res) => {
      res.resume()
      resolve(res.statusCode !== undefined && res.statusCode >= 200 && res.statusCode < 400)
    })
    req.on('error', () => resolve(false))
    req.setTimeout(2000, () => {
      req.destroy()
      resolve(false)
    })
  })
}

/** Kills a process and all of its children. taskkill /T is the Windows tree kill. */
function killProcessTree(pid) {
  if (!pid) return
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
    return
  }
  try {
    process.kill(-pid, 'SIGKILL')
  } catch {
    try {
      process.kill(pid, 'SIGKILL')
    } catch {
      // already gone
    }
  }
}

async function waitForPortClosed(url, timeoutMs) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (!(await httpOk(url))) return true
    await sleep(200)
  }
  return false
}

// ---------------------------------------------------------------- vite preview

async function startPreviewServer() {
  const indexHtml = path.join(STUDIO_DIR, 'dist', 'index.html')
  if (!existsSync(indexHtml)) {
    throw new Error(`Missing ${indexHtml}. Run "npm run build" in nirmal-studio first.`)
  }
  const viteBin = path.join(STUDIO_DIR, 'node_modules', 'vite', 'bin', 'vite.js')
  if (!existsSync(viteBin)) {
    throw new Error('vite is not installed in nirmal-studio. Run "npm ci" in nirmal-studio first.')
  }
  const port = await freePort()
  const url = `http://127.0.0.1:${port}`
  let output = ''
  let exited = false
  const child = spawn(
    process.execPath,
    [viteBin, 'preview', '--host', '127.0.0.1', '--port', String(port), '--strictPort'],
    {
      cwd: STUDIO_DIR,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      detached: process.platform !== 'win32',
    },
  )
  child.stdout.on('data', (chunk) => { output += chunk })
  child.stderr.on('data', (chunk) => { output += chunk })
  child.on('exit', () => { exited = true })

  const deadline = Date.now() + 30000
  while (Date.now() < deadline) {
    if (exited) break
    if (await httpOk(`${url}/`)) {
      return { url, pid: child.pid, port }
    }
    await sleep(250)
  }
  killProcessTree(child.pid)
  throw new Error(`vite preview did not become ready on ${url}.\n${output.slice(-2000)}`)
}

// ---------------------------------------------------------------- browser discovery

function browserCandidates() {
  if (process.platform === 'win32') {
    const pf = process.env.ProgramFiles ?? 'C:\\Program Files'
    const pf86 = process.env['ProgramFiles(x86)'] ?? 'C:\\Program Files (x86)'
    const local = process.env.LOCALAPPDATA ?? ''
    return [
      path.join(pf86, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(pf, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(local, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(pf, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(pf86, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(local, 'Google', 'Chrome', 'Application', 'chrome.exe'),
    ]
  }
  if (process.platform === 'darwin') {
    return [
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    ]
  }
  return ['/usr/bin/microsoft-edge', '/usr/bin/google-chrome', '/usr/bin/chromium']
}

function findBrowser(explicit) {
  if (explicit) {
    if (!existsSync(explicit)) throw new Error(`--browser not found: ${explicit}`)
    return explicit
  }
  return browserCandidates().find((candidate) => existsSync(candidate)) ?? null
}

async function loadPlaywright() {
  const fromStudio = createRequire(path.join(STUDIO_DIR, 'package.json'))
  const fromHere = createRequire(import.meta.url)
  for (const name of ['playwright', 'playwright-core']) {
    try {
      return await import(name)
    } catch {
      // not resolvable from this location
    }
    for (const req of [fromStudio, fromHere]) {
      try {
        return req(name)
      } catch {
        // not resolvable from this location
      }
    }
  }
  return null
}

// ---------------------------------------------------------------- Playwright driver

async function createPlaywrightDriver(pw, browserPath) {
  const chromium = pw.chromium ?? pw.default?.chromium
  if (!chromium) throw new Error('The Playwright module does not export chromium.')
  const browser = await chromium.launch({
    headless: true,
    ...(browserPath ? { executablePath: browserPath } : {}),
  })
  return {
    name: 'playwright',
    browserPath: browserPath ?? '(playwright-managed chromium)',
    browserVersion: browser.version(),
    async newPage(viewport) {
      const context = await browser.newContext({
        viewport: { width: viewport.width, height: viewport.height },
        deviceScaleFactor: 1,
      })
      const page = await context.newPage()
      const log = { pageErrors: [], consoleErrors: [] }
      page.on('pageerror', (err) => log.pageErrors.push(err.message))
      page.on('console', (msg) => {
        if (msg.type() !== 'error') return
        const url = msg.location()?.url
        log.consoleErrors.push(url ? `${msg.text()} (${url})` : msg.text())
      })
      return {
        log,
        addInitScript: (source) => page.addInitScript(source),
        goto: (url) => page.goto(url, { waitUntil: 'load', timeout: 30000 }),
        evaluate: (expression) => page.evaluate(expression),
        screenshot: (file) => page.screenshot({ path: file, type: 'png' }),
        pressKey: (key) => page.keyboard.press(key),
        setReducedMotion: (value) => page.emulateMedia({ reducedMotion: value }),
        close: () => context.close(),
      }
    },
    async close() {
      await browser.close()
    },
  }
}

// ---------------------------------------------------------------- CDP driver (Edge / Chrome)

class CdpConnection {
  constructor(ws) {
    this.ws = ws
    this.seq = 0
    this.pending = new Map()
    this.handlers = new Set()
    ws.addEventListener('message', (event) => {
      const msg = JSON.parse(String(event.data))
      if (msg.id !== undefined) {
        const waiter = this.pending.get(msg.id)
        if (!waiter) return
        this.pending.delete(msg.id)
        if (msg.error) waiter.reject(new Error(`${waiter.method}: ${msg.error.message}`))
        else waiter.resolve(msg.result ?? {})
        return
      }
      for (const handler of this.handlers) handler(msg)
    })
    ws.addEventListener('close', () => {
      for (const waiter of this.pending.values()) waiter.reject(new Error('CDP connection closed'))
      this.pending.clear()
    })
  }

  send(method, params = {}, sessionId) {
    const id = ++this.seq
    const payload = { id, method, params }
    if (sessionId) payload.sessionId = sessionId
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id)
        reject(new Error(`CDP timeout: ${method}`))
      }, 30000)
      this.pending.set(id, {
        method,
        resolve: (value) => { clearTimeout(timer); resolve(value) },
        reject: (error) => { clearTimeout(timer); reject(error) },
      })
      this.ws.send(JSON.stringify(payload))
    })
  }

  on(handler) {
    this.handlers.add(handler)
    return () => this.handlers.delete(handler)
  }

  waitForEvent(sessionId, method, timeoutMs) {
    return new Promise((resolve, reject) => {
      let off = () => {}
      const timer = setTimeout(() => {
        off()
        reject(new Error(`Timed out waiting for ${method}`))
      }, timeoutMs)
      off = this.on((msg) => {
        if (msg.method === method && msg.sessionId === sessionId) {
          clearTimeout(timer)
          off()
          resolve(msg.params)
        }
      })
    })
  }
}

async function launchCdpBrowser(browserPath) {
  const userDataDir = await mkdtemp(path.join(tmpdir(), 'nirmal-vqa-'))
  let exited = false
  const child = spawn(browserPath, [
    '--headless=new',
    '--remote-debugging-address=127.0.0.1',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDataDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-extensions',
    '--disable-background-networking',
    '--disable-gpu',
    '--hide-scrollbars',
    'about:blank',
  ], {
    stdio: 'ignore',
    windowsHide: true,
    detached: process.platform !== 'win32',
  })
  child.on('exit', () => { exited = true })

  const cleanup = async () => {
    killProcessTree(child.pid)
    for (let attempt = 0; attempt < 10; attempt += 1) {
      try {
        await rm(userDataDir, { recursive: true, force: true })
        return
      } catch {
        await sleep(300)
      }
    }
  }

  // Chromium writes "<port>\n<websocket path>" to DevToolsActivePort once it is listening.
  const portFile = path.join(userDataDir, 'DevToolsActivePort')
  const deadline = Date.now() + 20000
  let lines = null
  while (Date.now() < deadline) {
    if (exited) {
      await cleanup()
      throw new Error(`Browser exited before exposing DevTools: ${browserPath}`)
    }
    if (existsSync(portFile)) {
      const parts = readFileSync(portFile, 'utf8').split(/\r?\n/)
      if (parts.length >= 2 && parts[0] && parts[1]) {
        lines = parts
        break
      }
    }
    await sleep(100)
  }
  if (!lines) {
    await cleanup()
    throw new Error(`Timed out waiting for DevTools in ${browserPath}`)
  }

  const ws = new WebSocket(`ws://127.0.0.1:${lines[0]}${lines[1]}`)
  try {
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true })
      ws.addEventListener('error', () => reject(new Error('CDP websocket failed to open')), { once: true })
    })
  } catch (err) {
    await cleanup()
    throw err
  }
  return { conn: new CdpConnection(ws), child, cleanup }
}

async function createCdpDriver(browserPath) {
  if (typeof WebSocket === 'undefined') {
    throw new Error(`The CDP driver needs the global WebSocket of Node 22+ (running ${process.version}).`)
  }
  const launched = await launchCdpBrowser(browserPath)
  const conn = launched.conn
  const { product } = await conn.send('Browser.getVersion')
  return {
    name: 'cdp',
    browserPath,
    browserVersion: product,
    async newPage(viewport) {
      const { targetId } = await conn.send('Target.createTarget', { url: 'about:blank' })
      const { sessionId } = await conn.send('Target.attachToTarget', { targetId, flatten: true })
      const log = { pageErrors: [], consoleErrors: [] }
      const off = conn.on((msg) => {
        if (msg.sessionId !== sessionId) return
        if (msg.method === 'Runtime.exceptionThrown') {
          const details = msg.params.exceptionDetails ?? {}
          log.pageErrors.push(details.exception?.description ?? details.text ?? 'uncaught exception')
        } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
          log.consoleErrors.push((msg.params.args ?? []).map(remoteValueText).join(' '))
        } else if (msg.method === 'Log.entryAdded' && msg.params.entry?.level === 'error') {
          const entry = msg.params.entry
          log.consoleErrors.push(entry.url ? `${entry.text} (${entry.url})` : entry.text)
        }
      })
      await conn.send('Page.enable', {}, sessionId)
      await conn.send('Runtime.enable', {}, sessionId)
      await conn.send('Log.enable', {}, sessionId)
      await conn.send('Emulation.setDeviceMetricsOverride', {
        width: viewport.width,
        height: viewport.height,
        deviceScaleFactor: 1,
        mobile: false,
      }, sessionId)
      return {
        log,
        addInitScript: (source) =>
          conn.send('Page.addScriptToEvaluateOnNewDocument', { source }, sessionId),
        async goto(url) {
          const loaded = conn.waitForEvent(sessionId, 'Page.loadEventFired', 30000)
          loaded.catch(() => {})
          await conn.send('Page.navigate', { url }, sessionId)
          await loaded
        },
        async evaluate(expression) {
          const result = await conn.send('Runtime.evaluate', {
            expression,
            returnByValue: true,
            awaitPromise: true,
          }, sessionId)
          if (result.exceptionDetails) {
            throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text)
          }
          return result.result?.value
        },
        async screenshot(file) {
          const { data } = await conn.send('Page.captureScreenshot', { format: 'png' }, sessionId)
          await writeFile(file, Buffer.from(data, 'base64'))
        },
        async pressKey(key) {
          const keys = {
            Escape: { code: 'Escape', key: 'Escape', windowsVirtualKeyCode: 27, nativeVirtualKeyCode: 27 },
          }
          const spec = keys[key] ?? { key }
          await conn.send('Input.dispatchKeyEvent', { type: 'keyDown', ...spec }, sessionId)
          await conn.send('Input.dispatchKeyEvent', { type: 'keyUp', ...spec }, sessionId)
        },
        setReducedMotion: (value) => conn.send('Emulation.setEmulatedMedia', {
          features: [{ name: 'prefers-reduced-motion', value }],
        }, sessionId),
        async close() {
          off()
          await conn.send('Target.closeTarget', { targetId }).catch(() => {})
        },
      }
    },
    async close() {
      try {
        launched.conn.ws.close()
      } catch {
        // ignore
      }
      await launched.cleanup()
    },
  }
}

function remoteValueText(arg) {
  if (!arg) return ''
  if (arg.value !== undefined) return typeof arg.value === 'string' ? arg.value : JSON.stringify(arg.value)
  return arg.description ?? arg.unserializableValue ?? arg.type ?? ''
}

async function createDriver(opts) {
  const browserPath = findBrowser(opts.browser)
  if (opts.driver !== 'cdp') {
    const pw = await loadPlaywright()
    if (pw) return createPlaywrightDriver(pw, browserPath)
    if (opts.driver === 'playwright') {
      throw new Error('--driver playwright requested but no playwright package is resolvable.')
    }
  }
  if (!browserPath) {
    throw new Error('No Chromium-family browser found. Install Microsoft Edge or pass --browser <exe>.')
  }
  return createCdpDriver(browserPath)
}

// ---------------------------------------------------------------- Node-side colour helpers

/** Parses the rgb()/rgba() string returned by getComputedStyle. */
function parseCssRgb(css) {
  const match = /rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/.exec(String(css))
  return match ? [Number(match[1]), Number(match[2]), Number(match[3])] : null
}

/** WCAG relative luminance of an [r, g, b] triple in 0..255. */
function relativeLuminance([r, g, b]) {
  const linear = (channel) => {
    const s = channel / 255
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
}

// ---------------------------------------------------------------- in-page helpers
// Every function below is serialized with toString() and evaluated inside the page, so it
// must be self-contained (no references to Node-side variables or to sibling helpers).

function inPage(fn, ...args) {
  return `(${fn.toString()})(${args.map((arg) => JSON.stringify(arg)).join(', ')})`
}

function pageReady() {
  return Boolean(
    document.querySelector('.op-studio-root') &&
    document.querySelector('.op-topbar') &&
    document.querySelector('nav[aria-label="Workflow mode"]'),
  )
}

function themeSettled(themeId, docTheme) {
  const root = document.querySelector('.op-studio-root')
  const select = document.querySelector('select[aria-label="Optical Prism theme"]')
  return Boolean(
    root && root.getAttribute('data-optical-theme') === themeId &&
    select && select.value === themeId &&
    document.documentElement.getAttribute('data-nirmal-theme') === docTheme,
  )
}

function readStudioState() {
  const root = document.querySelector('.op-studio-root')
  const select = document.querySelector('select[aria-label="Optical Prism theme"]')
  return {
    root: Boolean(root),
    topbar: Boolean(document.querySelector('.op-topbar')),
    modeNav: Boolean(document.querySelector('nav[aria-label="Workflow mode"]')),
    opticalTheme: root ? root.getAttribute('data-optical-theme') : null,
    select: select ? select.value : null,
    docTheme: document.documentElement.getAttribute('data-nirmal-theme'),
    workflowMode: root ? root.getAttribute('data-workflow-mode') : null,
  }
}

function readOverflow() {
  const root = document.documentElement
  return { scrollWidth: root.scrollWidth, innerWidth: window.innerWidth }
}

function readRegions() {
  const box = (selector) => {
    const el = document.querySelector(selector)
    if (!el) return { mounted: false, visible: false, width: 0, height: 0 }
    const rect = el.getBoundingClientRect()
    const style = getComputedStyle(el)
    const visible = rect.width > 0 && rect.height > 0 && style.display !== 'none' && style.visibility !== 'hidden'
    return { mounted: true, visible, width: Math.round(rect.width), height: Math.round(rect.height) }
  }
  const title = document.querySelector('.op-topbar-title')
  return {
    titleText: title ? (title.textContent || '').trim() : null,
    title: box('.op-topbar-title'),
    left: box('.op-studio-left'),
    center: box('.op-studio-center'),
    right: box('.op-studio-right'),
    timeline: box('.op-studio-timeline'),
    backdrop: box('.op-studio-root > [data-optical-mode] > canvas'),
  }
}

function readBackdrop() {
  const el = document.querySelector('.op-studio-root > [data-optical-mode]')
  if (!el) return null
  return {
    css: getComputedStyle(el).backgroundColor,
    paused: el.getAttribute('data-optical-paused'),
    mode: el.getAttribute('data-optical-mode'),
  }
}

function readRenderingState() {
  const el = document.querySelector('.op-studio-root > [data-optical-mode]')
  const canvas = document.querySelector('.op-studio-root > [data-optical-mode] > canvas')
  return {
    rendering: document.documentElement.hasAttribute('data-rendering'),
    calm: document.documentElement.hasAttribute('data-calm'),
    paused: el ? el.getAttribute('data-optical-paused') : null,
    canvasMounted: Boolean(canvas),
  }
}

/**
 * Installs a one-time wrapper around window.requestAnimationFrame that counts calls and
 * attributes each call to the bundle file that made it. Returns the running totals.
 */
function rafCallCount() {
  if (!window.__nirmalRafWrapped) {
    const original = window.requestAnimationFrame.bind(window)
    window.__nirmalRafCalls = 0
    window.__nirmalRafSources = {}
    window.requestAnimationFrame = function countedRequestAnimationFrame(callback) {
      window.__nirmalRafCalls += 1
      const caller = String(new Error().stack || '').split('\n')[2] || ''
      const match = /([A-Za-z0-9_.-]+\.js)/.exec(caller)
      const key = match ? match[1] : 'unknown'
      window.__nirmalRafSources[key] = (window.__nirmalRafSources[key] || 0) + 1
      return original(callback)
    }
    window.__nirmalRafWrapped = true
  }
  return { count: window.__nirmalRafCalls, sources: { ...window.__nirmalRafSources } }
}


function modeSettled(mode) {
  const pill = document.querySelector(`.op-mode-pill[data-mode="${mode}"]`)
  const root = document.querySelector('.op-studio-root')
  return Boolean(
    pill && pill.getAttribute('aria-pressed') === 'true' &&
    root && root.getAttribute('data-workflow-mode') === mode &&
    document.querySelectorAll('.op-mode-pill[aria-pressed="true"]').length === 1,
  )
}

/** Clicks the first element matching `selector` whose label is `text` (exact or prefix; null = any). */
function clickControl(selector, text) {
  const el = Array.from(document.querySelectorAll(selector)).find((node) => {
    const label = (node.textContent || '').trim()
    return text === null || label === text || label.startsWith(text)
  })
  if (!el) return { found: false, hit: false }
  const rect = el.getBoundingClientRect()
  const top = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2)
  const hit = Boolean(top && (top === el || el.contains(top)))
  el.click()
  return { found: true, hit }
}

/** True when the Model Hub trigger reports the expected state and the dialog is mounted iff open. */
function modelHubIs(open) {
  const trigger = Array.from(document.querySelectorAll('button[aria-haspopup="dialog"]'))
    .find((node) => (node.textContent || '').trim().startsWith('Model Hub'))
  const dialog = document.querySelector('section[role="dialog"][aria-label="Model Hub"]')
  return Boolean(
    trigger && trigger.getAttribute('aria-expanded') === (open ? 'true' : 'false') &&
    Boolean(dialog) === open,
  )
}

function drawerSettled(selector, text, open) {
  const el = Array.from(document.querySelectorAll(selector)).find((node) => {
    const label = (node.textContent || '').trim()
    return label === text || label.startsWith(text)
  })
  const dock = document.querySelector('.op-bottom-dock')
  if (!el || !dock) return false
  const pressed = el.getAttribute('aria-pressed') === 'true'
  return pressed === open && dock.hasAttribute('hidden') === !open
}

function readDock() {
  const dock = document.querySelector('.op-bottom-dock')
  if (!dock) return { mounted: false, hidden: null, visible: false }
  const rect = dock.getBoundingClientRect()
  return {
    mounted: true,
    hidden: dock.hasAttribute('hidden'),
    visible: rect.width > 0 && rect.height > 0 && getComputedStyle(dock).display !== 'none',
  }
}

function terminalSettled(open) {
  const tab = document.querySelector('.op-topbar .op-terminal-tab')
  const drawer = document.querySelector('[data-testid="live-terminal-drawer"]')
  if (!tab) return false
  const pressed = tab.getAttribute('aria-pressed') === 'true'
  return pressed === open && Boolean(drawer) === open
}

function readTerminalLayout() {
  const topbar = document.querySelector('.op-topbar')
  const drawer = document.querySelector('[data-testid="live-terminal-drawer"]')
  if (!topbar || !drawer) {
    return {
      mounted: Boolean(drawer),
      topbarMounted: Boolean(topbar),
      visible: false,
      belowTopbar: false,
      top: null,
      topbarBottom: null,
      right: null,
      bottom: null,
      innerWidth: window.innerWidth,
      innerHeight: window.innerHeight,
      scrollWidth: document.documentElement.scrollWidth,
    }
  }
  const topbarRect = topbar.getBoundingClientRect()
  const rect = drawer.getBoundingClientRect()
  const style = getComputedStyle(drawer)
  const visible = rect.width > 0 && rect.height > 0 && style.display !== 'none' && style.visibility !== 'hidden'
  return {
    mounted: true,
    topbarMounted: true,
    visible,
    belowTopbar: rect.top >= topbarRect.bottom,
    top: Math.round(rect.top * 10) / 10,
    topbarBottom: Math.round(topbarRect.bottom * 10) / 10,
    right: Math.round(rect.right * 10) / 10,
    bottom: Math.round(rect.bottom * 10) / 10,
    innerWidth: window.innerWidth,
    innerHeight: window.innerHeight,
    scrollWidth: document.documentElement.scrollWidth,
  }
}

function infoTipSettled(open) {
  const trigger = document.querySelector('.op-infotip-trigger')
  if (!trigger) return false
  const expanded = trigger.getAttribute('aria-expanded') === 'true'
  const popover = document.querySelector('.op-infotip-pop')
  if (!open) return !expanded && !popover
  return expanded && Boolean(popover) && getComputedStyle(popover).visibility !== 'hidden'
}

function focusControl(selector) {
  const el = document.querySelector(selector)
  if (!el) return false
  el.focus()
  return document.activeElement === el
}

function readInfoTipLayout() {
  const popover = document.querySelector('.op-infotip-pop')
  if (!popover) {
    return {
      mounted: false,
      visible: false,
      inViewport: false,
      theme: null,
      rect: null,
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }
  }
  const rect = popover.getBoundingClientRect()
  const style = getComputedStyle(popover)
  const visible = rect.width > 0 && rect.height > 0 && style.display !== 'none' && style.visibility !== 'hidden'
  const inViewport = rect.left >= -1 && rect.top >= -1 && rect.right <= window.innerWidth + 1 && rect.bottom <= window.innerHeight + 1
  return {
    mounted: true,
    visible,
    inViewport,
    theme: popover.getAttribute('data-optical-theme'),
    rect: `${Math.round(rect.left)},${Math.round(rect.top)} ${Math.round(rect.width)}x${Math.round(rect.height)}`,
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }
}

function splashMounted() {
  return Boolean(
    document.querySelector('.emblem') &&
    document.querySelector('#milestone') &&
    document.querySelector('#status-meta'),
  )
}

function readSplash() {
  const text = (selector) => {
    const el = document.querySelector(selector)
    return el ? (el.textContent || '').trim() : null
  }
  const meta = document.querySelector('meta[name="theme-color"]')
  return {
    emblem: Boolean(document.querySelector('.emblem')),
    milestone: text('#milestone'),
    statusMeta: text('#status-meta'),
    themeColor: meta ? meta.getAttribute('content') : null,
  }
}

// ---------------------------------------------------------------- matrix runner

async function waitUntil(page, expression, timeoutMs) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      if (await page.evaluate(expression)) return true
    } catch {
      // page may still be navigating
    }
    await sleep(150)
  }
  return false
}

function seedWorkspaceScript(themeId) {
  const state = { theme: themeId, leftBinOpen: true }
  return `(function(){try{localStorage.setItem(${JSON.stringify(THEME_STORAGE_KEY)},${JSON.stringify(JSON.stringify(state))});}catch(e){}})();`
}

/**
 * Counts requestAnimationFrame calls made during a RAF_WINDOW_MS idle window.
 * Returns { count, sources } where sources maps the calling bundle file to its call count.
 */
async function measureRafCalls(page) {
  const start = await page.evaluate(inPage(rafCallCount))
  await sleep(RAF_WINDOW_MS)
  const end = await page.evaluate(inPage(rafCallCount))
  const sources = {}
  for (const [key, total] of Object.entries(end.sources)) {
    const delta = total - (start.sources[key] ?? 0)
    if (delta > 0) sources[key] = delta
  }
  return { count: end.count - start.count, sources }
}

async function runCombo(driver, viewport, theme, url, outDir) {
  const screenshot = `${viewport.label}-${theme.id}.png`
  const result = {
    viewport: viewport.label,
    theme: theme.id,
    expectedDocTheme: theme.expectedDocTheme,
    screenshot,
    passed: false,
    checks: [],
    pageErrors: [],
    consoleErrors: [],
  }
  const check = (id, pass, detail) => {
    result.checks.push({ id, pass: Boolean(pass), detail: String(detail) })
  }

  let page = null
  let motionOverridden = false
  try {
    page = await driver.newPage(viewport)
    await page.addInitScript(seedWorkspaceScript(theme.id))
    await page.goto(url)
    const ready = await waitUntil(page, inPage(pageReady), READY_TIMEOUT_MS)
    check('app-ready', ready, ready
      ? '.op-studio-root, .op-topbar and nav[aria-label="Workflow mode"] mounted'
      : `Studio shell not rendered within ${READY_TIMEOUT_MS} ms`)

    if (ready) {
      await waitUntil(page, inPage(themeSettled, theme.id, theme.expectedDocTheme), ACTION_TIMEOUT_MS)
      await sleep(SETTLE_MS)

      const state = await page.evaluate(inPage(readStudioState))
      const themeOk = state.opticalTheme === theme.id &&
        state.select === theme.id &&
        state.docTheme === theme.expectedDocTheme
      check('theme-applied', themeOk,
        `data-optical-theme=${state.opticalTheme} select=${state.select} data-nirmal-theme=${state.docTheme} expected=${theme.expectedDocTheme}`)

      const overflow = await page.evaluate(inPage(readOverflow))
      const overflowOk = overflow.scrollWidth <= overflow.innerWidth + 1
      check('no-horizontal-overflow', overflowOk,
        `scrollWidth=${overflow.scrollWidth} innerWidth=${overflow.innerWidth}`)

      const regions = await page.evaluate(inPage(readRegions))
      const regionNames = ['title', 'left', 'center', 'right', 'timeline', 'backdrop']
      const regionsOk = regions.titleText === 'Nirmal Studio' &&
        regionNames.every((name) => regions[name].mounted && regions[name].visible)
      check('brand-and-core-regions', regionsOk,
        `title="${regions.titleText}" ${regionNames.map((name) => `${name}=${regions[name].width}x${regions[name].height}${regions[name].visible ? '' : '(hidden)'}`).join(' ')}`)

      if (theme.id === 'frosted-silica') {
        const backdrop = await page.evaluate(inPage(readBackdrop))
        const rgb = backdrop ? parseCssRgb(backdrop.css) : null
        const luminance = rgb ? relativeLuminance(rgb) : 0
        check('frosted-silica-daylight-check',
          state.docTheme === 'paper' && luminance > 0.75 && overflowOk,
          `data-nirmal-theme=${state.docTheme} backdrop=${backdrop ? backdrop.css : 'missing'} luminance=${luminance.toFixed(3)} overflowOk=${overflowOk}`)
      }

      await page.screenshot(path.join(outDir, screenshot))

      const sweep = []
      let sweepOk = true
      for (const mode of WORKFLOW_MODES) {
        const click = await page.evaluate(inPage(clickControl, `.op-mode-pill[data-mode="${mode}"]`, null))
        const settled = click.found && click.hit &&
          await waitUntil(page, inPage(modeSettled, mode), ACTION_TIMEOUT_MS)
        sweepOk = sweepOk && settled
        sweep.push(`${mode}:${settled ? 'ok' : 'FAIL'}${click.hit ? '' : '(blocked)'}`)
      }
      const back = await page.evaluate(inPage(clickControl, '.op-mode-pill[data-mode="demosaic"]', null))
      const returned = back.found && back.hit && await waitUntil(page, inPage(modeSettled, 'demosaic'), ACTION_TIMEOUT_MS)
      check('workflow-mode-sweep', sweepOk && returned, `${sweep.join(' ')} return:${returned ? 'demosaic' : 'FAIL'}`)

      const drawerLog = []
      let drawersOk = true
      // Model Hub is a modal dialog: open it from the top-bar trigger, close it from the dialog's own
      // Close button (the backdrop covers the trigger while open, so the trigger is not a close path).
      const hubTrigger = 'button[aria-haspopup="dialog"]'
      const hubDialogClose = 'section[role="dialog"][aria-label="Model Hub"] button'
      const hubOpen = await page.evaluate(inPage(clickControl, hubTrigger, 'Model Hub'))
      const hubOpened = hubOpen.found && hubOpen.hit &&
        await waitUntil(page, inPage(modelHubIs, true), ACTION_TIMEOUT_MS)
      const hubClose = await page.evaluate(inPage(clickControl, hubDialogClose, 'Close'))
      const hubClosed = hubClose.found && hubClose.hit &&
        await waitUntil(page, inPage(modelHubIs, false), ACTION_TIMEOUT_MS)
      drawersOk = drawersOk && hubOpened && hubClosed
      drawerLog.push(`modelHub[open:found=${hubOpen.found},hit=${hubOpen.hit};close:found=${hubClose.found},hit=${hubClose.hit}]:${hubOpened && hubClosed ? 'ok' : 'FAIL'}`)

      const drawerSelector = '.op-studio-timeline nav[aria-label="Bottom drawers"] button'
      for (const label of BOTTOM_DRAWERS) {
        const open = await page.evaluate(inPage(clickControl, drawerSelector, label))
        const opened = open.found && open.hit &&
          await waitUntil(page, inPage(drawerSettled, drawerSelector, label, true), ACTION_TIMEOUT_MS)
        const dockVisible = opened && (await page.evaluate(inPage(readDock))).visible
        const close = await page.evaluate(inPage(clickControl, drawerSelector, label))
        const closed = close.found && close.hit &&
          await waitUntil(page, inPage(drawerSettled, drawerSelector, label, false), ACTION_TIMEOUT_MS)
        const ok = opened && dockVisible && closed
        drawersOk = drawersOk && ok
        drawerLog.push(`${label.toLowerCase()}:${ok ? 'ok' : 'FAIL'}`)
      }
      const dockAfter = await page.evaluate(inPage(readDock))
      const termOpen = await page.evaluate(inPage(clickControl, '.op-topbar .op-terminal-tab', null))
      const termOpened = termOpen.found && termOpen.hit &&
        await waitUntil(page, inPage(terminalSettled, true), ACTION_TIMEOUT_MS)
      let termLayout = null
      let termClosed = false
      if (termOpened) {
        await sleep(SETTLE_MS)
        termLayout = await page.evaluate(inPage(readTerminalLayout))
        await page.pressKey('Escape')
        termClosed = await waitUntil(page, inPage(terminalSettled, false), ACTION_TIMEOUT_MS)
      }
      const termNoOverflow = Boolean(termLayout) &&
        termLayout.scrollWidth <= termLayout.innerWidth + 1 &&
        termLayout.right !== null && termLayout.right <= termLayout.innerWidth + 1 &&
        termLayout.bottom !== null && termLayout.bottom <= termLayout.innerHeight + 1
      const termOk = termOpened &&
        Boolean(termLayout) &&
        termLayout.visible &&
        termLayout.belowTopbar &&
        termNoOverflow &&
        termClosed
      drawersOk = drawersOk && termOk
      drawerLog.push(`topbarTerminal[open:found=${termOpen.found},hit=${termOpen.hit},opened=${termOpened};top=${termLayout?.top ?? 'null'},topbarBottom=${termLayout?.topbarBottom ?? 'null'},belowTopbar=${termLayout?.belowTopbar ?? false},noOverflow=${termNoOverflow};escClosed=${termClosed}]:${termOk ? 'ok' : 'FAIL'}`)

      const drawerOverflow = await page.evaluate(inPage(readOverflow))
      const drawerOverflowOk = drawerOverflow.scrollWidth <= drawerOverflow.innerWidth + 1
      const dockOk = dockAfter.mounted && dockAfter.hidden === true
      check('drawers-and-modals', drawersOk && dockOk && drawerOverflowOk,
        `${drawerLog.join(' ')} dockHiddenAfterClose=${dockOk} scrollWidth=${drawerOverflow.scrollWidth} innerWidth=${drawerOverflow.innerWidth}`)

      // Real pointer/keyboard interaction focuses the trigger before clicking it.
      await page.evaluate(inPage(focusControl, '.op-infotip-trigger'))
      const tipOpen = await page.evaluate(inPage(clickControl, '.op-infotip-trigger', null))
      const tipOpened = tipOpen.found && tipOpen.hit &&
        await waitUntil(page, inPage(infoTipSettled, true), ACTION_TIMEOUT_MS)
      let tipLayout = null
      let tipClosed = false
      if (tipOpened) {
        tipLayout = await page.evaluate(inPage(readInfoTipLayout))
        await page.pressKey('Escape')
        tipClosed = await waitUntil(page, inPage(infoTipSettled, false), ACTION_TIMEOUT_MS)
      }
      const tipThemeOk = Boolean(tipLayout) && tipLayout.theme === theme.id
      const tipOverflowOk = Boolean(tipLayout) && tipLayout.scrollWidth <= tipLayout.innerWidth + 1
      const tipOk = tipOpened &&
        Boolean(tipLayout) &&
        tipLayout.visible &&
        tipLayout.inViewport &&
        tipThemeOk &&
        tipOverflowOk &&
        tipClosed
      check('infotip-popover', tipOk,
        `open:found=${tipOpen.found},hit=${tipOpen.hit},opened=${tipOpened} theme=${tipLayout?.theme ?? 'null'} rect=${tipLayout?.rect ?? 'null'} inViewport=${tipLayout?.inViewport ?? false} overflowOk=${tipOverflowOk} escClosed=${tipClosed}`)

      if (theme.id === 'reference-obsidian') {
        const backdropIdle = await page.evaluate(inPage(readBackdrop))
        const idle = await measureRafCalls(page)
        check('scene-zero-gpu-autopause',
          idle.count === 0 && Boolean(backdropIdle) && backdropIdle.paused === 'true',
          `rafCalls=${idle.count} over ${RAF_WINDOW_MS} ms idle (default motion) scene-paused=${backdropIdle ? backdropIdle.paused : 'missing'} callers=${JSON.stringify(idle.sources)}`)

        await page.setReducedMotion('reduce')
        motionOverridden = true
        await sleep(SETTLE_MS)
        const backdropReduced = await page.evaluate(inPage(readBackdrop))
        const reduced = await measureRafCalls(page)
        check('scene-zero-gpu-autopause-reduced-motion',
          reduced.count === 0 && Boolean(backdropReduced) && backdropReduced.paused === 'true',
          `rafCalls=${reduced.count} over ${RAF_WINDOW_MS} ms idle (prefers-reduced-motion: reduce) scene-paused=${backdropReduced ? backdropReduced.paused : 'missing'} callers=${JSON.stringify(reduced.sources)}`)
        await page.setReducedMotion('no-preference')
        motionOverridden = false
      } else if (theme.animated) {
        const liveState = await page.evaluate(inPage(readRenderingState))
        if (liveState.rendering) {
          // Active inference detected on the live page: Scene backdrop must already be paused with 0 RAF ticks.
          const activeRaf = await measureRafCalls(page)
          check('scene-active-inference-zero-raf',
            liveState.paused === 'true' && activeRaf.count === 0,
            `data-rendering=true data-optical-paused=${liveState.paused} rafCalls=${activeRaf.count} over ${RAF_WINDOW_MS} ms callers=${JSON.stringify(activeRaf.sources)}`)
        } else {
          // Control: an animated backdrop must keep requesting frames, proving the counter is live.
          const live = await measureRafCalls(page)
          check('scene-raf-live', live.count > 0 && liveState.paused === 'false',
            `rafCalls=${live.count} over ${RAF_WINDOW_MS} ms idle (animated backdrop) scene-paused=${liveState.paused} callers=${JSON.stringify(live.sources)}`)
          if (theme.id === 'prism-caustics') {
            // Verify Scene.tsx pause contract with the WebGL canvas mounted (exercises the same
            // shouldPauseOpticalScene -> cancelAnimationFrame path as isInferring=true).
            await page.setReducedMotion('reduce')
            motionOverridden = true
            await sleep(SETTLE_MS)
            const pausedState = await page.evaluate(inPage(readRenderingState))
            const pausedRaf = await measureRafCalls(page)
            check('scene-active-pause-zero-raf',
              pausedState.paused === 'true' && pausedState.canvasMounted && pausedRaf.count === 0,
              `data-rendering=${pausedState.rendering} data-optical-paused=${pausedState.paused} canvasMounted=${pausedState.canvasMounted} rafCalls=${pausedRaf.count} over ${RAF_WINDOW_MS} ms (static preview; reduced-motion proxy for shouldPauseOpticalScene) callers=${JSON.stringify(pausedRaf.sources)}`)
            await page.setReducedMotion('no-preference')
            motionOverridden = false
          }
        }
      }
    }
  } catch (err) {
    check('combo-execution', false, err instanceof Error ? err.message : String(err))
  } finally {
    if (page) {
      if (motionOverridden) await page.setReducedMotion('no-preference').catch(() => {})
      result.pageErrors = page.log.pageErrors.slice()
      result.consoleErrors = page.log.consoleErrors.slice()
      await page.close().catch(() => {})
    }
    check('zero-uncaught-page-errors', result.pageErrors.length === 0,
      result.pageErrors.length === 0 ? 'none' : result.pageErrors.slice(0, 5).join(' | '))
    check('zero-console-errors', result.consoleErrors.length === 0,
      result.consoleErrors.length === 0 ? 'none' : result.consoleErrors.slice(0, 5).join(' | '))
    result.passed = result.checks.every((entry) => entry.pass)
  }
  return result
}

async function runSplash(driver, url, outDir) {
  const splashUrl = `${url}/splash/index.html`
  const screenshot = 'splash-optical-prism.png'
  const result = {
    url: splashUrl,
    viewport: SPLASH_VIEWPORT.label,
    screenshot,
    passed: false,
    checks: [],
    pageErrors: [],
    consoleErrors: [],
  }
  const check = (id, pass, detail) => {
    result.checks.push({ id, pass: Boolean(pass), detail: String(detail) })
  }

  let page = null
  try {
    page = await driver.newPage(SPLASH_VIEWPORT)
    await page.goto(splashUrl)
    const splashReady = await waitUntil(page, inPage(splashMounted), READY_TIMEOUT_MS)
    const info = await page.evaluate(inPage(readSplash))
    const domOk = splashReady && info.emblem && info.milestone !== null && info.statusMeta !== null
    check('splash-dom', domOk,
      `emblem=${info.emblem} milestone="${info.milestone}" status-meta="${info.statusMeta}"`)
    check('splash-theme-color', info.themeColor !== null && info.themeColor.toUpperCase() === SPLASH_THEME_COLOR,
      `meta[name=theme-color]=${info.themeColor} expected=${SPLASH_THEME_COLOR}`)
    await sleep(SETTLE_MS)
    await page.screenshot(path.join(outDir, screenshot))
  } catch (err) {
    check('splash-execution', false, err instanceof Error ? err.message : String(err))
  } finally {
    if (page) {
      result.pageErrors = page.log.pageErrors.slice()
      result.consoleErrors = page.log.consoleErrors.slice()
      await page.close().catch(() => {})
    }
    check('splash-zero-uncaught-page-errors', result.pageErrors.length === 0,
      result.pageErrors.length === 0 ? 'none' : result.pageErrors.slice(0, 5).join(' | '))
    check('splash-zero-console-errors', result.consoleErrors.length === 0,
      result.consoleErrors.length === 0 ? 'none' : result.consoleErrors.slice(0, 5).join(' | '))
    result.passed = result.checks.every((entry) => entry.pass)
  }
  return result
}

// ---------------------------------------------------------------- report

function writeReportAtomic(reportPath, report) {
  mkdirSync(path.dirname(reportPath), { recursive: true })
  const tmp = `${reportPath}.${process.pid}.tmp`
  writeFileSync(tmp, `${JSON.stringify(report, null, 2)}\n`, 'utf8')
  renameSync(tmp, reportPath)
}

async function main() {
  const opts = parseArgs(process.argv.slice(2))
  if (opts.help) {
    console.log(usage())
    return 0
  }

  const outDir = path.resolve(opts.outDir ?? DEFAULT_OUT_DIR)
  const reportPath = path.resolve(opts.reportJson ?? path.join(outDir, 'visual-qa-report.json'))
  mkdirSync(outDir, { recursive: true })

  const startedAt = new Date()
  const report = {
    schemaVersion: 2,
    tool: 'verify_studio_visual_qa',
    startedAt: startedAt.toISOString(),
    finishedAt: null,
    durationMs: null,
    node: process.version,
    platform: process.platform,
    target: { url: null, managedPreview: opts.url === null, previewStopped: null },
    driver: null,
    matrix: {
      viewports: VIEWPORTS.map((vp) => vp.label),
      themes: THEMES.map(({ id, expectedDocTheme }) => ({ id, expectedDocTheme })),
      workflowModes: WORKFLOW_MODES,
      bottomDrawers: BOTTOM_DRAWERS,
      splash: SPLASH_VIEWPORT.label,
    },
    outDir,
    passed: false,
    summary: { combos: 0, combosPassed: 0, splashPassed: false, checks: 0, checksFailed: 0, screenshots: 0 },
    results: [],
    splash: null,
    screenshots: [],
    fatal: null,
  }

  let preview = null
  let driver = null
  try {
    if (opts.url) {
      report.target.url = opts.url
    } else {
      preview = await startPreviewServer()
      report.target.url = preview.url
    }
    driver = await createDriver(opts)
    report.driver = { name: driver.name, browserPath: driver.browserPath, browserVersion: driver.browserVersion }
    console.log(`Driver: ${driver.name} (${driver.browserVersion}) at ${report.target.url}`)

    for (const viewport of VIEWPORTS) {
      for (const theme of THEMES) {
        const result = await runCombo(driver, viewport, theme, report.target.url, outDir)
        report.results.push(result)
        const failed = result.checks.filter((entry) => !entry.pass).map((entry) => entry.id)
        console.log(`${result.passed ? 'PASS' : 'FAIL'} ${viewport.label} ${theme.id}${failed.length ? ` -> ${failed.join(', ')}` : ''}`)
      }
    }

    report.splash = await runSplash(driver, report.target.url, outDir)
    const splashFailed = report.splash.checks.filter((entry) => !entry.pass).map((entry) => entry.id)
    console.log(`${report.splash.passed ? 'PASS' : 'FAIL'} splash ${SPLASH_VIEWPORT.label}${splashFailed.length ? ` -> ${splashFailed.join(', ')}` : ''}`)
  } catch (err) {
    report.fatal = { message: err instanceof Error ? err.message : String(err) }
    console.error(`Fatal: ${report.fatal.message}`)
  } finally {
    if (driver) {
      await driver.close().catch((err) => console.error(`Browser close failed: ${err.message}`))
    }
    if (preview) {
      killProcessTree(preview.pid)
      report.target.previewStopped = await waitForPortClosed(preview.url, 5000)
    }
    const checks = [...report.results.flatMap((entry) => entry.checks), ...(report.splash?.checks ?? [])]
    const written = [...report.results, ...(report.splash ? [report.splash] : [])].map((entry) => ({
      file: entry.screenshot,
      exists: existsSync(path.join(outDir, entry.screenshot)),
    }))
    report.screenshots = written
    report.summary = {
      combos: report.results.length,
      combosPassed: report.results.filter((entry) => entry.passed).length,
      splashPassed: report.splash?.passed === true,
      checks: checks.length,
      checksFailed: checks.filter((entry) => !entry.pass).length,
      screenshots: written.filter((entry) => entry.exists).length,
    }
    report.passed = report.fatal === null &&
      report.results.length === VIEWPORTS.length * THEMES.length &&
      report.summary.splashPassed &&
      report.summary.checksFailed === 0 &&
      report.summary.screenshots === VIEWPORTS.length * THEMES.length + 1
    report.finishedAt = new Date().toISOString()
    report.durationMs = Date.now() - startedAt.getTime()
    writeReportAtomic(reportPath, report)
    console.log(`Report: ${reportPath}`)
  }

  console.log(`Result: ${report.passed ? 'PASSED' : 'FAILED'} (${report.summary.combosPassed}/${report.summary.combos} studio combos, splash ${report.summary.splashPassed ? 'passed' : 'failed'}, ${report.summary.checksFailed}/${report.summary.checks} checks failed, ${report.summary.screenshots} PNGs)`)
  return report.passed ? 0 : 1
}

main()
  .then((code) => process.exit(code))
  .catch((err) => {
    console.error(err instanceof Error ? err.stack : String(err))
    process.exit(1)
  })
