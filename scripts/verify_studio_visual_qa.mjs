#!/usr/bin/env node
/**
 * Visual QA runner for nirmal-studio. Windows-first, zero npm dependencies.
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
 * Matrix: 3 viewports x 5 modes (mineral, paper, high-contrast, lite, gpu-saver), each with
 * DOM checks, one PNG screenshot of the overview, and a tab sweep over all six tabs.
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
const DEFAULT_OUT_DIR = 'F:\\Nirmal\\temp\\visual-qa'
const PREFERENCES_KEY = 'nirmal.studio-preferences.v1'
const VIEWPORTS = [
  { width: 1480, height: 940 },
  { width: 1280, height: 760 },
  { width: 960, height: 640 },
].map((vp) => ({ ...vp, label: `${vp.width}x${vp.height}` }))
const MODES = [
  { id: 'mineral', theme: 'mineral', lite: false, gpuSaver: false },
  { id: 'paper', theme: 'paper', lite: false, gpuSaver: false },
  { id: 'high-contrast', theme: 'high-contrast', lite: false, gpuSaver: false },
  { id: 'lite', theme: 'mineral', lite: true, gpuSaver: false },
  { id: 'gpu-saver', theme: 'mineral', lite: false, gpuSaver: true },
]
const TAB_IDS = ['overview', 'scan', 'workflow', 'queue', 'adapters', 'system']
const READY_TIMEOUT_MS = 20000
const SETTLE_MS = 400
const TAB_TIMEOUT_MS = 4000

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

// ---------------------------------------------------------------- in-page helpers
// Every function below is serialized with toString() and evaluated inside the page, so it
// must be self-contained (no references to Node-side variables).

function inPage(fn, ...args) {
  return `(${fn.toString()})(${args.map((arg) => JSON.stringify(arg)).join(', ')})`
}

function pageReady() {
  return Boolean(document.querySelector('[role="tablist"]'))
}

function applyModeAttributes(mode) {
  const root = document.documentElement
  if (mode.lite) root.setAttribute('data-nirmal-lite', 'on')
  if (mode.gpuSaver) root.setAttribute('data-nirmal-gpu-saver', 'active')
  return true
}

function readModeState() {
  const root = document.documentElement
  return {
    theme: root.getAttribute('data-nirmal-theme'),
    lite: root.getAttribute('data-nirmal-lite'),
    gpuSaver: root.getAttribute('data-nirmal-gpu-saver'),
  }
}

function readOverflow() {
  const root = document.documentElement
  return { scrollWidth: root.scrollWidth, innerWidth: window.innerWidth }
}

function readH1() {
  const headings = document.querySelectorAll('h1')
  const h1 = headings[0]
  if (!h1) return { present: false, visible: false, count: 0, text: '' }
  const rect = h1.getBoundingClientRect()
  const style = getComputedStyle(h1)
  const visible = rect.width > 0 && rect.height > 0 && style.display !== 'none' &&
    style.visibility !== 'hidden' && Number(style.opacity) > 0
  return { present: true, visible, count: headings.length, text: (h1.textContent || '').trim().slice(0, 120) }
}

function readMotion() {
  const isVisible = (el) => {
    const rect = el.getBoundingClientRect()
    const style = getComputedStyle(el)
    return rect.width > 0 && rect.height > 0 && style.display !== 'none' && style.visibility !== 'hidden'
  }
  const describe = (el) => {
    const cls = typeof el.className === 'string' ? el.className.trim().split(/\s+/).slice(0, 2).join('.') : ''
    return el.tagName.toLowerCase() + (el.id ? `#${el.id}` : '') + (cls ? `.${cls}` : '')
  }
  const blurred = []
  for (const el of document.querySelectorAll('body *')) {
    const filter = getComputedStyle(el).backdropFilter
    if (filter && filter !== 'none' && isVisible(el)) blurred.push(describe(el))
  }
  const animations = document.getAnimations()
    .filter((anim) => typeof CSSAnimation !== 'undefined' && anim instanceof CSSAnimation && anim.playState === 'running')
    .map((anim) => anim.animationName)
  return {
    blurred: blurred.slice(0, 10),
    blurredCount: blurred.length,
    animations: animations.slice(0, 10),
    animationCount: animations.length,
  }
}

function readBackgrounds() {
  const toRgba = (css) => {
    const canvas = document.createElement('canvas')
    canvas.width = 1
    canvas.height = 1
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    ctx.clearRect(0, 0, 1, 1)
    ctx.fillStyle = css
    ctx.fillRect(0, 0, 1, 1)
    const d = ctx.getImageData(0, 0, 1, 1).data
    return [d[0], d[1], d[2], d[3]]
  }
  const linear = (channel) => {
    const s = channel / 255
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4)
  }
  const describe = (el) => {
    const cls = typeof el.className === 'string' ? el.className.trim().split(/\s+/).slice(0, 2).join('.') : ''
    return el.tagName.toLowerCase() + (el.id ? `#${el.id}` : '') + (cls ? `.${cls}` : '')
  }
  // Nearest ancestor (or self) with an opaque background; returns its WCAG relative luminance.
  const effective = (start) => {
    let el = start
    while (el) {
      const css = getComputedStyle(el).backgroundColor
      const [r, g, b, a] = toRgba(css)
      if (a >= 250) {
        return {
          css,
          from: describe(el),
          luminance: 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b),
        }
      }
      el = el.parentElement
    }
    return { css: 'transparent', from: 'none', luminance: 0 }
  }
  const stage = document.querySelector('.pro-monitor-stage')
  return {
    stageMounted: Boolean(stage),
    stage: stage ? effective(stage) : null,
    app: effective(document.body),
  }
}

function clickTab(id) {
  const el = document.getElementById(`studio-tab-${id}`)
  if (!el) return false
  el.click()
  return true
}

function readTab(id) {
  const el = document.getElementById(`studio-tab-${id}`)
  return {
    found: Boolean(el),
    selected: el ? el.getAttribute('aria-selected') === 'true' : false,
    panel: Boolean(document.getElementById(`studio-panel-${id}`)),
  }
}

function isTabSelected(id) {
  const el = document.getElementById(`studio-tab-${id}`)
  return Boolean(el && el.getAttribute('aria-selected') === 'true')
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

function seedPreferencesScript(mode) {
  const prefs = {
    theme: mode.theme,
    fontScale: 1,
    density: 'comfortable',
    liteMode: mode.lite,
    animation: 'system',
  }
  return `(function(){try{localStorage.setItem(${JSON.stringify(PREFERENCES_KEY)},${JSON.stringify(JSON.stringify(prefs))});}catch(e){}})();`
}

async function runCombo(driver, viewport, mode, url, outDir) {
  const screenshot = `${viewport.label}-${mode.id}.png`
  const result = {
    viewport: viewport.label,
    mode: mode.id,
    screenshot,
    passed: false,
    checks: [],
    tabs: [],
    pageErrors: [],
    consoleErrors: [],
  }
  const check = (id, pass, detail) => {
    result.checks.push({ id, pass: Boolean(pass), detail: String(detail) })
  }

  let page = null
  try {
    page = await driver.newPage(viewport)
    await page.addInitScript(seedPreferencesScript(mode))
    await page.goto(url)
    const ready = await waitUntil(page, inPage(pageReady), READY_TIMEOUT_MS)
    check('app-ready', ready, ready ? 'role=tablist rendered' : `role=tablist not rendered within ${READY_TIMEOUT_MS} ms`)

    if (ready) {
      await page.evaluate(inPage(applyModeAttributes, { lite: mode.lite, gpuSaver: mode.gpuSaver }))
      await sleep(SETTLE_MS)

      const modeState = await page.evaluate(inPage(readModeState))
      const modeOk = modeState.theme === mode.theme &&
        (!mode.lite || modeState.lite === 'on') &&
        (!mode.gpuSaver || modeState.gpuSaver === 'active')
      check('mode-applied', modeOk, JSON.stringify(modeState))

      const overflow = await page.evaluate(inPage(readOverflow))
      check('no-horizontal-overflow', overflow.scrollWidth <= overflow.innerWidth + 1,
        `scrollWidth=${overflow.scrollWidth} innerWidth=${overflow.innerWidth}`)

      const h1 = await page.evaluate(inPage(readH1))
      check('h1-present-visible', h1.present && h1.visible,
        h1.present ? `visible=${h1.visible} count=${h1.count} text="${h1.text}"` : 'no <h1> element in the document')

      if (mode.lite || mode.gpuSaver) {
        const motion = await page.evaluate(inPage(readMotion))
        check('no-backdrop-blur-on-visible', motion.blurredCount === 0,
          motion.blurredCount === 0 ? 'none' : `${motion.blurredCount} visible: ${motion.blurred.join(', ')}`)
        check('no-css-animations-running', motion.animationCount === 0,
          motion.animationCount === 0 ? 'none' : `${motion.animationCount} running: ${motion.animations.join(', ')}`)
      }

      if (mode.id === 'paper') {
        const bg = await page.evaluate(inPage(readBackgrounds))
        if (bg.stageMounted) {
          check('paper-monitor-matte-dark', bg.stage.luminance < 0.15,
            `luminance=${bg.stage.luminance.toFixed(3)} from=${bg.stage.from} css=${bg.stage.css}`)
        } else {
          check('paper-monitor-matte-dark', true, 'monitor not mounted on this view (skipped)')
        }
        check('paper-app-background-light', bg.app.luminance > 0.75,
          `luminance=${bg.app.luminance.toFixed(3)} from=${bg.app.from} css=${bg.app.css}`)
      }

      await page.screenshot(path.join(outDir, screenshot))

      let allTabsOk = true
      const tabDetails = []
      for (const id of TAB_IDS) {
        const clicked = await page.evaluate(inPage(clickTab, id))
        const selected = clicked && await waitUntil(page, inPage(isTabSelected, id), TAB_TIMEOUT_MS)
        const state = await page.evaluate(inPage(readTab, id))
        const ok = clicked && selected && state.panel
        allTabsOk = allTabsOk && ok
        result.tabs.push({ id, clicked, selected: state.selected, panel: state.panel, ok })
        tabDetails.push(`${id}:${ok ? 'ok' : 'FAIL'}`)
      }
      check('tab-switching', allTabsOk, tabDetails.join(' '))

      await page.evaluate(inPage(clickTab, 'overview'))
      await sleep(SETTLE_MS)
      const overflowAfter = await page.evaluate(inPage(readOverflow))
      check('no-horizontal-overflow-after-tabs', overflowAfter.scrollWidth <= overflowAfter.innerWidth + 1,
        `scrollWidth=${overflowAfter.scrollWidth} innerWidth=${overflowAfter.innerWidth}`)
    }
  } catch (err) {
    check('combo-execution', false, err instanceof Error ? err.message : String(err))
  } finally {
    if (page) {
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
    schemaVersion: 1,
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
      modes: MODES.map((mode) => mode.id),
      tabs: TAB_IDS,
    },
    outDir,
    passed: false,
    summary: { combos: 0, combosPassed: 0, checks: 0, checksFailed: 0 },
    results: [],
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
      for (const mode of MODES) {
        const result = await runCombo(driver, viewport, mode, report.target.url, outDir)
        report.results.push(result)
        const failed = result.checks.filter((entry) => !entry.pass).map((entry) => entry.id)
        console.log(`${result.passed ? 'PASS' : 'FAIL'} ${viewport.label} ${mode.id}${failed.length ? ` -> ${failed.join(', ')}` : ''}`)
      }
    }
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
    const checks = report.results.flatMap((entry) => entry.checks)
    report.summary = {
      combos: report.results.length,
      combosPassed: report.results.filter((entry) => entry.passed).length,
      checks: checks.length,
      checksFailed: checks.filter((entry) => !entry.pass).length,
    }
    report.passed = report.fatal === null &&
      report.results.length === VIEWPORTS.length * MODES.length &&
      report.summary.checksFailed === 0
    report.finishedAt = new Date().toISOString()
    report.durationMs = Date.now() - startedAt.getTime()
    writeReportAtomic(reportPath, report)
    console.log(`Report: ${reportPath}`)
  }

  console.log(`Result: ${report.passed ? 'PASSED' : 'FAILED'} (${report.summary.combosPassed}/${report.summary.combos} combos, ${report.summary.checksFailed}/${report.summary.checks} checks failed)`)
  return report.passed ? 0 : 1
}

main()
  .then((code) => process.exit(code))
  .catch((err) => {
    console.error(err instanceof Error ? err.stack : String(err))
    process.exit(1)
  })
