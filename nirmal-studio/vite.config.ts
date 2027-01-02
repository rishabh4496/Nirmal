// This studio tsconfig loads no Node type definitions, so the built-ins used by this dev-only plugin are
// imported untyped here and their results are narrowed explicitly below.
// @ts-ignore -- resolved by Node when the Vite config loads.
import { existsSync, readFileSync } from 'node:fs'
// @ts-ignore -- resolved by Node when the Vite config loads.
import { fileURLToPath } from 'node:url'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

/** Dev-only handshake route the browser preview polls to find a locally running nirmal-core. */
export const DEV_CORE_ROUTE = '/__nirmal_dev_core'
export const DEV_CORE_DEFAULT_FILE: string = fileURLToPath(new URL('../.nirmal-dev-core.json', import.meta.url))

interface DevRequest { url?: string; method?: string }
interface DevResponse {
  statusCode: number
  setHeader(name: string, value: string): void
  end(body?: string): void
}

/** Environment override for the handshake file; read defensively because the config also loads in non-Node hosts. */
function devCoreFileOverride(): string | undefined {
  const env = (globalThis as unknown as { process?: { env?: Record<string, string | undefined> } }).process?.env
  return env?.NIRMAL_DEV_CORE_FILE || undefined
}

export type DevCoreHandshake =
  | { connected: false }
  | { connected: true; port: number; sessionToken: string; statusMessage: string }

/**
 * Reads `{ connected, port, sessionToken, statusMessage }` from the file nirmal-core writes while it runs.
 * Anything missing or malformed is reported as disconnected rather than thrown, so the preview stays usable.
 */
export function readDevCoreHandshake(file: string = devCoreFileOverride() ?? DEV_CORE_DEFAULT_FILE): DevCoreHandshake {
  if (!existsSync(file)) return { connected: false }
  try {
    const parsed: unknown = JSON.parse(String(readFileSync(file, 'utf8')))
    if (typeof parsed !== 'object' || parsed === null) return { connected: false }
    const record = parsed as Record<string, unknown>
    const validPort = typeof record.port === 'number' && Number.isInteger(record.port) && record.port > 0 && record.port <= 65535
    const validToken = typeof record.sessionToken === 'string' && record.sessionToken.length > 0
    if (record.connected !== true || !validPort || !validToken) return { connected: false }
    return {
      connected: true,
      port: record.port as number,
      sessionToken: record.sessionToken as string,
      statusMessage: typeof record.statusMessage === 'string' ? record.statusMessage : 'Connected to nirmal-core.',
    }
  } catch {
    return { connected: false }
  }
}

/** Serves `GET /__nirmal_dev_core` from the dev server only; production builds never contain it. */
export function nirmalDevCorePlugin(): Plugin {
  return {
    name: 'nirmal-dev-core-bridge',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use((rawReq, rawRes, next) => {
        const req = rawReq as unknown as DevRequest
        const res = rawRes as unknown as DevResponse
        if (req.url?.split('?')[0] !== DEV_CORE_ROUTE) {
          next()
          return
        }
        if (req.method !== 'GET') {
          res.statusCode = 405
          res.setHeader('Allow', 'GET')
          res.end()
          return
        }
        res.statusCode = 200
        res.setHeader('Content-Type', 'application/json; charset=utf-8')
        res.setHeader('Cache-Control', 'no-store')
        res.end(JSON.stringify(readDevCoreHandshake()))
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), tailwindcss(), nirmalDevCorePlugin()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    watch: {
      ignored: ['**/src-tauri/**'],
    },
  },
  build: {
    // The pinned, lazily loaded Three.js renderer is about 537 kB minified.
    chunkSizeWarningLimit: 550,
    rollupOptions: {
      input: {
        main: 'index.html',
        splash: 'splash/index.html',
      },
    },
  },
  envPrefix: ['VITE_', 'TAURI_ENV_'],
})
