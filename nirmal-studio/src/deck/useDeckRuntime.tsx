import { useEffect, useState } from 'react'
import type { CapabilitiesProbe } from '../components/upscale/subtitleWorkflow.ts'
import type { CoreConnection } from '../lib/coreClient.ts'
import { createUpscaleApiV2Client } from '../lib/upscaleApiV2.ts'
import { telemetryActions, telemetryStore } from '../stores/telemetryStore.ts'
import { parseHubStatuses, type InstallState } from './deckModel.tsx'
import { coreBaseUrl } from './deckSubmit.tsx'

/** Loads host capabilities (including GPU preflight) and Model Hub install state per connection. */
export function useDeckRuntime(connection: CoreConnection) {
  const [capabilities, setCapabilities] = useState<CapabilitiesProbe>({ state: 'pending' })
  const [statuses, setStatuses] = useState<Record<string, InstallState>>({})

  const baseUrl = coreBaseUrl(connection)
  const token = connection.sessionToken
  const { statusMessage } = connection

  useEffect(() => {
    setStatuses({})
    if (!baseUrl || !token) {
      setCapabilities({ state: 'failed', message: statusMessage })
      return undefined
    }
    let live = true
    const controller = new AbortController()
    setCapabilities({ state: 'pending' })
    void createUpscaleApiV2Client({ baseUrl, token }).capabilities().then((result) => {
      if (!live) return
      if (!result.ok) {
        setCapabilities({ state: 'failed', message: result.error.message })
        return
      }
      setCapabilities({ state: 'loaded', value: result.data })
      if (result.data.gpu_preflight) {
        const currentPref = telemetryStore.getState().allowDiagnosticCpuFallback
        telemetryActions.setGpuPreflight({
          ...result.data.gpu_preflight,
          diagnostic_cpu_fallback_allowed: currentPref || result.data.gpu_preflight.diagnostic_cpu_fallback_allowed,
        })
      }
    })
    fetch(`${baseUrl}/api/v1/models/hub`, {
      headers: { Accept: 'application/json', Authorization: `Bearer ${token}` },
      signal: controller.signal,
    })
      .then(async (response) => {
        if (live && response.ok) setStatuses(parseHubStatuses(await response.json()))
      })
      // Install state is advisory; cards keep "Status unknown" when the hub cannot be read.
      .catch(() => undefined)
    return () => {
      live = false
      controller.abort()
    }
  }, [baseUrl, token, statusMessage])

  return { capabilities, statuses }
}
