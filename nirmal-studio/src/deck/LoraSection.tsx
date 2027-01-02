import { useEffect, useState } from 'react'
import type { CoreConnection } from '../lib/coreClient.ts'
import {
  fetchLoraModules,
  validateLocalInputPath,
  verifyVideoAdapterManifest,
  type LoraModulesStatus,
} from '../lib/loraClient.ts'
import { pickUpscaleFiles, pickUpscaleFolder } from '../lib/upscalePicker.ts'
import { queueActions, useQueueStore } from '../stores/queueStore.ts'
import { pickerFailureMessage } from './deckModel.tsx'
import { Note, Section, SliderField, Toggle } from './controls.tsx'

const errorText = (error: unknown): string => (error instanceof Error ? error.message : 'LoRA request failed.')

export function LoraSection({ connection }: { connection: CoreConnection }) {
  const modules = useQueueStore((s) => s.loraModules)
  const [status, setStatus] = useState<LoraModulesStatus | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const [manifestPath, setManifestPath] = useState('')
  const [allowedRoot, setAllowedRoot] = useState('')
  const [busy, setBusy] = useState(false)
  const enabled = modules.filter((module) => module.enabled).length

  useEffect(() => {
    if (!connection.connected) return undefined
    const controller = new AbortController()
    fetchLoraModules(connection, { signal: controller.signal })
      .then((result) => setStatus(result))
      .catch((error) => { if (!controller.signal.aborted) setMessage(errorText(error)) })
    return () => controller.abort()
    // Keyed on the session, not the object: parents may rebuild `connection` every render.
  }, [connection.connected, connection.port, connection.sessionToken])

  const browseInto = async (pick: typeof pickUpscaleFiles, title: string, set: (path: string) => void) => {
    const result = await pick(title)
    if (result.status === 'selected' && result.paths[0]) set(result.paths[0])
    else if (result.status !== 'cancelled') setMessage(pickerFailureMessage(result))
  }

  const addWeights = (path: string) => {
    try {
      const safe = validateLocalInputPath(path, 'Adapter weights')
      if (!/\.safetensors$/i.test(safe)) throw new Error('Adapter weights must be a .safetensors file.')
      queueActions.addLoraModule({ path: safe, strength: 1, enabled: true })
      setMessage(null)
    } catch (error) {
      setMessage(errorText(error))
    }
  }

  const verifyManifest = async () => {
    setBusy(true)
    setMessage(null)
    try {
      const { descriptor } = await verifyVideoAdapterManifest(connection, { manifestPath, allowedRoot })
      // The local LTX worker loads one adapter. A manifest that enables several is rejected whole, not half-applied.
      const enabledAdapters = descriptor.adapters.filter((adapter) => adapter.enabled).length
      if (enabledAdapters > 1) {
        setMessage(`This manifest enables ${enabledAdapters} adapters, but the local worker loads one. Enable a single adapter and verify again.`)
        return
      }
      for (const adapter of descriptor.adapters) {
        queueActions.addLoraModule({
          module_id: adapter.adapterId,
          path: adapter.path,
          strength: adapter.weight,
          enabled: adapter.enabled,
        })
      }
      setMessage(`Verified ${descriptor.adapters.length} adapter(s).`)
    } catch (error) {
      setMessage(errorText(error))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Section id="lora" title="LoRA Modules" summary={`${enabled} enabled`} defaultOpen={modules.length > 0}>
      {status && (
        <Note>
          nemo_lora QLoRA tooling: {status.nemoFrameworkQlora.reason}
          Adapter inference uses the local LTX worker, one adapter at strength 1.00.
        </Note>
      )}
      {modules.length === 0 && <Note>No adapters added.</Note>}
      <ul className="op-lora-list">
        {modules.map((module) => (
          <li key={module.path} className="op-lora-item" data-enabled={module.enabled}>
            <Toggle
              label={module.module_id ?? module.path.split(/[\\/]/).pop() ?? module.path}
              checked={module.enabled}
              onChange={(checked) => queueActions.updateLoraModule(module.path, { enabled: checked })}
            />
            <SliderField
              label="Strength"
              min={0}
              max={2}
              step={0.05}
              value={module.strength}
              onChange={(strength) => queueActions.updateLoraModule(module.path, { strength })}
            />
            <button type="button" className="op-link-button" onClick={() => queueActions.removeLoraModule(module.path)}>
              Remove
            </button>
          </li>
        ))}
      </ul>
      <button
        type="button"
        className="op-button"
        onClick={() => void browseInto(pickUpscaleFiles, 'Choose adapter weights (.safetensors)', addWeights)}
      >
        Add weight file
      </button>
      <label className="op-field">
        <span>Adapter manifest</span>
        <input type="text" value={manifestPath} onChange={(event) => setManifestPath(event.currentTarget.value)} />
      </label>
      <label className="op-field">
        <span>Allowed root folder</span>
        <input type="text" value={allowedRoot} onChange={(event) => setAllowedRoot(event.currentTarget.value)} />
      </label>
      <div className="op-row">
        <button type="button" className="op-button" onClick={() => void browseInto(pickUpscaleFiles, 'Choose adapter manifest', setManifestPath)}>
          Browse manifest
        </button>
        <button type="button" className="op-button" onClick={() => void browseInto(pickUpscaleFolder, 'Choose allowed root', setAllowedRoot)}>
          Browse root
        </button>
        <button type="button" className="op-button" disabled={busy || !connection.connected} onClick={() => void verifyManifest()}>
          {busy ? 'Verifying…' : 'Verify & add'}
        </button>
      </div>
      {message && <Note tone="warning">{message}</Note>}
    </Section>
  )
}
