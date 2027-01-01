import { queueActions, useQueueStore } from '../stores/queueStore.ts'
import { useTelemetryStore } from '../stores/telemetryStore.ts'
import type { GpuAccelerationRung } from '../lib/telemetry_types.ts'
import { Section, Toggle } from './controls.tsx'
import { SPECIALIST_CARDS, type InstallState, type SpecialistCard, type SpecialistSlot } from './deckModel.tsx'

export const RUNG_LABELS: Record<GpuAccelerationRung, string> = {
  RUNG_1_TENSORRT_RTX: 'TensorRT-RTX',
  RUNG_2_TORCH_COMPILE_OR_ORT_CUDA: 'CUDA compiled',
  RUNG_3_PYTORCH_CUDA_FP16: 'CUDA FP16',
  RUNG_4_DIAGNOSTIC_CPU: 'Diagnostic CPU',
}

const INSTALL_LABELS: Record<InstallState, string> = {
  ready: 'Ready',
  installed: 'Installed, not ready',
  missing: 'Not installed',
  unknown: 'Status unknown',
}

const SLOT_TITLES: Record<SpecialistSlot, string> = {
  restoration: 'Restoration model',
  blur: 'Deblur specialist',
  upscale: 'Upscaler',
}

function select(card: SpecialistCard, selected: boolean): void {
  if (card.slot === 'restoration') queueActions.updateRestoration({ model_id: card.id })
  else if (card.slot === 'upscale') queueActions.updateUpscale({ model_id: card.id, family: 'fast' })
  // Clicking the active deblur card again hands the choice back to automatic routing.
  else queueActions.updateRestoration({ blur_backend: selected ? 'auto' : card.id as 'restormer_defocus' | 'restormer_motion' })
}

export function ModelCards({ slot, statuses, licenseOk, onOpenModelHub }: {
  slot: SpecialistSlot
  statuses: Record<string, InstallState>
  licenseOk: boolean
  onOpenModelHub?: () => void
}) {
  const selectedId = useQueueStore((s) => (
    slot === 'restoration' ? s.restoration.model_id
      : slot === 'upscale' ? s.upscale.model_id
        : s.restoration.blur_backend ?? 'auto'
  ))
  const rung = useTelemetryStore((s) => s.activeRung)
  const restoreGeneral = useQueueStore((s) => s.restoration.restore_general_enabled ?? true)

  return (
    <Section id={`models-${slot}`} title={SLOT_TITLES[slot]}>
      {slot === 'restoration' && (
        <Toggle
          label="Restore censored regions (turn off for face-only restoration)"
          checked={restoreGeneral}
          onChange={(restore_general_enabled) => queueActions.updateRestoration({ restore_general_enabled })}
        />
      )}
      <div className="op-model-cards">
        {SPECIALIST_CARDS.filter((card) => card.slot === slot).map((card) => {
          const selected = card.id === selectedId
          const status = statuses[card.hubId] ?? 'unknown'
          const blocked = card.licensed === true && !licenseOk
          return (
            <article key={card.id} className="op-model-card" data-model={card.id} data-selected={selected}>
              <button type="button" className="op-model-select" aria-pressed={selected} onClick={() => select(card, selected)}>
                <strong>{card.label}</strong>
                <small>{card.detail}</small>
              </button>
              <div className="op-model-meta">
                <span className="op-badge" data-rung={rung ?? 'unknown'}>{rung ? RUNG_LABELS[rung] : 'GPU rung pending'}</span>
                <span className="op-badge" data-status={status}>{INSTALL_LABELS[status]}</span>
                {card.licensed && (
                  <span className="op-badge" data-license={licenseOk ? 'accepted' : 'declined'}>
                    {licenseOk ? 'License accepted' : 'License declined'}
                  </span>
                )}
                {onOpenModelHub && (blocked || status === 'missing' || status === 'installed') && (
                  <button type="button" className="op-link-button" onClick={onOpenModelHub}>Open Model Hub</button>
                )}
              </div>
            </article>
          )
        })}
      </div>
    </Section>
  )
}
