import type { PointerEvent } from 'react'
import { queueActions, useQueueStore } from '../stores/queueStore.ts'
import { useTelemetryStore } from '../stores/telemetryStore.ts'
import type { GpuAccelerationRung } from '../lib/telemetry_types.ts'
import { InfoTip, Section, Toggle } from './controls.tsx'
import { modelGuideKey, type StudioGuideKey } from '../lib/studioGuidance.ts'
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
  unknown: 'Standby',
}

const SLOT_TITLES: Record<SpecialistSlot, string> = {
  restoration: 'Restoration model',
  blur: 'Deblur specialist',
  upscale: 'Upscaler',
}

/** The guidance entry for each slot's section, so the slot's role is explained where it is chosen. */
const SLOT_GUIDE: Record<SpecialistSlot, StudioGuideKey> = {
  restoration: 'models.restoration',
  blur: 'models.blur',
  upscale: 'models.upscale',
}

function select(card: SpecialistCard, selected: boolean): void {
  if (card.slot === 'restoration') queueActions.updateRestoration({ model_id: card.id })
  else if (card.slot === 'upscale') queueActions.updateUpscale({ model_id: card.id, family: 'fast' })
  else queueActions.updateRestoration({ blur_backend: selected ? 'auto' : card.id as 'restormer_defocus' | 'restormer_motion' })
}

function tiltCard(event: PointerEvent<HTMLElement>): void {
  if (typeof document !== 'undefined' && document.documentElement.hasAttribute('data-calm')) return
  const box = event.currentTarget.getBoundingClientRect()
  if (box.width <= 0 || box.height <= 0) return
  const x = (event.clientX - box.left) / box.width
  const y = (event.clientY - box.top) / box.height
  event.currentTarget.style.setProperty('--rx', `${((0.5 - y) * 10).toFixed(2)}deg`)
  event.currentTarget.style.setProperty('--ry', `${((x - 0.5) * 12).toFixed(2)}deg`)
  event.currentTarget.style.setProperty('--gx', `${(x * 100).toFixed(1)}%`)
  event.currentTarget.style.setProperty('--gy', `${(y * 100).toFixed(1)}%`)
}

function resetTilt(event: PointerEvent<HTMLElement>): void {
  event.currentTarget.style.setProperty('--rx', '0deg')
  event.currentTarget.style.setProperty('--ry', '0deg')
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
    <Section id={`models-${slot}`} title={SLOT_TITLES[slot]} info={SLOT_GUIDE[slot]}>
      {slot === 'restoration' && (
        <Toggle
          label="Restore censored regions (turn off for face-only restoration)"
          info="restore.general"
          checked={restoreGeneral}
          onChange={(restore_general_enabled) => queueActions.updateRestoration({ restore_general_enabled })}
        />
      )}
      <div className="op-model-cards">
        {SPECIALIST_CARDS.filter((card) => card.slot === slot).map((card) => {
          const selected = card.id === selectedId
          const status = statuses[card.hubId] ?? 'unknown'
          const blocked = card.licensed === true && !licenseOk
          const guideKey = modelGuideKey(card.hubId)
          return (
            <article
              key={card.id}
              className="op-model-card"
              data-model={card.id}
              data-selected={selected}
              onPointerMove={tiltCard}
              onPointerLeave={resetTilt}
            >
              <button type="button" className="op-model-select" aria-pressed={selected} onClick={() => select(card, selected)}>
                <span className="op-model-head">
                  <strong>{card.label}</strong>
                  {selected && <span className="op-model-active-dot" aria-hidden="true" />}
                </span>
                <small>{card.detail}</small>
              </button>
              <div className="op-model-meta">
                {guideKey ? <InfoTip info={guideKey} /> : null}
                <span className="op-badge op-badge-rung" data-rung={rung ?? 'unknown'}>
                  {rung ? RUNG_LABELS[rung] : 'CUDA Rung Auto'}
                </span>
                <span className="op-badge" data-status={status}>{INSTALL_LABELS[status]}</span>
                {card.licensed && (
                  <span className="op-badge" data-license={licenseOk ? 'accepted' : 'declined'}>
                    {licenseOk ? 'License accepted' : 'License required'}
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
