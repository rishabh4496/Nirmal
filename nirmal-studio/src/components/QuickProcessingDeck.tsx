import { useCallback, useMemo, useState } from 'react'
import { FxSurface3D } from './FxSurface3D'
import type { UpscaleMode } from './upscale/types'

export type QuickStageKey = 'demosaic' | 'rescue' | 'upscale' | 'subtitles'

export interface QuickStageSelection {
  demosaic: boolean
  rescue: boolean
  upscale: boolean
  subtitles: boolean
}

export type QuickQualityPresetId = 'fast_3060_safe' | 'balanced_4070_fp8' | 'max_two_stage'

export interface QuickQualityProfile {
  id: QuickQualityPresetId
  label: string
  vramBadge: string
  summary: string
  demosaicModel: string
  rescueModel: string
  upscalerModel: string
  subtitleModel: string
  quantization: string
  teaCache: string
}

export interface QuickProfileModels {
  profileId: QuickQualityPresetId
  restorationModelId: 'kiyo-v4' | 'kiyo-ltx-v1.2'
  restorationLabel: string
  upscalerModelId: 'fast.span' | 'fast.realplksr' | 'fast.realesrgan-x4plus'
  upscalerLabel: string
  rescueModel: string
  subtitleModel: string
  guidedReAnchor: boolean
}

export const QUICK_QUALITY_PROFILES: readonly QuickQualityProfile[] = [
  {
    id: 'fast_3060_safe',
    label: 'Fast 3060 Safe',
    vramBadge: '6 GB Safe · INT8',
    summary: 'kiyo-v4 (BasicVSR++ Fast · ~150 MB VRAM) · fast.span 4x · TeaCache ON · 1080p safe cap.',
    demosaicModel: 'kiyo-v4',
    rescueModel: 'seedvr2-3b (INT8)',
    upscalerModel: 'fast.span',
    subtitleModel: 'faster-whisper-small (CPU/CUDA)',
    quantization: 'INT8 Block-Offload',
    teaCache: 'ON (0.20)',
  },
  {
    id: 'balanced_4070_fp8',
    label: 'Balanced 4070 FP8',
    vramBadge: '12 GB FP8',
    summary: 'kiyo-ltx-v1.2 (LTX-2.5 22B) · fast.realplksr 4x · Guided Re-Anchor · TeaCache ON.',
    demosaicModel: 'kiyo-ltx-v1.2',
    rescueModel: 'kiyo-ltx-v1.2 (Re-Anchor)',
    upscalerModel: 'fast.realplksr',
    subtitleModel: 'faster-whisper-small (CUDA)',
    quantization: 'FP8 Ada',
    teaCache: 'ON (0.15)',
  },
  {
    id: 'max_two_stage',
    label: 'Max 2-Stage',
    vramBadge: '12 GB Archival',
    summary: 'kiyo-ltx-v1.2 + Guided Re-Anchor · fast.realesrgan-x4plus 4x · 3 auto-retries.',
    demosaicModel: 'kiyo-ltx-v1.2',
    rescueModel: 'LTX-2.5 → SeedVR2-3B',
    upscalerModel: 'fast.realesrgan-x4plus',
    subtitleModel: 'faster-whisper-small (Beam 5)',
    quantization: 'FP8 / FP16 Polish',
    teaCache: 'Balanced (0.10)',
  },
]

export const QUICK_STAGE_CHIPS: ReadonlyArray<{
  key: QuickStageKey
  label: string
  subtitle: string
}> = [
  { key: 'demosaic', label: 'De-Mosaic / LTX', subtitle: 'Block-mosaic restoration' },
  { key: 'rescue', label: 'Prior-Demosaic Rescue', subtitle: 'Re-anchor blurry edits' },
  { key: 'upscale', label: '4× AI Upscale', subtitle: 'Super-resolution pass' },
  { key: 'subtitles', label: 'Auto English Subtitles', subtitle: 'Whisper MIT + translate' },
]

export interface ResolvedQuickWorkflow {
  mode: UpscaleMode | null
  modeLabel: string
  restoreActive: boolean
  activeStageCount: number
  selectedModels: Array<{ stage: string; model: string }>
}

export function resolveWorkflowModeFromStages(
  stages: QuickStageSelection,
): UpscaleMode | null {
  const restore = stages.demosaic || stages.rescue
  const upscale = stages.upscale
  const sub = stages.subtitles

  if (restore && upscale && sub) return 'restore_then_upscale_and_subtitle'
  if (restore && upscale) return 'restore_then_upscale'
  if (restore && sub) return 'restore_only_and_subtitle'
  if (upscale && sub) return 'upscale_only_and_subtitle'
  if (restore) return 'restore_only'
  if (upscale) return 'upscale_only'
  if (sub) return 'subtitle_only'
  return null
}

export function resolveQuickQualitySummary(
  qualityId: QuickQualityPresetId,
): QuickQualityProfile {
  return (
    QUICK_QUALITY_PROFILES.find((p) => p.id === qualityId) ??
    QUICK_QUALITY_PROFILES[1]!
  )
}

export function resolveQuickProfileModels(
  profileId: QuickQualityPresetId,
): QuickProfileModels {
  const profile = resolveQuickQualitySummary(profileId)
  if (profile.id === 'fast_3060_safe') {
    return {
      profileId: 'fast_3060_safe',
      restorationModelId: 'kiyo-v4',
      restorationLabel: 'kiyo-v4 (BasicVSR++ Fast · ~150 MB VRAM)',
      upscalerModelId: 'fast.span',
      upscalerLabel: 'fast.span 4x',
      rescueModel: profile.rescueModel,
      subtitleModel: profile.subtitleModel,
      guidedReAnchor: false,
    }
  }
  if (profile.id === 'max_two_stage') {
    return {
      profileId: 'max_two_stage',
      restorationModelId: 'kiyo-ltx-v1.2',
      restorationLabel: 'kiyo-ltx-v1.2 + Guided Re-Anchor',
      upscalerModelId: 'fast.realesrgan-x4plus',
      upscalerLabel: 'fast.realesrgan-x4plus 4x',
      rescueModel: profile.rescueModel,
      subtitleModel: profile.subtitleModel,
      guidedReAnchor: true,
    }
  }
  return {
    profileId: 'balanced_4070_fp8',
    restorationModelId: 'kiyo-ltx-v1.2',
    restorationLabel: 'kiyo-ltx-v1.2 (LTX-2.5 22B)',
    upscalerModelId: 'fast.realplksr',
    upscalerLabel: 'fast.realplksr 4x',
    rescueModel: profile.rescueModel,
    subtitleModel: profile.subtitleModel,
    guidedReAnchor: true,
  }
}

export function resolveQuickWorkflow(
  stages: QuickStageSelection,
  qualityId: QuickQualityPresetId,
): ResolvedQuickWorkflow {
  const mode = resolveWorkflowModeFromStages(stages)
  const profile = resolveQuickQualitySummary(qualityId)
  const profileModels = resolveQuickProfileModels(qualityId)
  const selectedModels: Array<{ stage: string; model: string }> = []

  if (stages.demosaic) {
    selectedModels.push({ stage: 'De-Mosaic', model: profileModels.restorationLabel })
  }
  if (stages.rescue) {
    selectedModels.push({ stage: 'Rescue', model: profile.rescueModel })
  }
  if (stages.upscale) {
    selectedModels.push({ stage: 'Upscale', model: profileModels.upscalerLabel })
  }
  if (stages.subtitles) {
    selectedModels.push({ stage: 'Subtitles', model: profile.subtitleModel })
  }

  const labelMap: Record<UpscaleMode, string> = {
    restore_only: stages.rescue && !stages.demosaic ? 'Prior-Demosaic Rescue Only' : 'Restore Only',
    upscale_only: 'Upscale Only',
    restore_then_upscale: 'Restore → Upscale',
    subtitle_only: 'Subtitles Only',
    restore_only_and_subtitle: 'Restore + English Subtitles',
    upscale_only_and_subtitle: 'Upscale + English Subtitles',
    restore_then_upscale_and_subtitle: 'Restore → Upscale + English Subtitles',
  }

  return {
    mode,
    modeLabel: mode ? labelMap[mode] : 'No stage selected',
    restoreActive: stages.demosaic || stages.rescue,
    activeStageCount: selectedModels.length,
    selectedModels,
  }
}

const M3_QUICK_DECK_CSS = `
.m3-deck-scope {
  --m3-surface-container: rgba(18, 27, 46, 0.88);
  --m3-surface-container-high: rgba(26, 38, 64, 0.92);
  --m3-on-surface: #eef4ff;
  --m3-on-surface-variant: #a8b8d4;
  --m3-outline: rgba(148, 185, 255, 0.22);
  --m3-outline-strong: rgba(56, 217, 255, 0.56);
  --m3-primary: #38d9ff;
  --m3-on-primary: #04212b;
  --m3-primary-container: rgba(34, 211, 238, 0.18);
  --m3-on-primary-container: #b7f5ff;
  --m3-secondary-container: rgba(139, 92, 246, 0.2);
  --m3-on-secondary-container: #e4dcff;
  --m3-tertiary-container: rgba(16, 185, 129, 0.18);
  --m3-on-tertiary-container: #a7f3d0;
  --m3-warning-container: rgba(245, 158, 11, 0.18);
  --m3-on-warning-container: #fde68a;
  color: var(--m3-on-surface);
}

html[data-nirmal-theme="paper"] .m3-deck-scope {
  --m3-surface-container: #ffffff;
  --m3-surface-container-high: #edf2f8;
  --m3-on-surface: #0f172a;
  --m3-on-surface-variant: #3b4b63;
  --m3-outline: rgba(15, 23, 42, 0.15);
  --m3-outline-strong: rgba(8, 127, 155, 0.52);
  --m3-primary: #087f9b;
  --m3-on-primary: #ffffff;
  --m3-primary-container: #d8f3fa;
  --m3-on-primary-container: #064152;
  --m3-secondary-container: #ece6ff;
  --m3-on-secondary-container: #2e1576;
  --m3-tertiary-container: #d7f6ea;
  --m3-on-tertiary-container: #064e3b;
  --m3-warning-container: #fef3c7;
  --m3-on-warning-container: #78350f;
}

.m3-deck-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 14px;
}

.m3-deck-eyebrow {
  margin: 0 0 4px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--m3-primary);
}

.m3-deck-head h3 {
  margin: 0;
  font-size: 1.15rem;
  font-weight: 800;
  color: var(--m3-on-surface);
}

.m3-deck-stage-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}

.m3-stage-chip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 12px 15px;
  border-radius: 20px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container);
  color: var(--m3-on-surface);
  text-align: left;
  cursor: pointer;
  transition: transform 220ms cubic-bezier(0.2, 0.9, 0.25, 1.2), border-color 180ms ease, background 180ms ease;
}

.m3-stage-chip:hover {
  transform: translateY(-2px);
  border-color: var(--m3-outline-strong);
}

.m3-stage-chip-on {
  background: var(--m3-primary-container);
  border-color: var(--m3-primary);
  color: var(--m3-on-primary-container);
}

.m3-stage-chip-copy {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.m3-stage-chip-copy strong {
  font-size: 0.88rem;
}

.m3-stage-chip-copy small {
  font-size: 0.73rem;
  color: var(--m3-on-surface-variant);
}

.m3-stage-chip-on .m3-stage-chip-copy small {
  color: inherit;
  opacity: 0.86;
}

.m3-stage-indicator {
  display: inline-grid;
  place-items: center;
  width: 24px;
  height: 24px;
  flex: 0 0 24px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 800;
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface-variant);
}

.m3-stage-chip-on .m3-stage-indicator {
  background: var(--m3-primary);
  border-color: var(--m3-primary);
  color: var(--m3-on-primary);
}

.m3-deck-quality-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 14px;
}

.m3-deck-quality-label {
  font-size: 0.76rem;
  font-weight: 700;
  color: var(--m3-on-surface-variant);
  margin-right: 4px;
}

.m3-quality-chip {
  padding: 7px 14px;
  border-radius: 999px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface);
  font-size: 0.79rem;
  font-weight: 700;
  cursor: pointer;
  transition: transform 200ms cubic-bezier(0.2, 0.9, 0.25, 1.2), background 180ms ease, border-color 180ms ease;
}

.m3-quality-chip-active {
  background: var(--m3-primary);
  border-color: var(--m3-primary);
  color: var(--m3-on-primary);
}

.m3-deck-summary {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 13px 15px;
  border-radius: 18px;
  background: var(--m3-surface-container-high);
  border: 1px solid var(--m3-outline);
}

.m3-deck-model-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 8px;
}

.m3-deck-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  background: var(--m3-secondary-container);
  color: var(--m3-on-secondary-container);
}

.m3-deck-pill-primary {
  background: var(--m3-primary-container);
  color: var(--m3-on-primary-container);
}

.m3-deck-pill-tertiary {
  background: var(--m3-tertiary-container);
  color: var(--m3-on-tertiary-container);
}

.m3-deck-pill-warning {
  background: var(--m3-warning-container);
  color: var(--m3-on-warning-container);
}

.m3-deck-launch {
  padding: 10px 20px;
  border-radius: 999px;
  border: none;
  background: var(--m3-primary);
  color: var(--m3-on-primary);
  font-size: 0.86rem;
  font-weight: 800;
  cursor: pointer;
  transition: transform 220ms cubic-bezier(0.2, 0.9, 0.25, 1.2), opacity 160ms ease;
}

.m3-deck-launch:hover:not(:disabled) {
  transform: translateY(-1px) scale(1.02);
}

.m3-deck-launch:disabled {
  opacity: 0.48;
  cursor: not-allowed;
}

.m3-deck-note {
  margin: 4px 0 0;
  font-size: 0.78rem;
  color: var(--m3-on-surface-variant);
}

@media (prefers-reduced-motion: reduce) {
  .m3-deck-scope * {
    transition: none !important;
  }
}

html[data-nirmal-lite="on"] .m3-deck-scope *,
html[data-nirmal-gpu-saver="active"] .m3-deck-scope * {
  transition: none !important;
  box-shadow: none !important;
}
`

export interface QuickProcessingDeckProps {
  initialStages?: Partial<QuickStageSelection>
  initialQuality?: QuickQualityPresetId
  disabled?: boolean
  onModeChange?: (mode: UpscaleMode | null, stages: QuickStageSelection) => void
  onLaunchWorkflow?: (payload: {
    mode: UpscaleMode
    stages: QuickStageSelection
    quality: QuickQualityPresetId
  }) => void
}

export function QuickProcessingDeck({
  initialStages,
  initialQuality = 'balanced_4070_fp8',
  disabled = false,
  onModeChange,
  onLaunchWorkflow,
}: QuickProcessingDeckProps = {}) {
  const [stages, setStages] = useState<QuickStageSelection>({
    demosaic: initialStages?.demosaic ?? true,
    rescue: initialStages?.rescue ?? false,
    upscale: initialStages?.upscale ?? false,
    subtitles: initialStages?.subtitles ?? true,
  })
  const [quality, setQuality] = useState<QuickQualityPresetId>(initialQuality)
  const [launchNotice, setLaunchNotice] = useState<string | null>(null)

  const qualityProfile = useMemo(() => resolveQuickQualitySummary(quality), [quality])
  const resolved = useMemo(() => resolveQuickWorkflow(stages, quality), [quality, stages])

  const toggleStage = useCallback(
    (key: QuickStageKey) => {
      setStages((prev) => {
        const next = { ...prev, [key]: !prev[key] }
        onModeChange?.(resolveWorkflowModeFromStages(next), next)
        return next
      })
      setLaunchNotice(null)
    },
    [onModeChange],
  )

  const handleLaunch = useCallback(() => {
    if (!resolved.mode) {
      setLaunchNotice('Select at least one processing stage before launching.')
      return
    }
    setLaunchNotice(`Queued ${resolved.mode} with ${qualityProfile.label} profile.`)
    onLaunchWorkflow?.({
      mode: resolved.mode,
      stages,
      quality,
    })
  }, [onLaunchWorkflow, quality, qualityProfile.label, resolved.mode, stages])

  return (
    <div className="m3-deck-scope">
      <style>{M3_QUICK_DECK_CSS}</style>
      <FxSurface3D accent="cyan" intensity="subtle" className="m3-quick-deck-card">
        <div className="m3-deck-head">
          <div>
            <p className="m3-deck-eyebrow">Material 3 Expressive · All-In-One Workbench</p>
            <h3>Quick Processing Deck</h3>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            <span className="m3-deck-pill m3-deck-pill-primary">
              v2 Mode: {resolved.mode ?? 'none'}
            </span>
            <span
              className={`m3-deck-pill ${
                quality === 'fast_3060_safe' ? 'm3-deck-pill-tertiary' : 'm3-deck-pill-warning'
              }`}
            >
              {qualityProfile.vramBadge}
            </span>
          </div>
        </div>

        {/* Toggleable Android-style Stage Chips */}
        <div className="m3-deck-stage-grid" role="group" aria-label="Pipeline stages">
          {QUICK_STAGE_CHIPS.map((chip) => {
            const on = stages[chip.key]
            return (
              <button
                key={chip.key}
                type="button"
                aria-pressed={on}
                className={`m3-stage-chip${on ? ' m3-stage-chip-on' : ''}`}
                onClick={() => toggleStage(chip.key)}
              >
                <span className="m3-stage-chip-copy">
                  <strong>{chip.label}</strong>
                  <small>{chip.subtitle}</small>
                </span>
                <span className="m3-stage-indicator" aria-hidden="true">
                  {on ? '✓' : '+'}
                </span>
              </button>
            )
          })}
        </div>

        {/* Quick Quality Selector */}
        <div className="m3-deck-quality-row" role="radiogroup" aria-label="Quick quality profile">
          <span className="m3-deck-quality-label">Quick Quality:</span>
          {QUICK_QUALITY_PROFILES.map((profile) => {
            const active = quality === profile.id
            return (
              <button
                key={profile.id}
                type="button"
                role="radio"
                aria-checked={active}
                className={`m3-quality-chip${active ? ' m3-quality-chip-active' : ''}`}
                onClick={() => setQuality(profile.id)}
              >
                {profile.label}
              </button>
            )
          })}
        </div>

        {/* Active Summary & Trigger */}
        <div className="m3-deck-summary">
          <div>
            <strong>{resolved.modeLabel}</strong>
            <p className="m3-deck-note">
              {qualityProfile.summary} · Quant: {qualityProfile.quantization} · TeaCache: {qualityProfile.teaCache}
            </p>
            <div className="m3-deck-model-pills">
              {resolved.selectedModels.length > 0 ? (
                resolved.selectedModels.map((entry) => (
                  <span key={entry.stage} className="m3-deck-pill">
                    {entry.stage}: {entry.model}
                  </span>
                ))
              ) : (
                <span className="m3-deck-pill m3-deck-pill-warning">
                  Select at least one stage to configure a workflow
                </span>
              )}
            </div>
          </div>

          <button
            type="button"
            className="m3-deck-launch"
            disabled={disabled || !resolved.mode}
            onClick={handleLaunch}
          >
            Launch Workflow
          </button>
        </div>

        {launchNotice ? (
          <p className="nle-inline-note" role="status">{launchNotice}</p>
        ) : null}
      </FxSurface3D>
    </div>
  )
}
