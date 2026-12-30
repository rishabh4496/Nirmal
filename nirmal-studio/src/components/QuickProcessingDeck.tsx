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
    convert_only: 'Convert & Compress',
    convert_and_subtitle: 'Convert & Compress + English Subtitles',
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
  --deck-bg-app: var(--nrm-bg-app, #171A1D);
  --deck-bg-panel: var(--nrm-bg-panel, #202428);
  --deck-bg-raised: var(--nrm-bg-raised, #292E33);
  --deck-ink: var(--nrm-text-primary, #F2F4F6);
  --deck-muted: var(--nrm-text-muted, #A8B0B8);
  --deck-border: var(--nrm-border, #3B4249);
  --deck-border-strong: var(--nrm-border-strong, #515B64);
  --deck-accent: var(--nrm-accent, #79BFFF);
  --deck-on-accent: var(--nrm-on-accent, #101214);
  --deck-accent-bg: rgba(121, 191, 255, 0.14);
  --deck-success: var(--nrm-success, #56C596);
  --deck-success-bg: rgba(86, 197, 150, 0.14);
  --deck-success-border: rgba(86, 197, 150, 0.45);
  --deck-warning: var(--nrm-warning, #E6B45E);
  --deck-warning-bg: rgba(230, 180, 94, 0.14);
  --deck-warning-border: rgba(230, 180, 94, 0.45);
  --deck-radius-sm: var(--nrm-radius-sm, 4px);
  --deck-radius-md: var(--nrm-radius-md, 6px);
  --deck-radius-lg: var(--nrm-radius-lg, 8px);
  --deck-mono: 'Cascadia Code', 'Cascadia Mono', ui-monospace, Consolas, monospace;
  color: var(--deck-ink);
}

html[data-nirmal-theme="slate"] .m3-deck-scope {
  --deck-bg-app: var(--nrm-bg-app, #141920);
  --deck-bg-panel: var(--nrm-bg-panel, #1C232C);
  --deck-bg-raised: var(--nrm-bg-raised, #252E3A);
  --deck-ink: var(--nrm-text-primary, #EEF2F7);
  --deck-muted: var(--nrm-text-muted, #9CA8B7);
  --deck-border: var(--nrm-border, #364252);
  --deck-border-strong: var(--nrm-border-strong, #4A5A6E);
  --deck-accent: var(--nrm-accent, #82C4FF);
  --deck-on-accent: var(--nrm-on-accent, #0C1015);
  --deck-accent-bg: rgba(130, 196, 255, 0.14);
  --deck-success: var(--nrm-success, #56C596);
  --deck-success-bg: rgba(86, 197, 150, 0.14);
  --deck-success-border: rgba(86, 197, 150, 0.45);
  --deck-warning: var(--nrm-warning, #E6B45E);
  --deck-warning-bg: rgba(230, 180, 94, 0.14);
  --deck-warning-border: rgba(230, 180, 94, 0.45);
}

html[data-nirmal-theme="paper"] .m3-deck-scope {
  --deck-bg-app: var(--nrm-bg-app, #F3F5F6);
  --deck-bg-panel: var(--nrm-bg-panel, #FFFFFF);
  --deck-bg-raised: var(--nrm-bg-raised, #E9ECEF);
  --deck-ink: var(--nrm-text-primary, #1C2329);
  --deck-muted: var(--nrm-text-muted, #56616A);
  --deck-border: var(--nrm-border, #CBD2D8);
  --deck-border-strong: var(--nrm-border-strong, #9AA6B2);
  --deck-accent: var(--nrm-accent, #005FAE);
  --deck-on-accent: var(--nrm-on-accent, #FFFFFF);
  --deck-accent-bg: rgba(0, 95, 174, 0.10);
  --deck-success: var(--nrm-success, #167346);
  --deck-success-bg: rgba(22, 115, 70, 0.10);
  --deck-success-border: rgba(22, 115, 70, 0.35);
  --deck-warning: var(--nrm-warning, #835000);
  --deck-warning-bg: rgba(131, 80, 0, 0.10);
  --deck-warning-border: rgba(131, 80, 0, 0.35);
}

html[data-nirmal-theme="high-contrast"] .m3-deck-scope {
  --deck-bg-app: var(--nrm-bg-app, #000000);
  --deck-bg-panel: var(--nrm-bg-panel, #0B0D10);
  --deck-bg-raised: var(--nrm-bg-raised, #161A20);
  --deck-ink: var(--nrm-text-primary, #FFFFFF);
  --deck-muted: var(--nrm-text-muted, #D8E0E8);
  --deck-border: var(--nrm-border, #8CA0B5);
  --deck-border-strong: var(--nrm-border-strong, #FFFFFF);
  --deck-accent: var(--nrm-accent, #7CC4FF);
  --deck-on-accent: var(--nrm-on-accent, #000000);
  --deck-accent-bg: #161A20;
  --deck-success: var(--nrm-success, #6EE7B7);
  --deck-success-bg: #0B0D10;
  --deck-success-border: #6EE7B7;
  --deck-warning: var(--nrm-warning, #FCD34D);
  --deck-warning-bg: #0B0D10;
  --deck-warning-border: #FCD34D;
}

.m3-quick-deck-card {
  padding: 16px;
  border-radius: var(--deck-radius-lg);
  background: var(--deck-bg-panel);
  border: 1px solid var(--deck-border);
  box-shadow: none;
}

.m3-deck-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}

.m3-deck-eyebrow {
  margin: 0 0 4px;
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--deck-muted);
}

.m3-deck-head h3 {
  margin: 0;
  font-size: 1rem;
  font-weight: 650;
  color: var(--deck-ink);
}

.m3-deck-stage-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}

.m3-stage-chip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border-radius: var(--deck-radius-md);
  border: 1px solid var(--deck-border);
  background: var(--deck-bg-raised);
  color: var(--deck-ink);
  text-align: left;
  cursor: pointer;
  transition: border-color 100ms ease-out, background-color 100ms ease-out;
}

.m3-stage-chip:hover {
  border-color: var(--deck-border-strong);
}

.m3-stage-chip:focus-visible {
  outline: none;
  box-shadow: 0 0 0 2px var(--deck-bg-app), 0 0 0 4px var(--deck-accent);
}

.m3-stage-chip-on {
  background: var(--deck-accent-bg);
  border-color: var(--deck-accent);
  color: var(--deck-ink);
}

.m3-stage-chip-copy {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.m3-stage-chip-copy strong {
  font-size: 0.875rem;
  font-weight: 600;
}

.m3-stage-chip-copy small {
  font-size: 0.75rem;
  color: var(--deck-muted);
}

.m3-stage-indicator {
  display: inline-grid;
  place-items: center;
  width: 24px;
  height: 24px;
  flex: 0 0 24px;
  border-radius: var(--deck-radius-sm);
  border: 1px solid var(--deck-border);
  background: var(--deck-bg-panel);
  color: var(--deck-muted);
}

.m3-stage-chip-on .m3-stage-indicator {
  background: var(--deck-accent);
  border-color: var(--deck-accent);
  color: var(--deck-on-accent);
}

.m3-deck-quality-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
}

.m3-deck-quality-label {
  font-size: 0.8125rem;
  font-weight: 600;
  color: var(--deck-muted);
  margin-right: 4px;
}

.m3-quality-chip {
  min-height: 28px;
  padding: 4px 12px;
  border-radius: var(--deck-radius-sm);
  border: 1px solid var(--deck-border);
  background: var(--deck-bg-panel);
  color: var(--deck-ink);
  font-size: 0.8125rem;
  font-weight: 600;
  cursor: pointer;
  transition: background-color 100ms ease-out, border-color 100ms ease-out, color 100ms ease-out;
}

.m3-quality-chip:hover:not(.m3-quality-chip-active) {
  background: var(--deck-bg-raised);
  border-color: var(--deck-border-strong);
}

.m3-quality-chip:focus-visible {
  outline: none;
  box-shadow: 0 0 0 2px var(--deck-bg-app), 0 0 0 4px var(--deck-accent);
}

.m3-quality-chip-active {
  background: var(--deck-accent);
  border-color: var(--deck-accent);
  color: var(--deck-on-accent);
}

.m3-deck-summary {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px;
  border-radius: var(--deck-radius-md);
  background: var(--deck-bg-raised);
  border: 1px solid var(--deck-border);
}

.m3-deck-model-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 8px;
}

.m3-deck-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 8px;
  border-radius: var(--deck-radius-sm);
  border: 1px solid var(--deck-border);
  font-size: 0.75rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  background: var(--deck-bg-panel);
  color: var(--deck-ink);
}

.m3-deck-pill-primary {
  font-family: var(--deck-mono);
  background: var(--deck-accent-bg);
  border-color: var(--deck-accent);
  color: var(--deck-ink);
}

.m3-deck-pill-tertiary {
  background: var(--deck-success-bg);
  border-color: var(--deck-success-border);
  color: var(--deck-success);
}

.m3-deck-pill-warning {
  background: var(--deck-warning-bg);
  border-color: var(--deck-warning-border);
  color: var(--deck-warning);
}

.m3-deck-launch {
  min-height: 32px;
  padding: 6px 16px;
  border-radius: var(--deck-radius-sm);
  border: 1px solid var(--deck-accent);
  background: var(--deck-accent);
  color: var(--deck-on-accent);
  font-size: 0.8125rem;
  font-weight: 600;
  cursor: pointer;
  transition: opacity 100ms ease-out;
}

.m3-deck-launch:hover:not(:disabled) {
  opacity: 0.92;
}

.m3-deck-launch:focus-visible {
  outline: none;
  box-shadow: 0 0 0 2px var(--deck-bg-app), 0 0 0 4px var(--deck-accent);
}

.m3-deck-launch:disabled {
  opacity: 0.48;
  cursor: not-allowed;
}

.m3-deck-note {
  margin: 4px 0 0;
  font-size: 0.8125rem;
  color: var(--deck-muted);
}

@media (prefers-reduced-motion: reduce) {
  .m3-deck-scope * {
    transition: none !important;
  }
}

html[data-nirmal-motion="reduced"] .m3-deck-scope *,
html[data-nirmal-motion="off"] .m3-deck-scope *,
html[data-nirmal-lite="on"] .m3-deck-scope *,
html[data-nirmal-gpu-saver="active"] .m3-deck-scope * {
  transition: none !important;
  box-shadow: none !important;
}
`

function StageStatusIcon({ active }: { active: boolean }) {
  if (active) {
    return (
      <svg
        width="14"
        height="14"
        viewBox="0 0 16 16"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M3.5 8.5 6.5 11.5 12.5 4.5" />
      </svg>
    )
  }
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M8 3.5v9M3.5 8h9" />
    </svg>
  )
}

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
            <p className="m3-deck-eyebrow">Workflow Configuration</p>
            <h3>Quick Processing Deck</h3>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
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

        {/* Toggleable Pipeline Stage Chips */}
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
                  <StageStatusIcon active={on} />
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
