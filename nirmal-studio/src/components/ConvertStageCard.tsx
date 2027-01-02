import { useEffect, useId, useRef, useState, type CSSProperties } from 'react'
import { InfoTip } from '../components/InfoTip.tsx'
import type { StudioGuideKey } from '../lib/studioGuidance.ts'

export type ConvertPreset =
  | 'cinema_projector'
  | 'max_compress_5x'
  | 'universal_tv_mobile'
  | 'rtx_turbo_gpu'
  | 'custom'

export type ConvertCodec = 'av1' | 'hevc' | 'h264'
export type ConvertBitDepth = 8 | 10
export type ConvertRateMode = 'target_vmaf' | 'target_size' | 'crf'
export type ConvertEncoderPreference = 'auto' | 'nvenc' | 'cpu'
export type ConvertAudioMode = 'copy' | 'aac_192k' | 'opus_128k'
export type ConvertDenoiseMode = 'off' | 'light_hqdn3d' | 'vulkan_nlmeans'

export interface ConvertStageSettings {
  preset: ConvertPreset
  codec: ConvertCodec
  bit_depth: ConvertBitDepth
  rate_mode: ConvertRateMode
  target_vmaf: number
  target_size_mb: number | null
  target_size_percent: number | null
  crf: number | null
  min_vmaf_floor: number
  encoder_preference: ConvertEncoderPreference
  audio_mode: ConvertAudioMode
  deband: boolean
  denoise: ConvertDenoiseMode
  film_grain: number
  sharpen: number
  faststart: boolean
}

export interface ConvertEstimateReadout {
  estimated_bytes: number
  estimated_ratio: number
  estimated_vmaf: number | null
  estimated_xpsnr: number | null
  chosen_crf: number | null
  encoder: string
  vmaf_floor_warning: string | null
}

export interface ConvertStageCardProps {
  enabled: boolean
  onToggle: (enabled: boolean) => void
  settings: ConvertStageSettings
  onChange: (next: ConvertStageSettings) => void
  sourceSizeBytes?: number | null
  estimate?: ConvertEstimateReadout | null
  availableEncoders?: string[] | null
  postProcessContext?: string | null
  disabled?: boolean
}

type QuickPresetId = Exclude<ConvertPreset, 'custom'>

interface PresetDefinition {
  id: QuickPresetId
  label: string
  detail: string
  settings: Omit<ConvertStageSettings, 'preset'>
}

const BYTES_PER_MB = 1024 * 1024
const BYTES_PER_GB = 1024 * 1024 * 1024

export const DEFAULT_CONVERT_SETTINGS: ConvertStageSettings = {
  preset: 'cinema_projector',
  codec: 'av1',
  bit_depth: 10,
  rate_mode: 'target_vmaf',
  target_vmaf: 95,
  target_size_mb: null,
  target_size_percent: null,
  crf: null,
  min_vmaf_floor: 93,
  encoder_preference: 'auto',
  audio_mode: 'aac_192k',
  deband: false,
  denoise: 'off',
  film_grain: 0,
  sharpen: 0,
  faststart: true,
}

export const CONVERT_PRESETS: readonly PresetDefinition[] = [
  {
    id: 'cinema_projector',
    label: 'Cinema Projector',
    detail: 'AV1 10-bit · VMAF 95+',
    settings: {
      codec: 'av1',
      bit_depth: 10,
      rate_mode: 'target_vmaf',
      target_vmaf: 95,
      target_size_mb: null,
      target_size_percent: null,
      crf: null,
      min_vmaf_floor: 93,
      encoder_preference: 'auto',
      audio_mode: 'aac_192k',
      deband: false,
      denoise: 'off',
      film_grain: 0,
      sharpen: 0,
      faststart: true,
    },
  },
  {
    id: 'max_compress_5x',
    label: 'Max Compress 5×',
    detail: 'AV1 10-bit · 20% target · FGS',
    settings: {
      codec: 'av1',
      bit_depth: 10,
      rate_mode: 'target_size',
      target_vmaf: 95,
      target_size_mb: null,
      target_size_percent: 20,
      crf: null,
      min_vmaf_floor: 93,
      encoder_preference: 'auto',
      audio_mode: 'aac_192k',
      deband: true,
      denoise: 'off',
      film_grain: 8,
      sharpen: 0,
      faststart: true,
    },
  },
  {
    id: 'universal_tv_mobile',
    label: 'Universal TV & Mobile',
    detail: 'HEVC 10-bit hvc1',
    settings: {
      codec: 'hevc',
      bit_depth: 10,
      rate_mode: 'target_vmaf',
      target_vmaf: 95,
      target_size_mb: null,
      target_size_percent: null,
      crf: null,
      min_vmaf_floor: 93,
      encoder_preference: 'auto',
      audio_mode: 'aac_192k',
      deband: false,
      denoise: 'off',
      film_grain: 0,
      sharpen: 0,
      faststart: true,
    },
  },
  {
    id: 'rtx_turbo_gpu',
    label: 'RTX Turbo GPU',
    detail: 'NVENC 10-bit UHQ',
    settings: {
      codec: 'av1',
      bit_depth: 10,
      rate_mode: 'target_vmaf',
      target_vmaf: 94,
      target_size_mb: null,
      target_size_percent: null,
      crf: null,
      min_vmaf_floor: 93,
      encoder_preference: 'nvenc',
      audio_mode: 'aac_192k',
      deband: false,
      denoise: 'off',
      film_grain: 0,
      sharpen: 0,
      faststart: true,
    },
  },
]

const RATE_MODE_OPTIONS: readonly { value: ConvertRateMode; label: string }[] = [
  { value: 'target_vmaf', label: 'VMAF Target' },
  { value: 'target_size', label: 'Target Size' },
  { value: 'crf', label: 'Manual CRF' },
]

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min
  return Math.min(max, Math.max(min, value))
}

export function applyConvertPreset(
  presetId: QuickPresetId,
  _current?: ConvertStageSettings,
): ConvertStageSettings {
  const found = CONVERT_PRESETS.find((preset) => preset.id === presetId) ?? CONVERT_PRESETS[0]!
  return {
    preset: found.id,
    ...found.settings,
  }
}

export function updateConvertSettings(
  current: ConvertStageSettings,
  patch: Partial<ConvertStageSettings>,
): ConvertStageSettings {
  const next: ConvertStageSettings = {
    ...current,
    ...patch,
    preset: patch.preset ?? 'custom',
  }

  if (next.codec === 'h264') {
    next.bit_depth = 8
    next.film_grain = 0
  } else if (next.codec !== 'av1') {
    next.film_grain = 0
  }

  next.target_vmaf = clamp(Math.round(next.target_vmaf * 2) / 2, 80, 99.5)
  next.min_vmaf_floor = clamp(Math.round(next.min_vmaf_floor * 2) / 2, 75, 99)
  next.film_grain = next.codec === 'av1' ? Math.round(clamp(next.film_grain, 0, 50)) : 0
  next.sharpen = clamp(Math.round(next.sharpen * 100) / 100, 0, 1)

  if (next.rate_mode === 'target_size') {
    if (next.target_size_mb === null && next.target_size_percent === null) {
      next.target_size_percent = 20
    }
    if (next.target_size_percent !== null) {
      next.target_size_percent = clamp(Math.round(next.target_size_percent), 5, 95)
    }
    if (next.target_size_mb !== null) {
      next.target_size_mb = clamp(Math.round(next.target_size_mb * 10) / 10, 1, 1_000_000)
    }
  } else if (next.rate_mode === 'crf') {
    next.crf = Math.round(clamp(next.crf ?? 28, 8, 55))
  }

  return next
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  if (bytes >= BYTES_PER_GB) return `${(bytes / BYTES_PER_GB).toFixed(2)} GB`
  if (bytes >= BYTES_PER_MB) {
    const mb = bytes / BYTES_PER_MB
    return `${mb >= 100 ? Math.round(mb) : mb.toFixed(1)} MB`
  }
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`
  return `${Math.round(bytes)} B`
}

export function summarizeConvertStage(settings: ConvertStageSettings): string {
  const codecPart = settings.codec === 'av1'
    ? `AV1 ${settings.bit_depth}-bit`
    : settings.codec === 'hevc'
      ? `HEVC hvc1 · ${settings.bit_depth}-bit`
      : 'H.264 8-bit'

  if (settings.codec === 'hevc' && settings.rate_mode === 'target_vmaf') {
    return codecPart
  }
  if (settings.rate_mode === 'target_vmaf') {
    const vmafText = Number.isInteger(settings.target_vmaf)
      ? String(settings.target_vmaf)
      : settings.target_vmaf.toFixed(1)
    return `${codecPart} · VMAF ${vmafText}`
  }
  if (settings.rate_mode === 'target_size') {
    if (settings.target_size_mb !== null) {
      return `${codecPart} · ${Math.round(settings.target_size_mb)} MB`
    }
    return `${codecPart} · ${Math.round(settings.target_size_percent ?? 20)}% size`
  }
  return `${codecPart} · CRF ${settings.crf ?? 28}`
}

function hasSourceSize(sourceSizeBytes?: number | null): sourceSizeBytes is number {
  return typeof sourceSizeBytes === 'number' && Number.isFinite(sourceSizeBytes) && sourceSizeBytes > 0
}

function hasNvencEncoder(availableEncoders?: string[] | null): boolean {
  if (!availableEncoders) return true
  return availableEncoders.some((name) => name.toLowerCase().includes('nvenc'))
}

function vmafHint(value: number): string {
  if (value >= 96) return 'Transparent for 4K TVs and cinema projectors.'
  if (value >= 94) return 'Matches source on laptops and large monitors.'
  if (value >= 91) return 'Compact archive quality for mobile and tablets.'
  return 'Aggressive compression; inspect dark gradients and grain.'
}

function ConvertIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      style={{ flex: '0 0 16px', color: 'var(--nrm-text-muted)' }}
    >
      <rect x="2.5" y="4" width="15" height="12" rx="2" />
      <path d="M6.5 10h7" />
      <path d="m11 7.5 2.5 2.5L11 12.5" />
    </svg>
  )
}

function WarningIcon() {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      style={{ flex: '0 0 14px' }}
    >
      <path d="M10 3 2.5 16.5h15L10 3Z" />
      <path d="M10 8v4" />
      <path d="M10 14.25h.01" />
    </svg>
  )
}

const HEAD_TITLE_ROW: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 'var(--nrm-space-2)',
  minWidth: 0,
}

const PRESET_GRID: CSSProperties = {
  display: 'grid',
  gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
  gap: 'var(--nrm-space-1)',
}

const SEGMENT_GROUP: CSSProperties = {
  display: 'grid',
  gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
  gap: '2px',
  padding: '2px',
  border: '1px solid var(--nrm-border)',
  borderRadius: 'var(--nrm-radius-sm)',
  background: 'var(--nrm-bg-app)',
}

const RANGE_STYLE: CSSProperties = {
  width: '100%',
  minHeight: '20px',
  padding: 0,
  border: 0,
  background: 'transparent',
  cursor: 'pointer',
}

const CHECKBOX_STYLE: CSSProperties = {
  width: '15px',
  height: '15px',
  minHeight: '15px',
  padding: 0,
  margin: 0,
  flex: '0 0 15px',
}

const CHECKBOX_ROW: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 'var(--nrm-space-2)',
  fontSize: '0.8125rem',
  color: 'var(--nrm-text-primary)',
  cursor: 'pointer',
}

const CONTROL_ROW: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 'var(--nrm-space-2)',
  minWidth: 0,
}

const MONO_VALUE: CSSProperties = {
  fontFamily: 'var(--nrm-font-mono)',
  fontVariantNumeric: 'tabular-nums',
  fontSize: '0.75rem',
  color: 'var(--nrm-text-primary)',
  whiteSpace: 'nowrap',
}

/** A label and its (i) side by side. The (i) sits outside the label, so the control's accessible name is unchanged. */
const FIELD_ROW: CSSProperties = { display: 'flex', alignItems: 'center', gap: 4, minWidth: 0 }
const FIELD_LABEL: CSSProperties = { flex: 1, minWidth: 0 }
const INFO_RIGHT: CSSProperties = { display: 'flex', justifyContent: 'flex-end' }

const HINT_STYLE: CSSProperties = {
  margin: 0,
  fontSize: '0.75rem',
  lineHeight: 1.4,
  color: 'var(--nrm-text-muted)',
}

const TWO_COL_ROW: CSSProperties = {
  display: 'grid',
  gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
  gap: 'var(--nrm-space-2)',
}

const NUMBER_INPUT_STYLE: CSSProperties = {
  width: '76px',
  minHeight: '28px',
  padding: '0 var(--nrm-space-2)',
  fontFamily: 'var(--nrm-font-mono)',
  fontVariantNumeric: 'tabular-nums',
  fontSize: '0.75rem',
}

export function ConvertStageCard({
  enabled,
  onToggle,
  settings,
  onChange,
  sourceSizeBytes = null,
  estimate = null,
  availableEncoders = null,
  postProcessContext = null,
  disabled = false,
}: ConvertStageCardProps) {
  const uid = useId()
  const ids = {
    vmafRange: `${uid}-vmaf`,
    vmafHint: `${uid}-vmaf-hint`,
    sizePercent: `${uid}-size-pct`,
    sizeMb: `${uid}-size-mb`,
    vmafFloor: `${uid}-vmaf-floor`,
    crfRange: `${uid}-crf`,
    crfHint: `${uid}-crf-hint`,
    codec: `${uid}-codec`,
    bitDepth: `${uid}-bit-depth`,
    bitDepthHint: `${uid}-bit-depth-hint`,
    encoder: `${uid}-encoder`,
    encoderHint: `${uid}-encoder-hint`,
    audio: `${uid}-audio`,
    deband: `${uid}-deband`,
    denoise: `${uid}-denoise`,
    filmGrain: `${uid}-film-grain`,
    filmGrainHint: `${uid}-film-grain-hint`,
    sharpen: `${uid}-sharpen`,
    faststart: `${uid}-faststart`,
  }

  const nvencAvailable = hasNvencEncoder(availableEncoders)
  const isH264 = settings.codec === 'h264'
  const isAv1 = settings.codec === 'av1'
  const usingTargetMb = settings.target_size_mb !== null
  const summaryText = enabled ? summarizeConvertStage(settings) : 'Off'
  const validSourceSize = hasSourceSize(sourceSizeBytes)
  const targetPercentValue = settings.target_size_percent ?? 20
  const targetMbValue = settings.target_size_mb ?? (
    validSourceSize ? Math.max(1, Math.round((sourceSizeBytes * 0.2) / BYTES_PER_MB)) : 200
  )
  const computedTargetMb = validSourceSize
    ? (sourceSizeBytes * targetPercentValue) / 100
    : null
  const computedTargetPercent = validSourceSize && targetMbValue > 0
    ? Math.min(100, Math.max(1, (targetMbValue * BYTES_PER_MB * 100) / sourceSizeBytes))
    : null
  const ratioFromPercent = targetPercentValue > 0 ? 100 / targetPercentValue : null
  const ratioFromMb = validSourceSize && targetMbValue > 0
    ? sourceSizeBytes / (targetMbValue * BYTES_PER_MB)
    : null

  const patch = (nextPatch: Partial<ConvertStageSettings>) => {
    onChange(updateConvertSettings(settings, nextPatch))
  }

  // The floor is typed locally and committed on blur or Enter, so "9" on the way to "93" is never clamped to 75.
  const [vmafFloorDraft, setVmafFloorDraft] = useState(() => String(settings.min_vmaf_floor))
  useEffect(() => {
    setVmafFloorDraft(String(settings.min_vmaf_floor))
  }, [settings.min_vmaf_floor])
  const commitVmafFloor = () => {
    const parsed = Number(vmafFloorDraft)
    if (vmafFloorDraft.trim() === '' || !Number.isFinite(parsed)) {
      setVmafFloorDraft(String(settings.min_vmaf_floor))
      return
    }
    const committed = updateConvertSettings(settings, { min_vmaf_floor: parsed }).min_vmaf_floor
    setVmafFloorDraft(String(committed))
    if (committed !== settings.min_vmaf_floor) patch({ min_vmaf_floor: parsed })
  }

  // Target MB follows the same rule: typed locally, committed on blur or Enter, so clearing the field to retype it is not snapped back.
  const [targetMbDraft, setTargetMbDraft] = useState(() => String(targetMbValue))
  useEffect(() => {
    setTargetMbDraft(String(targetMbValue))
  }, [targetMbValue])
  const commitTargetMb = () => {
    const parsed = Number(targetMbDraft)
    if (targetMbDraft.trim() === '' || !Number.isFinite(parsed) || parsed <= 0) {
      setTargetMbDraft(String(targetMbValue))
      return
    }
    if (parsed !== targetMbValue) {
      patch({ rate_mode: 'target_size', target_size_percent: null, target_size_mb: parsed })
    }
  }

  // The 10-bit (or 8-bit) choice made on a non-H.264 codec. H.264 locks output to 8-bit without forgetting it,
  // so switching AV1 -> H.264 -> AV1 restores the user's depth.
  const preferredBitDepth = useRef<ConvertBitDepth>(settings.codec === 'h264' ? 10 : settings.bit_depth)
  useEffect(() => {
    if (settings.codec !== 'h264') preferredBitDepth.current = settings.bit_depth
  }, [settings.codec, settings.bit_depth])

  return (
    <section
      className={`pro-stage-card${enabled ? ' pro-stage-card-on' : ''}`}
      aria-label="Convert & Compress"
    >
      <div className="pro-stage-card-head">
        <div style={HEAD_TITLE_ROW}>
          <ConvertIcon />
          <div style={{ minWidth: 0 }}>
            <span style={FIELD_ROW}><h3>Convert &amp; Compress</h3><InfoTip info="convert.card" /></span>
            <p
              style={{
                fontFamily: enabled ? 'var(--nrm-font-mono)' : undefined,
                fontVariantNumeric: enabled ? 'tabular-nums' : undefined,
              }}
            >
              {summaryText}
            </p>
          </div>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={enabled}
          aria-label="Convert & Compress switch"
          className="pro-switch"
          disabled={disabled}
          onClick={() => onToggle(!enabled)}
        >
          <span className="pro-switch-knob" aria-hidden="true" />
        </button>
      </div>

      {enabled && (
        <div className="pro-stage-card-body" style={{ marginTop: 'var(--nrm-space-3)' }}>
          {postProcessContext && (
            <p style={HINT_STYLE}>{postProcessContext}</p>
          )}

          <div style={INFO_RIGHT}><InfoTip info="convert.presets" /></div>
          <div role="group" aria-label="Compression presets" style={PRESET_GRID}>
            {CONVERT_PRESETS.map((preset) => {
              const active = settings.preset === preset.id
              // The (i) sits beside the card, not inside it: a button cannot contain another interactive control.
              return (
                <div key={preset.id} style={{ display: 'flex', alignItems: 'stretch', gap: 2, minWidth: 0 }}>
                  <button
                    type="button"
                    aria-pressed={active}
                    disabled={disabled}
                    onClick={() => onChange(applyConvertPreset(preset.id, settings))}
                    style={{
                      flex: 1,
                      minWidth: 0,
                      display: 'grid',
                      gap: '2px',
                      minHeight: '44px',
                      padding: '6px var(--nrm-space-2)',
                      border: `1px solid ${active ? 'var(--nrm-accent)' : 'var(--nrm-border)'}`,
                      borderRadius: 'var(--nrm-radius-sm)',
                      background: active ? 'var(--nrm-bg-raised)' : 'var(--nrm-bg-app)',
                      color: 'var(--nrm-text-primary)',
                      textAlign: 'left',
                    }}
                  >
                    <span style={{ fontSize: '0.75rem', fontWeight: 600, lineHeight: 1.25 }}>
                      {preset.label}
                    </span>
                    <span
                      style={{
                        fontSize: '0.75rem',
                        lineHeight: 1.2,
                        color: 'var(--nrm-text-muted)',
                        fontVariantNumeric: 'tabular-nums',
                      }}
                    >
                      {preset.detail}
                    </span>
                  </button>
                  <InfoTip info={`convert.preset.${preset.id}` as StudioGuideKey} />
                </div>
              )
            })}
          </div>

          <div style={INFO_RIGHT}><InfoTip info="convert.rateMode" /></div>
          <div role="group" aria-label="Rate control mode" style={SEGMENT_GROUP}>
            {RATE_MODE_OPTIONS.map((option) => {
              const active = settings.rate_mode === option.value
              return (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={active}
                  disabled={disabled}
                  onClick={() => {
                    if (option.value === 'target_size') {
                      patch({
                        rate_mode: 'target_size',
                        target_size_percent: settings.target_size_mb === null
                          ? (settings.target_size_percent ?? 20)
                          : null,
                        target_size_mb: settings.target_size_mb,
                      })
                    } else if (option.value === 'crf') {
                      patch({
                        rate_mode: 'crf',
                        crf: settings.crf ?? 28,
                      })
                    } else {
                      patch({ rate_mode: 'target_vmaf' })
                    }
                  }}
                  style={{
                    minHeight: '28px',
                    padding: '0 4px',
                    border: `1px solid ${active ? 'var(--nrm-accent)' : 'transparent'}`,
                    borderRadius: 'var(--nrm-radius-xs)',
                    background: active ? 'var(--nrm-bg-raised)' : 'transparent',
                    color: active ? 'var(--nrm-text-primary)' : 'var(--nrm-text-muted)',
                    fontSize: '0.75rem',
                    fontWeight: active ? 600 : 500,
                    whiteSpace: 'nowrap',
                  }}
                >
                  {option.label}
                </button>
              )
            })}
          </div>

          {settings.rate_mode === 'target_vmaf' && (
            <div style={{ display: 'grid', gap: 'var(--nrm-space-1)' }}>
              <div style={CONTROL_ROW}>
                <span style={FIELD_ROW}><label className="pro-field-label" htmlFor={ids.vmafRange} style={FIELD_LABEL}>
                  Target VMAF
                </label><InfoTip info="convert.vmaf" /></span>
                <span style={MONO_VALUE}>{settings.target_vmaf.toFixed(1)}</span>
              </div>
              <input
                id={ids.vmafRange}
                type="range"
                min="85"
                max="98"
                step="0.5"
                value={clamp(settings.target_vmaf, 85, 98)}
                disabled={disabled}
                aria-describedby={ids.vmafHint}
                style={RANGE_STYLE}
                onChange={(event) => patch({ target_vmaf: Number(event.currentTarget.value) })}
              />
              <p id={ids.vmafHint} style={HINT_STYLE}>
                {vmafHint(settings.target_vmaf)}
              </p>
            </div>
          )}

          {settings.rate_mode === 'target_size' && (
            <div style={{ display: 'grid', gap: 'var(--nrm-space-2)' }}>
              <div
                role="group"
                aria-label="Target size unit"
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
                  gap: '2px',
                  padding: '2px',
                  border: '1px solid var(--nrm-border)',
                  borderRadius: 'var(--nrm-radius-sm)',
                  background: 'var(--nrm-bg-app)',
                }}
              >
                <button
                  type="button"
                  aria-pressed={!usingTargetMb}
                  disabled={disabled}
                  onClick={() => patch({
                    rate_mode: 'target_size',
                    target_size_percent: settings.target_size_percent ?? 20,
                    target_size_mb: null,
                  })}
                  style={{
                    minHeight: '26px',
                    padding: '0 6px',
                    border: `1px solid ${!usingTargetMb ? 'var(--nrm-accent)' : 'transparent'}`,
                    borderRadius: 'var(--nrm-radius-xs)',
                    background: !usingTargetMb ? 'var(--nrm-bg-raised)' : 'transparent',
                    color: !usingTargetMb ? 'var(--nrm-text-primary)' : 'var(--nrm-text-muted)',
                    fontSize: '0.75rem',
                    fontWeight: !usingTargetMb ? 600 : 500,
                  }}
                >
                  % of original
                </button>
                <button
                  type="button"
                  aria-pressed={usingTargetMb}
                  disabled={disabled}
                  onClick={() => patch({
                    rate_mode: 'target_size',
                    target_size_percent: null,
                    target_size_mb: targetMbValue,
                  })}
                  style={{
                    minHeight: '26px',
                    padding: '0 6px',
                    border: `1px solid ${usingTargetMb ? 'var(--nrm-accent)' : 'transparent'}`,
                    borderRadius: 'var(--nrm-radius-xs)',
                    background: usingTargetMb ? 'var(--nrm-bg-raised)' : 'transparent',
                    color: usingTargetMb ? 'var(--nrm-text-primary)' : 'var(--nrm-text-muted)',
                    fontSize: '0.75rem',
                    fontWeight: usingTargetMb ? 600 : 500,
                  }}
                >
                  Target MB
                </button>
              </div>

              {!usingTargetMb ? (
                <div style={{ display: 'grid', gap: 'var(--nrm-space-1)' }}>
                  <div style={CONTROL_ROW}>
                    <span style={FIELD_ROW}><label className="pro-field-label" htmlFor={ids.sizePercent} style={FIELD_LABEL}>
                      Size target (%)
                    </label><InfoTip info="convert.targetSize" /></span>
                    <span style={MONO_VALUE}>
                      {`${Math.round(targetPercentValue)}%`}
                      {ratioFromPercent ? ` · ${ratioFromPercent.toFixed(1)}× smaller` : ''}
                    </span>
                  </div>
                  <input
                    id={ids.sizePercent}
                    type="range"
                    min="5"
                    max="95"
                    step="1"
                    value={targetPercentValue}
                    disabled={disabled}
                    style={RANGE_STYLE}
                    onChange={(event) => patch({
                      rate_mode: 'target_size',
                      target_size_percent: Number(event.currentTarget.value),
                      target_size_mb: null,
                    })}
                  />
                  {computedTargetMb !== null && (
                    <p style={{ ...HINT_STYLE, fontFamily: 'var(--nrm-font-mono)', fontVariantNumeric: 'tabular-nums' }}>
                      {`≈ ${formatBytes(computedTargetMb)} from ${formatBytes(sourceSizeBytes!)}`}
                    </p>
                  )}
                </div>
              ) : (
                <div style={CONTROL_ROW}>
                  <span style={FIELD_ROW}><label className="pro-field-label" htmlFor={ids.sizeMb} style={FIELD_LABEL}>
                    Target MB
                  </label><InfoTip info="convert.targetSize" /></span>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--nrm-space-2)' }}>
                    <input
                      id={ids.sizeMb}
                      type="number"
                      min="1"
                      max="1000000"
                      step="1"
                      value={targetMbDraft}
                      disabled={disabled}
                      style={NUMBER_INPUT_STYLE}
                      onChange={(event) => setTargetMbDraft(event.currentTarget.value)}
                      onBlur={commitTargetMb}
                      onKeyDown={(event) => { if (event.key === 'Enter') commitTargetMb() }}
                    />
                    {computedTargetPercent !== null && ratioFromMb !== null && (
                      <span style={{ ...HINT_STYLE, fontFamily: 'var(--nrm-font-mono)', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }}>
                        {`${Math.round(computedTargetPercent)}% · ${ratioFromMb.toFixed(1)}× smaller`}
                      </span>
                    )}
                  </div>
                </div>
              )}

              <div style={CONTROL_ROW}>
                <span style={FIELD_ROW}><label className="pro-field-label" htmlFor={ids.vmafFloor} style={FIELD_LABEL}>
                  Min VMAF floor
                </label><InfoTip info="convert.vmafFloor" /></span>
                <input
                  id={ids.vmafFloor}
                  type="number"
                  min="75"
                  max="99"
                  step="0.5"
                  value={vmafFloorDraft}
                  disabled={disabled}
                  style={NUMBER_INPUT_STYLE}
                  onChange={(event) => setVmafFloorDraft(event.currentTarget.value)}
                  onBlur={commitVmafFloor}
                  onKeyDown={(event) => { if (event.key === 'Enter') commitVmafFloor() }}
                />
              </div>
            </div>
          )}

          {settings.rate_mode === 'crf' && (
            <div style={{ display: 'grid', gap: 'var(--nrm-space-1)' }}>
              <div style={CONTROL_ROW}>
                <span style={FIELD_ROW}><label className="pro-field-label" htmlFor={ids.crfRange} style={FIELD_LABEL}>
                  CRF / CQ
                </label><InfoTip info="convert.crf" /></span>
                <span style={MONO_VALUE}>{settings.crf ?? 28}</span>
              </div>
              <input
                id={ids.crfRange}
                type="range"
                min="12"
                max="45"
                step="1"
                value={clamp(settings.crf ?? 28, 12, 45)}
                disabled={disabled}
                aria-describedby={ids.crfHint}
                style={RANGE_STYLE}
                onChange={(event) => patch({ rate_mode: 'crf', crf: Number(event.currentTarget.value) })}
              />
              <p id={ids.crfHint} style={HINT_STYLE}>
                Lower values keep more detail and increase file size.
              </p>
            </div>
          )}

          {estimate && (
            <div
              aria-live="polite"
              style={{
                display: 'grid',
                gap: 'var(--nrm-space-1)',
                padding: 'var(--nrm-space-2)',
                border: '1px solid var(--nrm-border)',
                borderRadius: 'var(--nrm-radius-sm)',
                background: 'var(--nrm-bg-app)',
              }}
            >
              <div
                style={{
                  ...CONTROL_ROW,
                  flexWrap: 'wrap',
                  fontFamily: 'var(--nrm-font-mono)',
                  fontVariantNumeric: 'tabular-nums',
                  fontSize: '0.75rem',
                }}
              >
                <span style={{ color: 'var(--nrm-text-primary)', fontWeight: 600 }}>
                  {validSourceSize
                    ? `${formatBytes(sourceSizeBytes)} → ${formatBytes(estimate.estimated_bytes)}`
                    : `Est. ${formatBytes(estimate.estimated_bytes)}`}
                </span>
                <span style={{ color: 'var(--nrm-text-muted)' }}>
                  {`${estimate.estimated_ratio.toFixed(1)}× smaller`}
                </span>
              </div>
              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: 'var(--nrm-space-2)',
                  fontSize: '0.75rem',
                  color: 'var(--nrm-text-muted)',
                  fontFamily: 'var(--nrm-font-mono)',
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                {estimate.estimated_vmaf !== null && (
                  <span>{`VMAF ${estimate.estimated_vmaf.toFixed(1)}`}</span>
                )}
                {estimate.chosen_crf !== null && (
                  <span>{`CRF ${estimate.chosen_crf}`}</span>
                )}
                <span>{estimate.encoder}</span>
              </div>
              {estimate.vmaf_floor_warning && (
                <div
                  role="status"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    marginTop: '2px',
                    padding: '4px var(--nrm-space-2)',
                    border: '1px solid var(--nrm-warning)',
                    borderRadius: 'var(--nrm-radius-sm)',
                    background: 'var(--nrm-bg-panel)',
                    color: 'var(--nrm-warning)',
                    fontSize: '0.75rem',
                    lineHeight: 1.35,
                  }}
                >
                  <WarningIcon />
                  <span>{estimate.vmaf_floor_warning}</span>
                </div>
              )}
            </div>
          )}

          <details
            style={{
              borderTop: '1px solid var(--nrm-border)',
              paddingTop: 'var(--nrm-space-2)',
            }}
          >
            <summary
              style={{
                cursor: 'pointer',
                color: 'var(--nrm-text-primary)',
                fontSize: '0.8125rem',
                fontWeight: 600,
                userSelect: 'none',
              }}
            >
              Advanced tuning
              <InfoTip info="convert.advanced" />
            </summary>

            <div style={{ display: 'grid', gap: 'var(--nrm-space-2)', marginTop: 'var(--nrm-space-2)' }}>
              <div style={TWO_COL_ROW}>
                <span style={FIELD_ROW}><label className="pro-field" htmlFor={ids.codec} style={FIELD_LABEL}>
                  <span className="pro-field-label">Codec</span>
                  <select
                    id={ids.codec}
                    value={settings.codec}
                    disabled={disabled}
                    onChange={(event) => {
                      const codec = event.currentTarget.value as ConvertCodec
                      // Returning from H.264 restores the remembered depth; H.264 itself is forced to 8-bit by updateConvertSettings.
                      patch(codec === 'h264' ? { codec } : { codec, bit_depth: preferredBitDepth.current })
                    }}
                  >
                    <option value="av1">AV1</option>
                    <option value="hevc">HEVC (hvc1)</option>
                    <option value="h264">H.264 Legacy</option>
                  </select>
                </label><InfoTip info="convert.codec" /></span>

                <span style={FIELD_ROW}><label className="pro-field" htmlFor={ids.bitDepth} style={FIELD_LABEL}>
                  <span className="pro-field-label">Bit depth</span>
                  <select
                    id={ids.bitDepth}
                    value={String(isH264 ? 8 : settings.bit_depth)}
                    disabled={disabled || isH264}
                    aria-describedby={isH264 ? ids.bitDepthHint : undefined}
                    onChange={(event) => patch({ bit_depth: Number(event.currentTarget.value) as ConvertBitDepth })}
                  >
                    <option value="10">10-bit</option>
                    <option value="8">8-bit</option>
                  </select>
                </label><InfoTip info="convert.bitDepth" /></span>
              </div>
              {isH264 && (
                <p id={ids.bitDepthHint} style={HINT_STYLE}>
                  H.264 locks output to 8-bit High profile.
                </p>
              )}

              <div style={TWO_COL_ROW}>
                <span style={FIELD_ROW}><label className="pro-field" htmlFor={ids.encoder} style={FIELD_LABEL}>
                  <span className="pro-field-label">Encoder</span>
                  <select
                    id={ids.encoder}
                    value={settings.encoder_preference}
                    disabled={disabled}
                    aria-describedby={!nvencAvailable ? ids.encoderHint : undefined}
                    onChange={(event) => patch({ encoder_preference: event.currentTarget.value as ConvertEncoderPreference })}
                  >
                    <option value="auto">Auto</option>
                    <option value="nvenc">{nvencAvailable ? 'RTX NVENC' : 'RTX NVENC (unavailable)'}</option>
                    <option value="cpu">CPU</option>
                  </select>
                </label><InfoTip info="convert.encoder" /></span>

                <span style={FIELD_ROW}><label className="pro-field" htmlFor={ids.audio} style={FIELD_LABEL}>
                  <span className="pro-field-label">Audio</span>
                  <select
                    id={ids.audio}
                    value={settings.audio_mode}
                    disabled={disabled}
                    onChange={(event) => patch({ audio_mode: event.currentTarget.value as ConvertAudioMode })}
                  >
                    <option value="aac_192k">AAC 192k</option>
                    <option value="opus_128k">Opus 128k</option>
                    <option value="copy">Copy original</option>
                  </select>
                </label><InfoTip info="convert.audio" /></span>
              </div>
              {!nvencAvailable && (
                <p id={ids.encoderHint} style={HINT_STYLE}>
                  NVENC unavailable on this host; Auto uses CPU encoding.
                </p>
              )}

              <span style={FIELD_ROW}><label className="pro-field" htmlFor={ids.denoise} style={FIELD_LABEL}>
                <span className="pro-field-label">Denoise</span>
                <select
                  id={ids.denoise}
                  value={settings.denoise}
                  disabled={disabled}
                  onChange={(event) => patch({ denoise: event.currentTarget.value as ConvertDenoiseMode })}
                >
                  <option value="off">Off</option>
                  <option value="light_hqdn3d">Light 3D</option>
                  <option value="vulkan_nlmeans">NLMeans</option>
                </select>
              </label><InfoTip info="convert.denoise" /></span>

              <div style={{ display: 'grid', gap: 'var(--nrm-space-1)' }}>
                <div style={CONTROL_ROW}>
                  <span style={FIELD_ROW}><label className="pro-field-label" htmlFor={ids.filmGrain} style={FIELD_LABEL}>
                    Film grain synthesis
                  </label><InfoTip info="convert.filmGrain" /></span>
                  <span style={MONO_VALUE}>{isAv1 ? settings.film_grain : 0}</span>
                </div>
                <input
                  id={ids.filmGrain}
                  type="range"
                  min="0"
                  max="30"
                  step="1"
                  value={isAv1 ? clamp(settings.film_grain, 0, 30) : 0}
                  disabled={disabled || !isAv1}
                  aria-describedby={!isAv1 ? ids.filmGrainHint : undefined}
                  style={RANGE_STYLE}
                  onChange={(event) => patch({ film_grain: Number(event.currentTarget.value) })}
                />
                {!isAv1 && (
                  <p id={ids.filmGrainHint} style={HINT_STYLE}>
                    Available for AV1 only.
                  </p>
                )}
              </div>

              <div style={{ display: 'grid', gap: 'var(--nrm-space-1)' }}>
                <div style={CONTROL_ROW}>
                  <span style={FIELD_ROW}><label className="pro-field-label" htmlFor={ids.sharpen} style={FIELD_LABEL}>
                    Contrast sharpen
                  </label><InfoTip info="convert.sharpen" /></span>
                  <span style={MONO_VALUE}>{settings.sharpen.toFixed(2)}</span>
                </div>
                <input
                  id={ids.sharpen}
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={clamp(settings.sharpen, 0, 1)}
                  disabled={disabled}
                  style={RANGE_STYLE}
                  onChange={(event) => patch({ sharpen: Number(event.currentTarget.value) })}
                />
              </div>

              <span style={FIELD_ROW}><label htmlFor={ids.deband} style={{ ...CHECKBOX_ROW, ...FIELD_LABEL }}>
                <input
                  id={ids.deband}
                  type="checkbox"
                  checked={settings.deband}
                  disabled={disabled}
                  style={CHECKBOX_STYLE}
                  onChange={(event) => patch({ deband: event.currentTarget.checked })}
                />
                <span>10-bit Deband</span>
              </label><InfoTip info="convert.deband" /></span>

              <span style={FIELD_ROW}><label htmlFor={ids.faststart} style={{ ...CHECKBOX_ROW, ...FIELD_LABEL }}>
                <input
                  id={ids.faststart}
                  type="checkbox"
                  checked={settings.faststart}
                  disabled={disabled}
                  style={CHECKBOX_STYLE}
                  onChange={(event) => patch({ faststart: event.currentTarget.checked })}
                />
                <span>Streaming faststart (moov front)</span>
              </label><InfoTip info="convert.faststart" /></span>
            </div>
          </details>
        </div>
      )}
    </section>
  )
}
