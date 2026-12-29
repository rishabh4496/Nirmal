import { useCallback, useEffect, useMemo, useState } from 'react'
import { FxSurface3D } from './FxSurface3D'

export type SettingsCategory =
  | 'detection'
  | 'demosaic'
  | 'upscale'
  | 'subtitles'
  | 'verify'
  | 'hardware'

export interface AdvancedStudioConfig {
  presetId: string
  // Category 1 — Detection & Continuity
  detectorModel: 'rfdetr-seg-medium'
  mosaicSensitivity: 'normal' | 'high'
  priorDemosaicSensitivity: 'normal' | 'high'
  coarseStride: number
  minAreaPercent: number
  gapBridgeFrames: number
  contextPaddingFrames: number
  hardCutThreshold: number
  respectHardCuts: boolean
  protectFaces: boolean
  restoreEvenIfUncensored: boolean
  // Category 2 — De-Mosaic & Generative LTX
  generativeModel:
    | 'kiyo-ltx-v1.2'
    | 'open-jasna-ltx'
    | 'seedvr2-3b'
    | 'flashvsr-plus'
    | 'ltx-2.5-ic-loras'
    | 'kiyo-v4'
  ltxStrength: number
  rescueMode: 'guided_reanchor_ltx' | 'direct_diffusion_refine' | 'max_photorealism_two_stage'
  teaCacheEnabled: boolean
  teaCacheThreshold: number
  quantization: 'auto' | 'fp8' | 'int8' | 'nf4'
  windowFrames: number
  overlapFrames: number
  tailReflectPadFrames: number
  fullFrameTiled: boolean
  featheredSeamWidthPx: number
  // Category 3 — AI Upscaling & Enhancement
  upscalerModel:
    | 'fast.realesrgan-x4plus'
    | 'fast.span'
    | 'fast.realplksr'
    | 'seedvr2-3b'
    | 'flashvsr-plus'
  scaleTarget: '1.5x' | '2x' | '4x' | '1080p' | '4k'
  upscaleTileSize: 'auto' | '256' | '512' | '768'
  upscaleTileOverlap: 16 | 32 | 64
  temporalStability: 'off' | 'native' | 'flow_confidence'
  detailSynthesis: 'conservative' | 'balanced' | 'high'
  upscalePrecision: 'fp16' | 'fp32'
  matchSourceFilmGrain: boolean
  // Category 4 — Subtitles & Audio
  subtitleCheckpoint: 'faster-whisper-small'
  subtitleDevice: 'auto' | 'cuda' | 'cpu'
  autoTranslateToEnglish: boolean
  skipIfEmbeddedSubtitles: boolean
  outputContainer: 'auto' | 'mkv' | 'mp4'
  subtitleBeamSize: number
  vadFilterEnabled: boolean
  passthroughAudioAndChapters: boolean
  // Category 5 — Verification Gate & Quality
  residualThreshold: number
  minSharpnessGain: number
  temporalSeamCheck: boolean
  seamLuminanceCheck: boolean
  maxAutoRetries: number
  flagBorderlineSpans: boolean
  // Category 6 — Hardware, GPU Profiles & Export
  hardwareTopology: 'single_4070_12gb' | 'single_3060_6gb' | 'dual_4070_3060_work_steal'
  gpuMemoryCapPercent: number
  ramCapGb: number
  gpuTimeCapMinutes: number
  codec: 'h264' | 'hevc' | 'av1'
  qualityMode: 'same_as_source' | 'higher'
  limitTo1080p: boolean
  keepHighFps: boolean
  vrVideo: boolean
  exportPatchFile: boolean
  weightsFolder: string
  outputFolder: string
  tempFolder: string
  postJobAction: 'none' | 'sleep' | 'shutdown'
  autoPause3dDuringCuda: boolean
}

export const ADVANCED_PROFILES_STORAGE_KEY = 'nirmal.studio.advanced_profiles.v1'

export interface SettingsCategoryMeta {
  id: SettingsCategory
  index: number
  label: string
  shortLabel: string
  description: string
}

export const ADVANCED_SETTINGS_CATEGORIES: SettingsCategoryMeta[] = [
  {
    id: 'detection',
    index: 1,
    label: '1. Detection & Continuity',
    shortLabel: 'Detection',
    description: 'RF-DETR Seg Medium v2 mosaic detection, blur sensitivity, gap bridging & hard-cut clamping.',
  },
  {
    id: 'demosaic',
    index: 2,
    label: '2. De-Mosaic & Generative LTX',
    shortLabel: 'De-Mosaic / LTX',
    description: 'Generative model selection, rescue strategy, quantization, TeaCache, windowing & seam feathering.',
  },
  {
    id: 'upscale',
    index: 3,
    label: '3. AI Upscaling & Enhancement',
    shortLabel: 'Upscaling',
    description: 'Super-resolution model, target resolution, tiling, temporal stability, precision & grain matching.',
  },
  {
    id: 'subtitles',
    index: 4,
    label: '4. Subtitles & Audio',
    shortLabel: 'Subtitles & Audio',
    description: 'Faster-Whisper MIT checkpoint, auto English translation, VAD, container & bit-exact passthrough.',
  },
  {
    id: 'verify',
    index: 5,
    label: '5. Verification Gate & Quality',
    shortLabel: 'Verification',
    description: 'Residual mosaic gate, sharpness gain anti-repeat check, flicker/luminance checks & auto-escalation.',
  },
  {
    id: 'hardware',
    index: 6,
    label: '6. Hardware, GPU Profiles & Export',
    shortLabel: 'Hardware & Export',
    description: 'GPU topology, driver-safe VRAM/RAM/time caps, NVENC codec, storage paths & 3D auto-pause.',
  },
]

export const DEFAULT_ADVANCED_CONFIG: AdvancedStudioConfig = {
  presetId: 'standard_mosaic_ltx',
  // Category 1 — Detection & Continuity
  detectorModel: 'rfdetr-seg-medium',
  mosaicSensitivity: 'normal',
  priorDemosaicSensitivity: 'normal',
  coarseStride: 6,
  minAreaPercent: 2,
  gapBridgeFrames: 18,
  contextPaddingFrames: 12,
  hardCutThreshold: 0.45,
  respectHardCuts: true,
  protectFaces: true,
  restoreEvenIfUncensored: false,
  // Category 2 — De-Mosaic & Generative LTX
  generativeModel: 'kiyo-ltx-v1.2',
  ltxStrength: 1.05,
  rescueMode: 'guided_reanchor_ltx',
  teaCacheEnabled: true,
  teaCacheThreshold: 0.15,
  quantization: 'auto',
  windowFrames: 96,
  overlapFrames: 12,
  tailReflectPadFrames: 8,
  fullFrameTiled: false,
  featheredSeamWidthPx: 24,
  // Category 3 — AI Upscaling & Enhancement
  upscalerModel: 'fast.realesrgan-x4plus',
  scaleTarget: '2x',
  upscaleTileSize: 'auto',
  upscaleTileOverlap: 32,
  temporalStability: 'native',
  detailSynthesis: 'balanced',
  upscalePrecision: 'fp16',
  matchSourceFilmGrain: true,
  // Category 4 — Subtitles & Audio
  subtitleCheckpoint: 'faster-whisper-small',
  subtitleDevice: 'auto',
  autoTranslateToEnglish: true,
  skipIfEmbeddedSubtitles: true,
  outputContainer: 'mkv',
  subtitleBeamSize: 5,
  vadFilterEnabled: true,
  passthroughAudioAndChapters: true,
  // Category 5 — Verification Gate & Quality
  residualThreshold: 0.25,
  minSharpnessGain: 1.15,
  temporalSeamCheck: true,
  seamLuminanceCheck: true,
  maxAutoRetries: 2,
  flagBorderlineSpans: true,
  // Category 6 — Hardware, GPU Profiles & Export
  hardwareTopology: 'single_4070_12gb',
  gpuMemoryCapPercent: 90,
  ramCapGb: 26,
  gpuTimeCapMinutes: 0,
  codec: 'hevc',
  qualityMode: 'same_as_source',
  limitTo1080p: false,
  keepHighFps: true,
  vrVideo: false,
  exportPatchFile: false,
  weightsFolder: 'F:\\kukkiri\\models',
  outputFolder: 'F:\\NirmalOutput',
  tempFolder: 'F:\\NirmalTemp (Auto Non-C:)',
  postJobAction: 'none',
  autoPause3dDuringCuda: true,
}

export interface PresetCard {
  id: string
  title: string
  badge: string
  tone: 'cyan' | 'violet' | 'emerald' | 'amber'
  summary: string
  patch: Partial<AdvancedStudioConfig>
}

export const PRESET_CARDS: PresetCard[] = [
  {
    id: 'standard_mosaic_ltx',
    title: 'Standard Mosaic (LTX-2.5)',
    badge: 'RTX 4070 FP8',
    tone: 'cyan',
    summary: 'kiyo-ltx-v1.2 · strength 1.05 · stride 6 · min-area 2% · 8-frame tail pad · TeaCache ON.',
    patch: {
      generativeModel: 'kiyo-ltx-v1.2',
      ltxStrength: 1.05,
      coarseStride: 6,
      minAreaPercent: 2,
      quantization: 'fp8',
      teaCacheEnabled: true,
      teaCacheThreshold: 0.15,
      rescueMode: 'guided_reanchor_ltx',
      hardwareTopology: 'single_4070_12gb',
      limitTo1080p: false,
    },
  },
  {
    id: 'prior_demosaic_rescue',
    title: 'Already-Demosaiced Rescue',
    badge: 'Photorealistic',
    tone: 'violet',
    summary: 'Guided Re-Anchor LTX (1.15) + High blur sensitivity + Anti-Repeat sharpness gate (1.25×).',
    patch: {
      generativeModel: 'kiyo-ltx-v1.2',
      priorDemosaicSensitivity: 'high',
      ltxStrength: 1.15,
      rescueMode: 'guided_reanchor_ltx',
      minSharpnessGain: 1.25,
      maxAutoRetries: 2,
      flagBorderlineSpans: true,
    },
  },
  {
    id: 'long_video_fast_skip',
    title: 'Long-Video Fast Skip',
    badge: '10×–20× Scout',
    tone: 'emerald',
    summary: 'Stride 10 lossless GOP copy on clean spans + TeaCache 0.22 + gap-bridge 18 + SPAN 4×.',
    patch: {
      coarseStride: 10,
      teaCacheEnabled: true,
      teaCacheThreshold: 0.22,
      gapBridgeFrames: 18,
      contextPaddingFrames: 12,
      upscalerModel: 'fast.span',
      codec: 'hevc',
    },
  },
  {
    id: 'max_quality_two_stage',
    title: 'Max Quality 2-Stage',
    badge: 'LTX + SeedVR2',
    tone: 'violet',
    summary: 'Guided Re-Anchor LTX-2.5 followed by SeedVR2-3B micro-texture polish & archival bitrate.',
    patch: {
      rescueMode: 'max_photorealism_two_stage',
      ltxStrength: 1.15,
      upscalerModel: 'seedvr2-3b',
      detailSynthesis: 'high',
      qualityMode: 'higher',
      maxAutoRetries: 3,
      tailReflectPadFrames: 8,
    },
  },
  {
    id: 'rtx3060_6gb_safe',
    title: 'RTX 3060 6 GB Safe',
    badge: '6 GB VRAM Cap',
    tone: 'amber',
    summary: 'INT8 block offload · 1080p cap · 85% VRAM limit · 256px tiles · 12 GB RAM cap.',
    patch: {
      hardwareTopology: 'single_3060_6gb',
      quantization: 'int8',
      limitTo1080p: true,
      gpuMemoryCapPercent: 85,
      ramCapGb: 12,
      windowFrames: 64,
      overlapFrames: 8,
      upscaleTileSize: '256',
      upscalerModel: 'fast.span',
    },
  },
  {
    id: 'dual_gpu_work_stealing',
    title: 'Dual-GPU Work-Stealing',
    badge: '4070 + 3060',
    tone: 'cyan',
    summary: 'RTX 4070 FP8 primary + RTX 3060 INT8 helper · 121-frame window · AV1 NVENC export.',
    patch: {
      hardwareTopology: 'dual_4070_3060_work_steal',
      generativeModel: 'open-jasna-ltx',
      windowFrames: 121,
      overlapFrames: 17,
      tailReflectPadFrames: 8,
      gpuMemoryCapPercent: 88,
      codec: 'av1',
    },
  },
]

export interface SavedStudioProfile {
  name: string
  savedAt: string
  config: AdvancedStudioConfig
}

const M3_ADVANCED_CSS = `
.m3-adv-scope {
  --m3-surface: #0f172a;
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
  --m3-secondary: #a78bfa;
  --m3-secondary-container: rgba(139, 92, 246, 0.2);
  --m3-on-secondary-container: #e4dcff;
  --m3-tertiary: #34d399;
  --m3-tertiary-container: rgba(16, 185, 129, 0.18);
  --m3-on-tertiary-container: #a7f3d0;
  --m3-warning-container: rgba(245, 158, 11, 0.18);
  --m3-on-warning-container: #fde68a;
  --m3-input-bg: rgba(7, 12, 24, 0.78);
  --m3-switch-track: #2e3e5c;
  --m3-switch-thumb: #dbe8ff;
  display: flex;
  flex-direction: column;
  gap: 18px;
  color: var(--m3-on-surface);
}

html[data-nirmal-theme="paper"] .m3-adv-scope {
  --m3-surface: #f4f7fb;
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
  --m3-secondary: #5b37c2;
  --m3-secondary-container: #ece6ff;
  --m3-on-secondary-container: #2e1576;
  --m3-tertiary: #047857;
  --m3-tertiary-container: #d7f6ea;
  --m3-on-tertiary-container: #064e3b;
  --m3-warning-container: #fef3c7;
  --m3-on-warning-container: #78350f;
  --m3-input-bg: #f8fafc;
  --m3-switch-track: #cbd5e1;
  --m3-switch-thumb: #ffffff;
}

html[data-nirmal-theme="high-contrast"] .m3-adv-scope {
  --m3-surface-container: #050505;
  --m3-surface-container-high: #111111;
  --m3-on-surface: #ffffff;
  --m3-on-surface-variant: #e2e8f0;
  --m3-outline: #ffffff;
  --m3-outline-strong: #00ffff;
  --m3-primary: #00ffff;
  --m3-on-primary: #000000;
  --m3-primary-container: #002b2b;
  --m3-on-primary-container: #bfffff;
  --m3-input-bg: #000000;
  --m3-switch-track: #333333;
}

.m3-adv-header {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px;
}

.m3-adv-header h3 {
  margin: 0;
  font-size: 1.2rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: var(--m3-on-surface);
}

.m3-adv-eyebrow {
  margin: 0 0 4px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--m3-primary);
}

.m3-profile-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.m3-input {
  padding: 9px 13px;
  border-radius: 14px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-input-bg);
  color: var(--m3-on-surface);
  font-size: 0.85rem;
  transition: border-color 180ms ease, box-shadow 180ms ease;
}

.m3-input:focus {
  outline: none;
  border-color: var(--m3-primary);
  box-shadow: 0 0 0 3px var(--m3-primary-container);
}

.m3-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 9px 16px;
  border-radius: 999px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-surface-container-high);
  color: var(--m3-on-surface);
  font-size: 0.82rem;
  font-weight: 700;
  cursor: pointer;
  transition: transform 220ms cubic-bezier(0.2, 0.9, 0.25, 1.2), border-color 180ms ease, background 180ms ease, box-shadow 180ms ease;
}

.m3-btn:hover:not(:disabled) {
  transform: translateY(-1px) scale(1.015);
  border-color: var(--m3-outline-strong);
}

.m3-btn:active:not(:disabled) {
  transform: scale(0.975);
}

.m3-btn-primary {
  background: var(--m3-primary);
  border-color: var(--m3-primary);
  color: var(--m3-on-primary);
}

.m3-btn-tonal {
  background: var(--m3-primary-container);
  border-color: var(--m3-outline-strong);
  color: var(--m3-on-primary-container);
}

.m3-preset-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(245px, 1fr));
  gap: 14px;
}

.m3-preset-card {
  cursor: pointer;
  border-radius: 24px !important;
  transition: transform 240ms cubic-bezier(0.2, 0.9, 0.25, 1.15), border-color 200ms ease;
}

.m3-preset-card-active {
  border-color: var(--m3-primary) !important;
  box-shadow: 0 0 0 2px var(--m3-primary-container), 0 18px 38px rgba(0, 0, 0, 0.22) !important;
}

.m3-preset-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}

.m3-preset-top strong {
  color: var(--m3-on-surface);
  font-size: 0.94rem;
}

.m3-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  background: var(--m3-secondary-container);
  color: var(--m3-on-secondary-container);
  border: 1px solid transparent;
}

.m3-badge-primary {
  background: var(--m3-primary-container);
  color: var(--m3-on-primary-container);
}

.m3-badge-tertiary {
  background: var(--m3-tertiary-container);
  color: var(--m3-on-tertiary-container);
}

.m3-badge-warning {
  background: var(--m3-warning-container);
  color: var(--m3-on-warning-container);
}

.m3-muted {
  margin: 0;
  font-size: 0.81rem;
  line-height: 1.45;
  color: var(--m3-on-surface-variant);
}

.m3-saved-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.m3-saved-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 6px 4px 12px;
  border-radius: 999px;
  background: var(--m3-primary-container);
  border: 1px solid var(--m3-outline-strong);
  color: var(--m3-on-primary-container);
}

.m3-saved-chip button {
  background: transparent;
  border: none;
  color: inherit;
  cursor: pointer;
  font-size: 0.78rem;
  font-weight: 700;
  padding: 2px 6px;
  border-radius: 999px;
}

.m3-saved-chip button:hover {
  background: rgba(255, 255, 255, 0.14);
}

.m3-cat-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 6px;
  border-radius: 22px;
  background: var(--m3-surface-container-high);
  border: 1px solid var(--m3-outline);
  margin-bottom: 16px;
}

.m3-cat-tab {
  flex: 1 1 165px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 10px 14px;
  border-radius: 16px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--m3-on-surface-variant);
  font-size: 0.8rem;
  font-weight: 700;
  cursor: pointer;
  transition: transform 200ms cubic-bezier(0.2, 0.9, 0.25, 1.2), background 200ms ease, color 180ms ease, border-color 180ms ease;
}

.m3-cat-tab:hover {
  color: var(--m3-on-surface);
  background: var(--m3-primary-container);
}

.m3-cat-tab-active {
  background: var(--m3-primary);
  color: var(--m3-on-primary);
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.2);
}

.m3-section-banner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 14px;
  padding: 11px 14px;
  border-radius: 16px;
  background: var(--m3-surface-container-high);
  border: 1px solid var(--m3-outline);
}

.m3-section-banner strong {
  color: var(--m3-on-surface);
  font-size: 0.9rem;
}

.m3-settings-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(275px, 1fr));
  gap: 14px;
}

.m3-field-card {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 13px 15px;
  border-radius: 18px;
  background: var(--m3-surface-container);
  border: 1px solid var(--m3-outline);
  transition: border-color 180ms ease, background 180ms ease;
}

.m3-field-card:hover {
  border-color: var(--m3-outline-strong);
}

.m3-field-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 0.81rem;
  font-weight: 700;
  color: var(--m3-on-surface);
}

.m3-field-hint {
  font-size: 0.72rem;
  color: var(--m3-on-surface-variant);
}

.m3-value-badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  background: var(--m3-primary-container);
  color: var(--m3-on-primary-container);
  white-space: nowrap;
}

.m3-range {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: 8px;
  border-radius: 999px;
  background: linear-gradient(
    90deg,
    var(--m3-primary) 0%,
    var(--m3-primary) var(--m3-fill, 50%),
    var(--m3-switch-track) var(--m3-fill, 50%),
    var(--m3-switch-track) 100%
  );
  outline: none;
  cursor: pointer;
}

.m3-range::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 20px;
  height: 20px;
  border-radius: 999px;
  background: var(--m3-primary);
  border: 3px solid var(--m3-surface-container);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.32);
  transition: transform 180ms cubic-bezier(0.2, 0.9, 0.25, 1.3);
}

.m3-range:hover::-webkit-slider-thumb,
.m3-range:active::-webkit-slider-thumb {
  transform: scale(1.18);
}

.m3-range::-moz-range-thumb {
  width: 20px;
  height: 20px;
  border-radius: 999px;
  background: var(--m3-primary);
  border: 3px solid var(--m3-surface-container);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.32);
}

.m3-select {
  width: 100%;
  padding: 9px 12px;
  border-radius: 12px;
  border: 1px solid var(--m3-outline);
  background: var(--m3-input-bg);
  color: var(--m3-on-surface);
  font-size: 0.84rem;
  font-weight: 600;
}

.m3-select option {
  background: #0f172a;
  color: #f1f5ff;
}

html[data-nirmal-theme="paper"] .m3-select option {
  background: #ffffff;
  color: #0f172a;
}

.m3-switch-card {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 13px 15px;
  border-radius: 18px;
  background: var(--m3-surface-container);
  border: 1px solid var(--m3-outline);
  cursor: pointer;
  text-align: left;
  width: 100%;
  transition: border-color 180ms ease, background 180ms ease;
}

.m3-switch-card:hover {
  border-color: var(--m3-outline-strong);
}

.m3-switch-copy {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.m3-switch-copy strong {
  font-size: 0.83rem;
  color: var(--m3-on-surface);
}

.m3-switch-copy small {
  font-size: 0.72rem;
  color: var(--m3-on-surface-variant);
}

.m3-switch-track {
  position: relative;
  flex: 0 0 52px;
  width: 52px;
  height: 30px;
  border-radius: 999px;
  background: var(--m3-switch-track);
  border: 1px solid var(--m3-outline);
  transition: background 220ms cubic-bezier(0.2, 0.9, 0.25, 1.2), border-color 200ms ease;
}

.m3-switch-track-on {
  background: var(--m3-primary);
  border-color: var(--m3-primary);
}

.m3-switch-thumb {
  position: absolute;
  top: 4px;
  left: 4px;
  width: 20px;
  height: 20px;
  border-radius: 999px;
  background: var(--m3-switch-thumb);
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
  transition: transform 240ms cubic-bezier(0.2, 0.9, 0.25, 1.3), background 180ms ease;
}

.m3-switch-track-on .m3-switch-thumb {
  transform: translateX(22px);
  background: var(--m3-on-primary);
}

.m3-summary-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--m3-outline);
}

.m3-summary-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

@media (prefers-reduced-motion: reduce) {
  .m3-adv-scope * {
    transition: none !important;
    animation: none !important;
  }
}

html[data-nirmal-lite="on"] .m3-adv-scope *,
html[data-nirmal-gpu-saver="active"] .m3-adv-scope * {
  transition: none !important;
  box-shadow: none !important;
}
`

function loadSavedProfiles(): SavedStudioProfile[] {
  if (typeof window === 'undefined' || !window.localStorage) return []
  try {
    const raw = window.localStorage.getItem(ADVANCED_PROFILES_STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed
      .filter(
        (entry): entry is SavedStudioProfile =>
          Boolean(entry) &&
          typeof entry.name === 'string' &&
          entry.config &&
          typeof entry.config === 'object',
      )
      .map((entry) => ({
        name: entry.name,
        savedAt: typeof entry.savedAt === 'string' ? entry.savedAt : '',
        config: { ...DEFAULT_ADVANCED_CONFIG, ...entry.config },
      }))
  } catch {
    return []
  }
}

function persistSavedProfiles(profiles: SavedStudioProfile[]): void {
  if (typeof window === 'undefined' || !window.localStorage) return
  try {
    window.localStorage.setItem(ADVANCED_PROFILES_STORAGE_KEY, JSON.stringify(profiles))
  } catch {
    // Ignore storage quota or private-mode failures
  }
}

function rangePercent(value: number, min: number, max: number): string {
  const pct = max <= min ? 0 : Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100))
  return `${Math.round(pct * 10) / 10}%`
}

interface M3SwitchProps {
  id: string
  checked: boolean
  title: string
  description: string
  onToggle: (next: boolean) => void
}

function M3Switch({ id, checked, title, description, onToggle }: M3SwitchProps) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      className="m3-switch-card"
      onClick={() => onToggle(!checked)}
    >
      <span className="m3-switch-copy">
        <strong>{title}</strong>
        <small>{description}</small>
      </span>
      <span
        className={`m3-switch-track${checked ? ' m3-switch-track-on' : ''}`}
        aria-hidden="true"
      >
        <span className="m3-switch-thumb" />
      </span>
    </button>
  )
}

interface M3SliderProps {
  id: string
  label: string
  valueLabel: string
  hint?: string
  min: number
  max: number
  step: number
  value: number
  onChange: (value: number) => void
}

function M3Slider({
  id,
  label,
  valueLabel,
  hint,
  min,
  max,
  step,
  value,
  onChange,
}: M3SliderProps) {
  return (
    <label className="m3-field-card" htmlFor={id}>
      <span className="m3-field-top">
        <span>{label}</span>
        <span className="m3-value-badge">{valueLabel}</span>
      </span>
      <input
        id={id}
        type="range"
        className="m3-range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ ['--m3-fill' as string]: rangePercent(value, min, max) }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {hint ? <span className="m3-field-hint">{hint}</span> : null}
    </label>
  )
}

export interface AdvancedSettingsStudioProps {
  initialCategory?: SettingsCategory
  initialConfig?: Partial<AdvancedStudioConfig>
  onConfigChange?: (config: AdvancedStudioConfig) => void
}

export function AdvancedSettingsStudio({
  initialCategory = 'detection',
  initialConfig,
  onConfigChange,
}: AdvancedSettingsStudioProps = {}) {
  const [config, setConfig] = useState<AdvancedStudioConfig>(() => ({
    ...DEFAULT_ADVANCED_CONFIG,
    ...(initialConfig ?? {}),
  }))
  const [section, setSection] = useState<SettingsCategory>(initialCategory)
  const [profileName, setProfileName] = useState('')
  const [profileStatus, setProfileStatus] = useState<string | null>(null)
  const [savedProfiles, setSavedProfiles] = useState<SavedStudioProfile[]>(() => loadSavedProfiles())

  useEffect(() => {
    onConfigChange?.(config)
  }, [config, onConfigChange])

  const activeCategoryMeta = useMemo(
    () =>
      ADVANCED_SETTINGS_CATEGORIES.find((cat) => cat.id === section) ??
      ADVANCED_SETTINGS_CATEGORIES[0]!,
    [section],
  )

  const applyPreset = useCallback((preset: PresetCard) => {
    setConfig((prev) => ({ ...prev, ...preset.patch, presetId: preset.id }))
    setProfileStatus(`Applied preset: ${preset.title}`)
  }, [])

  const update = useCallback(
    <K extends keyof AdvancedStudioConfig>(key: K, value: AdvancedStudioConfig[K]) => {
      setConfig((prev) => ({ ...prev, [key]: value, presetId: 'custom' }))
    },
    [],
  )

  const handleSaveProfile = useCallback(() => {
    const trimmed = profileName.trim()
    if (!trimmed) {
      setProfileStatus('Enter a profile name to save locally.')
      return
    }
    const nextEntry: SavedStudioProfile = {
      name: trimmed,
      savedAt: new Date().toISOString(),
      config,
    }
    setSavedProfiles((prev) => {
      const next = [...prev.filter((p) => p.name !== trimmed), nextEntry]
      persistSavedProfiles(next)
      return next
    })
    setProfileName('')
    setProfileStatus(`Saved custom profile "${trimmed}" to localStorage.`)
  }, [config, profileName])

  const handleLoadProfile = useCallback((prof: SavedStudioProfile) => {
    setConfig({ ...DEFAULT_ADVANCED_CONFIG, ...prof.config })
    setProfileStatus(`Loaded custom profile "${prof.name}".`)
  }, [])

  const handleDeleteProfile = useCallback((name: string) => {
    setSavedProfiles((prev) => {
      const next = prev.filter((p) => p.name !== name)
      persistSavedProfiles(next)
      return next
    })
    setProfileStatus(`Deleted custom profile "${name}".`)
  }, [])

  const handleResetDefaults = useCallback(() => {
    setConfig(DEFAULT_ADVANCED_CONFIG)
    setProfileStatus('Reset all 6 categories to Nirmal verified defaults.')
  }, [])

  return (
    <div className="m3-adv-scope nle-advanced-studio">
      <style>{M3_ADVANCED_CSS}</style>

      {/* Preset Cards & Custom Profile Toolbar */}
      <div className="m3-adv-header">
        <div>
          <p className="m3-adv-eyebrow">Material 3 Expressive · 6-Category Pro Studio</p>
          <h3>Settings, Hardware Profiles &amp; Advanced Pipeline Controls</h3>
        </div>
        <div className="m3-profile-toolbar">
          <input
            type="text"
            className="m3-input"
            value={profileName}
            onChange={(e) => setProfileName(e.target.value)}
            placeholder="Custom profile name…"
            aria-label="Custom profile name"
          />
          <button
            type="button"
            className="m3-btn m3-btn-primary"
            onClick={handleSaveProfile}
          >
            Save Profile
          </button>
          <button
            type="button"
            className="m3-btn"
            onClick={handleResetDefaults}
          >
            Reset Defaults
          </button>
        </div>
      </div>

      {profileStatus ? (
        <p className="nle-inline-note" role="status">{profileStatus}</p>
      ) : null}

      {savedProfiles.length > 0 ? (
        <div className="m3-saved-row" aria-label="Saved custom profiles">
          {savedProfiles.map((prof) => (
            <div key={prof.name} className="m3-saved-chip">
              <button type="button" onClick={() => handleLoadProfile(prof)}>
                Load: {prof.name}
              </button>
              <button
                type="button"
                aria-label={`Delete ${prof.name}`}
                onClick={() => handleDeleteProfile(prof.name)}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      ) : null}

      <div className="m3-preset-grid">
        {PRESET_CARDS.map((preset) => (
          <FxSurface3D
            key={preset.id}
            accent={config.presetId === preset.id ? 'cyan' : preset.tone}
            intensity="medium"
            className={`m3-preset-card${config.presetId === preset.id ? ' m3-preset-card-active' : ''}`}
            onClick={() => applyPreset(preset)}
            role="button"
            tabIndex={0}
            aria-pressed={config.presetId === preset.id}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                applyPreset(preset)
              }
            }}
          >
            <div className="m3-preset-top">
              <strong>{preset.title}</strong>
              <span className={`m3-badge${config.presetId === preset.id ? ' m3-badge-primary' : ''}`}>
                {preset.badge}
              </span>
            </div>
            <p className="m3-muted">{preset.summary}</p>
          </FxSurface3D>
        ))}
      </div>

      {/* 6-Category Advanced Settings Shell */}
      <FxSurface3D accent="cyan" intensity="subtle" className="nle-settings-shell">
        <div
          className="m3-cat-tabs"
          role="tablist"
          aria-label="Advanced settings categories"
        >
          {ADVANCED_SETTINGS_CATEGORIES.map((cat) => {
            const active = section === cat.id
            return (
              <button
                key={cat.id}
                id={`m3-adv-tab-${cat.id}`}
                type="button"
                role="tab"
                aria-selected={active}
                aria-controls={`m3-adv-panel-${cat.id}`}
                className={`m3-cat-tab${active ? ' m3-cat-tab-active' : ''}`}
                onClick={() => setSection(cat.id)}
              >
                {cat.label}
              </button>
            )
          })}
        </div>

        <div className="m3-section-banner">
          <div>
            <strong>{activeCategoryMeta.label}</strong>
            <p className="m3-muted">{activeCategoryMeta.description}</p>
          </div>
          <span className="m3-badge m3-badge-tertiary">
            Category {activeCategoryMeta.index} of 6
          </span>
        </div>

        {/* Category 1 — Detection & Continuity */}
        {section === 'detection' ? (
          <div
            id="m3-adv-panel-detection"
            role="tabpanel"
            aria-labelledby="m3-adv-tab-detection"
            className="m3-settings-grid"
          >
            <label className="m3-field-card" htmlFor="m3-detector-model">
              <span className="m3-field-top">
                <span>Block-Mosaic Detector</span>
                <span className="m3-badge m3-badge-primary">v2</span>
              </span>
              <select
                id="m3-detector-model"
                className="m3-select"
                value={config.detectorModel}
                onChange={(e) => update('detectorModel', e.target.value as 'rfdetr-seg-medium')}
              >
                <option value="rfdetr-seg-medium">RF-DETR Seg Medium v2 (TensorRT / CUDA)</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-mosaic-sens">
              <span className="m3-field-top">
                <span>Block-Mosaic Sensitivity</span>
                <span className="m3-value-badge">{config.mosaicSensitivity === 'high' ? 'High' : 'Normal'}</span>
              </span>
              <select
                id="m3-mosaic-sens"
                className="m3-select"
                value={config.mosaicSensitivity}
                onChange={(e) => update('mosaicSensitivity', e.target.value as 'normal' | 'high')}
              >
                <option value="normal">Normal (Balanced precision)</option>
                <option value="high">High (Catch faint / fine grids)</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-prior-sens">
              <span className="m3-field-top">
                <span>Prior-Demosaic Blur Sensitivity</span>
                <span className="m3-value-badge">{config.priorDemosaicSensitivity === 'high' ? 'High' : 'Normal'}</span>
              </span>
              <select
                id="m3-prior-sens"
                className="m3-select"
                value={config.priorDemosaicSensitivity}
                onChange={(e) => update('priorDemosaicSensitivity', e.target.value as 'normal' | 'high')}
              >
                <option value="normal">Normal</option>
                <option value="high">High (Aggressive blur rescue)</option>
              </select>
            </label>

            <M3Slider
              id="m3-coarse-stride"
              label="Coarse Stride"
              valueLabel={`Every ${config.coarseStride} frames`}
              hint="Sample stride for fast skip-bypass scouting (default 6)."
              min={1}
              max={16}
              step={1}
              value={config.coarseStride}
              onChange={(v) => update('coarseStride', v)}
            />

            <M3Slider
              id="m3-min-area"
              label="Minimum Mosaic Area"
              valueLabel={`${config.minAreaPercent}%`}
              hint="Ignore regions below this frame percentage (default 2%)."
              min={0}
              max={25}
              step={0.5}
              value={config.minAreaPercent}
              onChange={(v) => update('minAreaPercent', v)}
            />

            <M3Slider
              id="m3-gap-bridge"
              label="Gap-Bridge Frames"
              valueLabel={`${config.gapBridgeFrames} f`}
              hint="Merge adjacent detections within this hysteresis window (default 18)."
              min={0}
              max={48}
              step={1}
              value={config.gapBridgeFrames}
              onChange={(v) => update('gapBridgeFrames', v)}
            />

            <M3Slider
              id="m3-context-padding"
              label="Context Padding"
              valueLabel={`±${config.contextPaddingFrames} f`}
              hint="Temporal lead/trail context added to each detected span (default 12)."
              min={0}
              max={32}
              step={1}
              value={config.contextPaddingFrames}
              onChange={(v) => update('contextPaddingFrames', v)}
            />

            <M3Slider
              id="m3-hard-cut-threshold"
              label="Hard-Cut Threshold"
              valueLabel={config.hardCutThreshold.toFixed(2)}
              hint="Histogram delta sensitivity for shot-boundary clamping (0.20–0.85)."
              min={0.2}
              max={0.85}
              step={0.01}
              value={config.hardCutThreshold}
              onChange={(v) => update('hardCutThreshold', v)}
            />

            <M3Switch
              id="m3-respect-cuts"
              checked={config.respectHardCuts}
              title="Respect Hard Scene Cuts"
              description="Clamp spans and gap bridging at detected shot boundaries."
              onToggle={(next) => update('respectHardCuts', next)}
            />

            <M3Switch
              id="m3-protect-faces"
              checked={config.protectFaces}
              title="Face-Protection Guard"
              description="Prevent unintended edits over unmasked facial regions."
              onToggle={(next) => update('protectFaces', next)}
            />

            <M3Switch
              id="m3-restore-uncensored"
              checked={config.restoreEvenIfUncensored}
              title="Restore Even If Video Looks Uncensored"
              description="Bypass zero-AI skip gate for forced rescue inspection."
              onToggle={(next) => update('restoreEvenIfUncensored', next)}
            />
          </div>
        ) : null}

        {/* Category 2 — De-Mosaic & Generative LTX */}
        {section === 'demosaic' ? (
          <div
            id="m3-adv-panel-demosaic"
            role="tabpanel"
            aria-labelledby="m3-adv-tab-demosaic"
            className="m3-settings-grid"
          >
            <label className="m3-field-card" htmlFor="m3-gen-model">
              <span className="m3-field-top">
                <span>Generative Restoration Model</span>
                <span className="m3-badge m3-badge-primary">6 Engines</span>
              </span>
              <select
                id="m3-gen-model"
                className="m3-select"
                value={config.generativeModel}
                onChange={(e) =>
                  update('generativeModel', e.target.value as AdvancedStudioConfig['generativeModel'])
                }
              >
                <option value="kiyo-ltx-v1.2">kiyo-ltx-v1.2 (Default LTX-2.5 22B)</option>
                <option value="open-jasna-ltx">open-jasna-ltx (PH-SR 121-Frame)</option>
                <option value="seedvr2-3b">seedvr2-3b (One-Step Diffusion Rescue)</option>
                <option value="flashvsr-plus">flashvsr-plus (Windows SDPA Generic)</option>
                <option value="ltx-2.5-ic-loras">ltx-2.5-ic-loras (Gated Official IC-LoRAs)</option>
                <option value="kiyo-v4">kiyo-v4 (BasicVSR++ Fast TensorRT)</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-rescue-mode">
              <span className="m3-field-top">
                <span>Already-Demosaiced Rescue Mode</span>
                <span className="m3-badge">Rescue</span>
              </span>
              <select
                id="m3-rescue-mode"
                className="m3-select"
                value={config.rescueMode}
                onChange={(e) =>
                  update('rescueMode', e.target.value as AdvancedStudioConfig['rescueMode'])
                }
              >
                <option value="guided_reanchor_ltx">Auto-Guided Re-Anchor + LTX</option>
                <option value="direct_diffusion_refine">Direct Diffusion Refine</option>
                <option value="max_photorealism_two_stage">Max-Photorealism 2-Stage</option>
              </select>
            </label>

            <M3Slider
              id="m3-ltx-strength"
              label="LTX Strength"
              valueLabel={config.ltxStrength.toFixed(2)}
              hint="LoRA restoration guidance weight (0.50–1.40, default 1.05)."
              min={0.5}
              max={1.4}
              step={0.05}
              value={config.ltxStrength}
              onChange={(v) => update('ltxStrength', v)}
            />

            <label className="m3-field-card" htmlFor="m3-quantization">
              <span className="m3-field-top">
                <span>Quantization</span>
                <span className="m3-value-badge">{config.quantization.toUpperCase()}</span>
              </span>
              <select
                id="m3-quantization"
                className="m3-select"
                value={config.quantization}
                onChange={(e) =>
                  update('quantization', e.target.value as AdvancedStudioConfig['quantization'])
                }
              >
                <option value="auto">Auto (FP8 on 4070 / INT8 on 3060)</option>
                <option value="fp8">FP8 Ada (float8_e4m3fn)</option>
                <option value="int8">INT8 Block-Offload (6 GB safe)</option>
                <option value="nf4">NF4 Ultra-Low VRAM</option>
              </select>
            </label>

            <M3Slider
              id="m3-window-frames"
              label="Window Frames"
              valueLabel={`${config.windowFrames} f`}
              hint="Temporal inference window length (32–121 frames)."
              min={32}
              max={121}
              step={1}
              value={config.windowFrames}
              onChange={(v) => update('windowFrames', v)}
            />

            <M3Slider
              id="m3-overlap-frames"
              label="Window Overlap"
              valueLabel={`${config.overlapFrames} f`}
              hint="Temporal blending overlap between windows (4–24 frames)."
              min={4}
              max={24}
              step={1}
              value={config.overlapFrames}
              onChange={(v) => update('overlapFrames', v)}
            />

            <M3Slider
              id="m3-tail-pad"
              label="8-Frame Tail Reflect Padding"
              valueLabel={`${config.tailReflectPadFrames} f`}
              hint="Eliminates tail-frame smearing on short spans (0–16 frames)."
              min={0}
              max={16}
              step={1}
              value={config.tailReflectPadFrames}
              onChange={(v) => update('tailReflectPadFrames', v)}
            />

            <M3Slider
              id="m3-seam-width"
              label="Feathered Seam Width"
              valueLabel={`${config.featheredSeamWidthPx} px`}
              hint="Soft Gaussian mask feathering around mosaic boundaries (8–64 px)."
              min={8}
              max={64}
              step={2}
              value={config.featheredSeamWidthPx}
              onChange={(v) => update('featheredSeamWidthPx', v)}
            />

            <M3Switch
              id="m3-teacache-toggle"
              checked={config.teaCacheEnabled}
              title="TeaCache Acceleration"
              description="Caches unchanged transformer blocks for 1.8×–2.5× faster LTX."
              onToggle={(next) => update('teaCacheEnabled', next)}
            />

            <M3Slider
              id="m3-teacache-threshold"
              label="TeaCache Threshold"
              valueLabel={config.teaCacheThreshold.toFixed(2)}
              hint="Higher = faster skip reuse; lower = tighter frame fidelity (0.05–0.35)."
              min={0.05}
              max={0.35}
              step={0.01}
              value={config.teaCacheThreshold}
              onChange={(v) => update('teaCacheThreshold', v)}
            />

            <M3Switch
              id="m3-full-frame-tiled"
              checked={config.fullFrameTiled}
              title="Tiled --full-frame Mode"
              description="Processes full frame in overlapping tiles when masks cover wide spans."
              onToggle={(next) => update('fullFrameTiled', next)}
            />
          </div>
        ) : null}

        {/* Category 3 — AI Upscaling & Enhancement */}
        {section === 'upscale' ? (
          <div
            id="m3-adv-panel-upscale"
            role="tabpanel"
            aria-labelledby="m3-adv-tab-upscale"
            className="m3-settings-grid"
          >
            <label className="m3-field-card" htmlFor="m3-upscaler-model">
              <span className="m3-field-top">
                <span>Upscaler Model</span>
                <span className="m3-badge m3-badge-tertiary">5 Models</span>
              </span>
              <select
                id="m3-upscaler-model"
                className="m3-select"
                value={config.upscalerModel}
                onChange={(e) =>
                  update('upscalerModel', e.target.value as AdvancedStudioConfig['upscalerModel'])
                }
              >
                <option value="fast.realesrgan-x4plus">Real-ESRGAN x4plus</option>
                <option value="fast.span">4xNomosUni SPAN</option>
                <option value="fast.realplksr">4x WebPhoto RealPLKSR</option>
                <option value="seedvr2-3b">SeedVR2-3B</option>
                <option value="flashvsr-plus">FlashVSR+</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-scale-target">
              <span className="m3-field-top">
                <span>Scale Target</span>
                <span className="m3-value-badge">{config.scaleTarget.toUpperCase()}</span>
              </span>
              <select
                id="m3-scale-target"
                className="m3-select"
                value={config.scaleTarget}
                onChange={(e) =>
                  update('scaleTarget', e.target.value as AdvancedStudioConfig['scaleTarget'])
                }
              >
                <option value="1.5x">1.5×</option>
                <option value="2x">2×</option>
                <option value="4x">4×</option>
                <option value="1080p">1080p</option>
                <option value="4k">4K UHD</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-tile-size">
              <span className="m3-field-top">
                <span>Tile Size</span>
                <span className="m3-value-badge">{config.upscaleTileSize === 'auto' ? 'Auto' : `${config.upscaleTileSize} px`}</span>
              </span>
              <select
                id="m3-tile-size"
                className="m3-select"
                value={config.upscaleTileSize}
                onChange={(e) =>
                  update('upscaleTileSize', e.target.value as AdvancedStudioConfig['upscaleTileSize'])
                }
              >
                <option value="auto">Auto (VRAM-aware)</option>
                <option value="256">256 px (RTX 3060 Safe)</option>
                <option value="512">512 px (Balanced)</option>
                <option value="768">768 px (RTX 4070 High)</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-tile-overlap">
              <span className="m3-field-top">
                <span>Tile Overlap</span>
                <span className="m3-value-badge">{config.upscaleTileOverlap} px</span>
              </span>
              <select
                id="m3-tile-overlap"
                className="m3-select"
                value={String(config.upscaleTileOverlap)}
                onChange={(e) =>
                  update('upscaleTileOverlap', Number(e.target.value) as 16 | 32 | 64)
                }
              >
                <option value="16">16 px (Fast)</option>
                <option value="32">32 px (Default seamless)</option>
                <option value="64">64 px (Zero visible seams)</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-temporal-stability">
              <span className="m3-field-top">
                <span>Temporal Stability</span>
                <span className="m3-value-badge">{config.temporalStability.replace('_', ' ')}</span>
              </span>
              <select
                id="m3-temporal-stability"
                className="m3-select"
                value={config.temporalStability}
                onChange={(e) =>
                  update('temporalStability', e.target.value as AdvancedStudioConfig['temporalStability'])
                }
              >
                <option value="off">Off</option>
                <option value="native">Native</option>
                <option value="flow_confidence">Flow Confidence</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-detail-synth">
              <span className="m3-field-top">
                <span>Detail Synthesis</span>
                <span className="m3-value-badge">{config.detailSynthesis}</span>
              </span>
              <select
                id="m3-detail-synth"
                className="m3-select"
                value={config.detailSynthesis}
                onChange={(e) =>
                  update('detailSynthesis', e.target.value as AdvancedStudioConfig['detailSynthesis'])
                }
              >
                <option value="conservative">Conservative</option>
                <option value="balanced">Balanced</option>
                <option value="high">High</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-upscale-precision">
              <span className="m3-field-top">
                <span>Precision</span>
                <span className="m3-value-badge">{config.upscalePrecision.toUpperCase()}</span>
              </span>
              <select
                id="m3-upscale-precision"
                className="m3-select"
                value={config.upscalePrecision}
                onChange={(e) =>
                  update('upscalePrecision', e.target.value as 'fp16' | 'fp32')
                }
              >
                <option value="fp16">FP16 (Fast Tensor Core)</option>
                <option value="fp32">FP32 (Exact archival math)</option>
              </select>
            </label>

            <M3Switch
              id="m3-match-grain"
              checked={config.matchSourceFilmGrain}
              title="Match Source Film Grain"
              description="Re-applies subtle source-matched organic texture after upscaling."
              onToggle={(next) => update('matchSourceFilmGrain', next)}
            />
          </div>
        ) : null}

        {/* Category 4 — Subtitles & Audio */}
        {section === 'subtitles' ? (
          <div
            id="m3-adv-panel-subtitles"
            role="tabpanel"
            aria-labelledby="m3-adv-tab-subtitles"
            className="m3-settings-grid"
          >
            <label className="m3-field-card" htmlFor="m3-sub-checkpoint">
              <span className="m3-field-top">
                <span>Checkpoint</span>
                <span className="m3-badge m3-badge-warning">MIT</span>
              </span>
              <select
                id="m3-sub-checkpoint"
                className="m3-select"
                value={config.subtitleCheckpoint}
                onChange={(e) =>
                  update('subtitleCheckpoint', e.target.value as 'faster-whisper-small')
                }
              >
                <option value="faster-whisper-small">faster-whisper-small (MIT · CTranslate2)</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-sub-device">
              <span className="m3-field-top">
                <span>Inference Device</span>
                <span className="m3-value-badge">{config.subtitleDevice.toUpperCase()}</span>
              </span>
              <select
                id="m3-sub-device"
                className="m3-select"
                value={config.subtitleDevice}
                onChange={(e) =>
                  update('subtitleDevice', e.target.value as 'auto' | 'cuda' | 'cpu')
                }
              >
                <option value="auto">Auto (CUDA when available)</option>
                <option value="cuda">CUDA GPU</option>
                <option value="cpu">CPU (Zero VRAM)</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-output-container">
              <span className="m3-field-top">
                <span>Output Container</span>
                <span className="m3-value-badge">{config.outputContainer.toUpperCase()}</span>
              </span>
              <select
                id="m3-output-container"
                className="m3-select"
                value={config.outputContainer}
                onChange={(e) =>
                  update('outputContainer', e.target.value as 'auto' | 'mkv' | 'mp4')
                }
              >
                <option value="auto">Auto (Preserve source container)</option>
                <option value="mkv">MKV (Matroska · multi-track)</option>
                <option value="mp4">MP4 (Broad device support)</option>
              </select>
            </label>

            <M3Slider
              id="m3-beam-size"
              label="Beam Size"
              valueLabel={`Beam ${config.subtitleBeamSize}`}
              hint="Higher beam width improves translation accuracy (1–5)."
              min={1}
              max={5}
              step={1}
              value={config.subtitleBeamSize}
              onChange={(v) => update('subtitleBeamSize', v)}
            />

            <M3Switch
              id="m3-auto-translate"
              checked={config.autoTranslateToEnglish}
              title="Auto-Translate Non-English to English"
              description="Detects source language and outputs clean English SRT/track."
              onToggle={(next) => update('autoTranslateToEnglish', next)}
            />

            <M3Switch
              id="m3-skip-embedded-subs"
              checked={config.skipIfEmbeddedSubtitles}
              title="Skip If Embedded Subtitles Exist"
              description="Saves compute when usable subtitles are already muxed."
              onToggle={(next) => update('skipIfEmbeddedSubtitles', next)}
            />

            <M3Switch
              id="m3-vad-filter"
              checked={config.vadFilterEnabled}
              title="Voice Activity Detection (VAD) Filter"
              description="Suppresses music/silence hallucinations during transcription."
              onToggle={(next) => update('vadFilterEnabled', next)}
            />

            <M3Switch
              id="m3-audio-passthrough"
              checked={config.passthroughAudioAndChapters}
              title="Bit-Exact Audio & Chapters Passthrough"
              description="Stream-copies original audio codecs, tags & chapter markers."
              onToggle={(next) => update('passthroughAudioAndChapters', next)}
            />
          </div>
        ) : null}

        {/* Category 5 — Verification Gate & Quality */}
        {section === 'verify' ? (
          <div
            id="m3-adv-panel-verify"
            role="tabpanel"
            aria-labelledby="m3-adv-tab-verify"
            className="m3-settings-grid"
          >
            <M3Slider
              id="m3-residual-threshold"
              label="Residual Mosaic Confidence Fail Threshold"
              valueLabel={config.residualThreshold.toFixed(2)}
              hint="Re-runs span if RF-DETR residual confidence exceeds cap (0.05–0.60)."
              min={0.05}
              max={0.6}
              step={0.05}
              value={config.residualThreshold}
              onChange={(v) => update('residualThreshold', v)}
            />

            <M3Slider
              id="m3-sharpness-gain"
              label="Anti-Repeat Min Sharpness Gain"
              valueLabel={`${config.minSharpnessGain.toFixed(2)}×`}
              hint="Rejects blurry no-op rescue passes below this gain (1.00×–2.00×)."
              min={1.0}
              max={2.0}
              step={0.05}
              value={config.minSharpnessGain}
              onChange={(v) => update('minSharpnessGain', v)}
            />

            <M3Slider
              id="m3-max-retries"
              label="Max Auto-Escalation Retries"
              valueLabel={`${config.maxAutoRetries}`}
              hint="Escalates strength/model automatically on failed spans (0–3, default 2)."
              min={0}
              max={3}
              step={1}
              value={config.maxAutoRetries}
              onChange={(v) => update('maxAutoRetries', v)}
            />

            <M3Switch
              id="m3-flicker-gate"
              checked={config.temporalSeamCheck}
              title="Temporal Optical-Flow Flicker Gate"
              description="Flags inter-frame shimmer or motion discontinuity inside restored spans."
              onToggle={(next) => update('temporalSeamCheck', next)}
            />

            <M3Switch
              id="m3-luminance-gate"
              checked={config.seamLuminanceCheck}
              title="Seam Luminance Continuity Check"
              description="Verifies restored patch exposure matches surrounding unmasked pixels."
              onToggle={(next) => update('seamLuminanceCheck', next)}
            />

            <M3Switch
              id="m3-flag-borderline"
              checked={config.flagBorderlineSpans}
              title="Flag Borderline Spans on Timeline"
              description="Highlights amber review markers in the Studio heatmap timeline."
              onToggle={(next) => update('flagBorderlineSpans', next)}
            />
          </div>
        ) : null}

        {/* Category 6 — Hardware, GPU Profiles & Export */}
        {section === 'hardware' ? (
          <div
            id="m3-adv-panel-hardware"
            role="tabpanel"
            aria-labelledby="m3-adv-tab-hardware"
            className="m3-settings-grid"
          >
            <label className="m3-field-card" htmlFor="m3-hw-topology">
              <span className="m3-field-top">
                <span>Hardware Topology Preset</span>
                <span className="m3-badge m3-badge-primary">CUDA</span>
              </span>
              <select
                id="m3-hw-topology"
                className="m3-select"
                value={config.hardwareTopology}
                onChange={(e) =>
                  update('hardwareTopology', e.target.value as AdvancedStudioConfig['hardwareTopology'])
                }
              >
                <option value="single_4070_12gb">Single RTX 4070 12 GB</option>
                <option value="single_3060_6gb">Single RTX 3060 6 GB Safe</option>
                <option value="dual_4070_3060_work_steal">Dual-GPU RTX 4070 + RTX 3060 Work-Stealing</option>
              </select>
            </label>

            <M3Slider
              id="m3-gpu-cap"
              label="GPU Memory Cap"
              valueLabel={`${config.gpuMemoryCapPercent}%`}
              hint="Driver-safe cap preventing Windows WDDM thrashing (50%–90%)."
              min={50}
              max={90}
              step={5}
              value={config.gpuMemoryCapPercent}
              onChange={(v) => update('gpuMemoryCapPercent', v)}
            />

            <M3Slider
              id="m3-ram-cap"
              label="System RAM Cap"
              valueLabel={`${config.ramCapGb} GB`}
              hint="Reserved headroom keeps Windows desktop responsive (8–64 GB)."
              min={8}
              max={64}
              step={2}
              value={config.ramCapGb}
              onChange={(v) => update('ramCapGb', v)}
            />

            <M3Slider
              id="m3-gpu-time-cap"
              label="GPU Time Cap"
              valueLabel={config.gpuTimeCapMinutes === 0 ? 'Unlimited' : `${config.gpuTimeCapMinutes} min`}
              hint="Auto-pause gracefully after runtime cap (0–480 min)."
              min={0}
              max={480}
              step={15}
              value={config.gpuTimeCapMinutes}
              onChange={(v) => update('gpuTimeCapMinutes', v)}
            />

            <label className="m3-field-card" htmlFor="m3-codec">
              <span className="m3-field-top">
                <span>Video Codec</span>
                <span className="m3-value-badge">{config.codec.toUpperCase()}</span>
              </span>
              <select
                id="m3-codec"
                className="m3-select"
                value={config.codec}
                onChange={(e) => update('codec', e.target.value as 'h264' | 'hevc' | 'av1')}
              >
                <option value="h264">H.264 (Maximum compatibility)</option>
                <option value="hevc">HEVC / H.265 (High efficiency)</option>
                <option value="av1">AV1 (Ada RTX 40-Series NVENC)</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-quality-mode">
              <span className="m3-field-top">
                <span>Quality</span>
                <span className="m3-value-badge">{config.qualityMode === 'higher' ? 'Archival' : 'Matched'}</span>
              </span>
              <select
                id="m3-quality-mode"
                className="m3-select"
                value={config.qualityMode}
                onChange={(e) =>
                  update('qualityMode', e.target.value as 'same_as_source' | 'higher')
                }
              >
                <option value="same_as_source">Same as source</option>
                <option value="higher">Higher archival</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-post-action">
              <span className="m3-field-top">
                <span>Post-Job Action</span>
                <span className="m3-value-badge">{config.postJobAction}</span>
              </span>
              <select
                id="m3-post-action"
                className="m3-select"
                value={config.postJobAction}
                onChange={(e) =>
                  update('postJobAction', e.target.value as 'none' | 'sleep' | 'shutdown')
                }
              >
                <option value="none">None</option>
                <option value="sleep">Sleep</option>
                <option value="shutdown">Shut down PC</option>
              </select>
            </label>

            <label className="m3-field-card" htmlFor="m3-weights-folder">
              <span className="m3-field-top"><span>Weights Folder</span></span>
              <input
                id="m3-weights-folder"
                type="text"
                className="m3-input"
                value={config.weightsFolder}
                onChange={(e) => update('weightsFolder', e.target.value)}
              />
            </label>

            <label className="m3-field-card" htmlFor="m3-output-folder">
              <span className="m3-field-top"><span>Output Folder</span></span>
              <input
                id="m3-output-folder"
                type="text"
                className="m3-input"
                value={config.outputFolder}
                onChange={(e) => update('outputFolder', e.target.value)}
              />
            </label>

            <label className="m3-field-card" htmlFor="m3-temp-folder">
              <span className="m3-field-top"><span>Non-C: Temp Folder</span></span>
              <input
                id="m3-temp-folder"
                type="text"
                className="m3-input"
                value={config.tempFolder}
                onChange={(e) => update('tempFolder', e.target.value)}
              />
            </label>

            <M3Switch
              id="m3-limit-1080p"
              checked={config.limitTo1080p}
              title="Limit to 1080p"
              description="Caps working resolution for RTX 3060 6 GB safe runs."
              onToggle={(next) => update('limitTo1080p', next)}
            />

            <M3Switch
              id="m3-keep-high-fps"
              checked={config.keepHighFps}
              title="Keep >30 fps"
              description="Preserves 50/60/120 fps motion without down-sampling."
              onToggle={(next) => update('keepHighFps', next)}
            />

            <M3Switch
              id="m3-vr-video"
              checked={config.vrVideo}
              title="VR Video Stereo Mode"
              description="Handles SBS / TB stereo projection flags during muxing."
              onToggle={(next) => update('vrVideo', next)}
            />

            <M3Switch
              id="m3-export-patch"
              checked={config.exportPatchFile}
              title="Export Patch File"
              description="Saves optional sidecar diff patch for non-destructive review."
              onToggle={(next) => update('exportPatchFile', next)}
            />

            <M3Switch
              id="m3-auto-pause-3d"
              checked={config.autoPause3dDuringCuda}
              title="Auto-Pause 3D Visuals During CUDA Processing"
              description="Drops UI shaders and WebGL tilt to 0% GPU while inference runs."
              onToggle={(next) => update('autoPause3dDuringCuda', next)}
            />
          </div>
        ) : null}

        <div className="m3-summary-strip">
          <div className="m3-summary-pills">
            <span className="m3-badge m3-badge-primary">{config.generativeModel}</span>
            <span className="m3-badge">{config.upscalerModel} · {config.scaleTarget.toUpperCase()}</span>
            <span className="m3-badge m3-badge-tertiary">VRAM ≤ {config.gpuMemoryCapPercent}% · RAM ≤ {config.ramCapGb} GB</span>
            <span className="m3-badge m3-badge-warning">{config.codec.toUpperCase()} · {config.outputContainer.toUpperCase()}</span>
          </div>
          <span className="m3-field-hint">
            Active preset: <strong>{config.presetId}</strong>
          </span>
        </div>
      </FxSurface3D>
    </div>
  )
}
