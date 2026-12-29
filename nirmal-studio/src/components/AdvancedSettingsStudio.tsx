import { useCallback, useState } from 'react'
import { FxSurface3D } from './FxSurface3D'

export interface AdvancedStudioConfig {
  presetId: string
  // Detection & Continuity
  detectorModel: 'rfdetr-seg-medium'
  mosaicSensitivity: 'normal' | 'high'
  priorDemosaicSensitivity: 'normal' | 'high'
  minAreaPercent: number
  gapBridgeFrames: number
  contextPaddingFrames: number
  respectHardCuts: boolean
  protectFaces: boolean
  restoreEvenIfUncensored: boolean
  // Generative Engine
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
  // Verification Gate
  residualThreshold: number
  minSharpnessGain: number
  temporalSeamCheck: boolean
  maxAutoRetries: number
  // Export & Hardware
  codec: 'h264' | 'hevc' | 'av1'
  qualityMode: 'same_as_source' | 'higher'
  limitTo1080p: boolean
  keepHighFps: boolean
  vrVideo: boolean
  exportPatchFile: boolean
  gpuMemoryCapPercent: number
  ramCapGb: number
  gpuTimeCapMinutes: number
  tempFolder: string
  postJobAction: 'none' | 'sleep' | 'shutdown'
}

export const DEFAULT_ADVANCED_CONFIG: AdvancedStudioConfig = {
  presetId: 'standard_mosaic_ltx',
  detectorModel: 'rfdetr-seg-medium',
  mosaicSensitivity: 'normal',
  priorDemosaicSensitivity: 'normal',
  minAreaPercent: 2,
  gapBridgeFrames: 18,
  contextPaddingFrames: 12,
  respectHardCuts: true,
  protectFaces: true,
  restoreEvenIfUncensored: false,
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
  residualThreshold: 0.25,
  minSharpnessGain: 1.15,
  temporalSeamCheck: true,
  maxAutoRetries: 2,
  codec: 'hevc',
  qualityMode: 'same_as_source',
  limitTo1080p: false,
  keepHighFps: true,
  vrVideo: false,
  exportPatchFile: false,
  gpuMemoryCapPercent: 90,
  ramCapGb: 26,
  gpuTimeCapMinutes: 0,
  tempFolder: 'F:\\NirmalTemp (Auto Non-C:)',
  postJobAction: 'none',
}

interface PresetCard {
  id: string
  title: string
  badge: string
  summary: string
  patch: Partial<AdvancedStudioConfig>
}

const PRESET_CARDS: PresetCard[] = [
  {
    id: 'standard_mosaic_ltx',
    title: 'Standard Mosaic (LTX-2.5)',
    badge: 'RTX 4070 FP8',
    summary: 'kiyo-ltx-v1.2 · strength 1.05 · min-area 2% · 8-frame tail pad · TeaCache ON.',
    patch: {
      generativeModel: 'kiyo-ltx-v1.2',
      ltxStrength: 1.05,
      minAreaPercent: 2,
      quantization: 'fp8',
      teaCacheEnabled: true,
      rescueMode: 'guided_reanchor_ltx',
      limitTo1080p: false,
    },
  },
  {
    id: 'prior_demosaic_rescue',
    title: 'Already-Demosaiced Rescue',
    badge: 'Photorealistic',
    summary: 'Guided Re-Anchor LTX (1.15) + High blur sensitivity + Anti-Repeat sharpness gate.',
    patch: {
      generativeModel: 'kiyo-ltx-v1.2',
      priorDemosaicSensitivity: 'high',
      ltxStrength: 1.15,
      rescueMode: 'guided_reanchor_ltx',
      minSharpnessGain: 1.25,
      maxAutoRetries: 2,
    },
  },
  {
    id: 'long_video_fast_skip',
    title: 'Long-Video Fast Skip',
    badge: '10×–20× Scout',
    summary: 'Aggressive lossless GOP copy on clean spans + TeaCache 0.20 + gap-bridge 18.',
    patch: {
      teaCacheEnabled: true,
      teaCacheThreshold: 0.2,
      gapBridgeFrames: 18,
      contextPaddingFrames: 12,
      codec: 'hevc',
    },
  },
  {
    id: 'max_quality_two_stage',
    title: 'Max Quality 2-Stage',
    badge: 'LTX + SeedVR2',
    summary: 'Guided Re-Anchor LTX-2.5 followed by SeedVR2-3B micro-texture polish & higher bitrate.',
    patch: {
      rescueMode: 'max_photorealism_two_stage',
      ltxStrength: 1.15,
      qualityMode: 'higher',
      maxAutoRetries: 3,
      tailReflectPadFrames: 8,
    },
  },
  {
    id: 'rtx3060_6gb_safe',
    title: 'RTX 3060 6 GB Safe',
    badge: '6 GB VRAM Cap',
    summary: 'INT8/NF4 block streaming offload · 1080p cap · 85% VRAM limit · low-RAM safe.',
    patch: {
      quantization: 'int8',
      limitTo1080p: true,
      gpuMemoryCapPercent: 85,
      ramCapGb: 12,
      windowFrames: 64,
      overlapFrames: 8,
    },
  },
  {
    id: 'open_jasna_long_scene',
    title: 'Open-Jasna 121-Frame',
    badge: 'Long Temporal',
    summary: '121-frame temporal window with 17-frame overlap for continuous long takes.',
    patch: {
      generativeModel: 'open-jasna-ltx',
      windowFrames: 121,
      overlapFrames: 17,
      tailReflectPadFrames: 8,
    },
  },
]

type SettingsCategory = 'detection' | 'engine' | 'verify' | 'export'

export function AdvancedSettingsStudio() {
  const [config, setConfig] = useState<AdvancedStudioConfig>(DEFAULT_ADVANCED_CONFIG)
  const [section, setSection] = useState<SettingsCategory>('detection')
  const [profileName, setProfileName] = useState('')
  const [savedProfiles, setSavedProfiles] = useState<Array<{ name: string; config: AdvancedStudioConfig }>>([])

  const applyPreset = useCallback((preset: PresetCard) => {
    setConfig((prev) => ({ ...prev, ...preset.patch, presetId: preset.id }))
  }, [])

  const update = useCallback(<K extends keyof AdvancedStudioConfig>(key: K, value: AdvancedStudioConfig[K]) => {
    setConfig((prev) => ({ ...prev, [key]: value, presetId: 'custom' }))
  }, [])

  const handleSaveProfile = useCallback(() => {
    const trimmed = profileName.trim()
    if (!trimmed) return
    setSavedProfiles((prev) => [
      ...prev.filter((p) => p.name !== trimmed),
      { name: trimmed, config },
    ])
    setProfileName('')
  }, [config, profileName])

  return (
    <div className="nle-advanced-studio">
      {/* 1-Click Categorized Presets Strip */}
      <div className="nle-presets-header">
        <div>
          <p className="nle-eyebrow">1-Click Hardware & Restoration Profiles</p>
          <h3>Categorized Presets & Custom Profiles</h3>
        </div>
        <div className="nle-inline-form">
          <input
            type="text"
            value={profileName}
            onChange={(e) => setProfileName(e.target.value)}
            placeholder="Save custom profile name…"
            aria-label="Custom profile name"
          />
          <button type="button" className="nle-chip-btn nle-chip-btn-primary" onClick={handleSaveProfile}>
            Save Profile
          </button>
        </div>
      </div>

      {savedProfiles.length > 0 ? (
        <div className="nle-saved-profiles">
          {savedProfiles.map((prof) => (
            <div key={prof.name} className="nle-saved-profile-chip">
              <button type="button" onClick={() => setConfig(prof.config)}>
                Load: {prof.name}
              </button>
              <button
                type="button"
                aria-label={`Delete ${prof.name}`}
                onClick={() => setSavedProfiles((prev) => prev.filter((p) => p.name !== prof.name))}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      ) : null}

      <div className="nle-preset-grid">
        {PRESET_CARDS.map((preset) => (
          <FxSurface3D
            key={preset.id}
            accent={config.presetId === preset.id ? 'cyan' : 'violet'}
            intensity="medium"
            className={`nle-preset-card${config.presetId === preset.id ? ' nle-preset-card-active' : ''}`}
            onClick={() => applyPreset(preset)}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                applyPreset(preset)
              }
            }}
          >
            <div className="nle-preset-top">
              <strong>{preset.title}</strong>
              <span className="nle-license-badge">{preset.badge}</span>
            </div>
            <p className="nle-muted-text">{preset.summary}</p>
          </FxSurface3D>
        ))}
      </div>

      {/* Categorized Advanced Settings Studio */}
      <FxSurface3D accent="cyan" intensity="subtle" className="nle-settings-shell">
        <div className="nle-category-bar" role="tablist" aria-label="Advanced settings categories">
          {(
            [
              ['detection', '1. Detection & Continuity'],
              ['engine', '2. Generative Engine & Rescue'],
              ['verify', '3. Verification Gate'],
              ['export', '4. Export & Hardware Caps'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`nle-chip-btn${section === id ? ' nle-chip-btn-active' : ''}`}
              onClick={() => setSection(id)}
            >
              {label}
            </button>
          ))}
        </div>

        {section === 'detection' ? (
          <div className="nle-settings-grid">
            <label className="nle-field">
              <span>Block-Mosaic Detector</span>
              <select
                value={config.detectorModel}
                onChange={(e) => update('detectorModel', e.target.value as 'rfdetr-seg-medium')}
              >
                <option value="rfdetr-seg-medium">RF-DETR Seg Medium v2 (TensorRT / CUDA)</option>
              </select>
            </label>
            <label className="nle-field">
              <span>Mosaic Sensitivity</span>
              <select
                value={config.mosaicSensitivity}
                onChange={(e) => update('mosaicSensitivity', e.target.value as 'normal' | 'high')}
              >
                <option value="normal">Normal (Balanced)</option>
                <option value="high">High (Catch faint / fine grids)</option>
              </select>
            </label>
            <label className="nle-field">
              <span>Prior-Demosaic Blur Sensitivity</span>
              <select
                value={config.priorDemosaicSensitivity}
                onChange={(e) => update('priorDemosaicSensitivity', e.target.value as 'normal' | 'high')}
              >
                <option value="normal">Normal</option>
                <option value="high">High (Aggressive blur rescue)</option>
              </select>
            </label>
            <label className="nle-field">
              <span>Minimum Mosaic Area: <strong>{config.minAreaPercent}%</strong> (Nirmal default 2%)</span>
              <input
                type="range"
                min={0}
                max={25}
                step={0.5}
                value={config.minAreaPercent}
                onChange={(e) => update('minAreaPercent', Number(e.target.value))}
              />
            </label>
            <label className="nle-field">
              <span>Gap-Bridge Frames: <strong>{config.gapBridgeFrames}</strong></span>
              <input
                type="range"
                min={0}
                max={48}
                step={1}
                value={config.gapBridgeFrames}
                onChange={(e) => update('gapBridgeFrames', Number(e.target.value))}
              />
            </label>
            <label className="nle-field">
              <span>Span Context Padding: <strong>±{config.contextPaddingFrames} frames</strong></span>
              <input
                type="range"
                min={0}
                max={32}
                step={1}
                value={config.contextPaddingFrames}
                onChange={(e) => update('contextPaddingFrames', Number(e.target.value))}
              />
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.respectHardCuts}
                onChange={(e) => update('respectHardCuts', e.target.checked)}
              />
              <span>Respect Hard Scene Cuts (clamp spans at cuts)</span>
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.protectFaces}
                onChange={(e) => update('protectFaces', e.target.checked)}
              />
              <span>Face-Protection Guard</span>
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.restoreEvenIfUncensored}
                onChange={(e) => update('restoreEvenIfUncensored', e.target.checked)}
              />
              <span>Restore even if video looks uncensored</span>
            </label>
          </div>
        ) : null}

        {section === 'engine' ? (
          <div className="nle-settings-grid">
            <label className="nle-field">
              <span>Generative Restoration Model</span>
              <select
                value={config.generativeModel}
                onChange={(e) => update('generativeModel', e.target.value as AdvancedStudioConfig['generativeModel'])}
              >
                <option value="kiyo-ltx-v1.2">kiyo-ltx-v1.2 (Default LTX-2.5 22B)</option>
                <option value="open-jasna-ltx">open-jasna-ltx (PH-SR 121-Frame)</option>
                <option value="seedvr2-3b">SeedVR2-3B (One-Step Diffusion Rescue)</option>
                <option value="flashvsr-plus">FlashVSR+ (Windows SDPA Generic)</option>
                <option value="ltx-2.5-ic-loras">Official Lightricks LTX-2.5 IC-LoRAs</option>
                <option value="kiyo-v4">kiyo-v4 (BasicVSR++ Fast TensorRT)</option>
              </select>
            </label>
            <label className="nle-field">
              <span>Already-Demosaiced Rescue Mode</span>
              <select
                value={config.rescueMode}
                onChange={(e) => update('rescueMode', e.target.value as AdvancedStudioConfig['rescueMode'])}
              >
                <option value="guided_reanchor_ltx">Auto-Guided Re-Anchor + LTX Synthesis (Default)</option>
                <option value="direct_diffusion_refine">Direct Diffusion Refine (SeedVR2 / IC-LoRA)</option>
                <option value="max_photorealism_two_stage">Max-Photorealism 2-Stage (LTX → SeedVR2 Polish)</option>
              </select>
            </label>
            <label className="nle-field">
              <span>LTX Restoration Strength: <strong>{config.ltxStrength.toFixed(2)}</strong></span>
              <input
                type="range"
                min={0.5}
                max={1.4}
                step={0.05}
                value={config.ltxStrength}
                onChange={(e) => update('ltxStrength', Number(e.target.value))}
              />
            </label>
            <label className="nle-field">
              <span>Quantization Profile</span>
              <select
                value={config.quantization}
                onChange={(e) => update('quantization', e.target.value as AdvancedStudioConfig['quantization'])}
              >
                <option value="auto">Auto (FP8 on RTX 4070 / INT8 on RTX 3060)</option>
                <option value="fp8">FP8 (float8_e4m3fn — Ada sm_89)</option>
                <option value="int8">INT8 Block-Streaming Offload (6 GB safe)</option>
                <option value="nf4">NF4 Ultra-Low VRAM</option>
              </select>
            </label>
            <label className="nle-field">
              <span>Temporal Window / Overlap: <strong>{config.windowFrames} / {config.overlapFrames} frames</strong></span>
              <input
                type="range"
                min={32}
                max={121}
                step={1}
                value={config.windowFrames}
                onChange={(e) => update('windowFrames', Number(e.target.value))}
              />
            </label>
            <label className="nle-field">
              <span>Tail-Frame Reflect Padding: <strong>{config.tailReflectPadFrames} frames</strong></span>
              <input
                type="range"
                min={0}
                max={16}
                step={1}
                value={config.tailReflectPadFrames}
                onChange={(e) => update('tailReflectPadFrames', Number(e.target.value))}
              />
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.teaCacheEnabled}
                onChange={(e) => update('teaCacheEnabled', e.target.checked)}
              />
              <span>TeaCache Acceleration (1.8×–2.5× faster LTX)</span>
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.fullFrameTiled}
                onChange={(e) => update('fullFrameTiled', e.target.checked)}
              />
              <span>Optional Tiled Full-Frame Mode (--full-frame)</span>
            </label>
          </div>
        ) : null}

        {section === 'verify' ? (
          <div className="nle-settings-grid">
            <label className="nle-field">
              <span>Residual Block Fail Threshold: <strong>{config.residualThreshold.toFixed(2)}</strong></span>
              <input
                type="range"
                min={0.05}
                max={0.6}
                step={0.05}
                value={config.residualThreshold}
                onChange={(e) => update('residualThreshold', Number(e.target.value))}
              />
            </label>
            <label className="nle-field">
              <span>Min Sharpness Gain Ratio: <strong>{config.minSharpnessGain.toFixed(2)}×</strong></span>
              <input
                type="range"
                min={1.0}
                max={2.0}
                step={0.05}
                value={config.minSharpnessGain}
                onChange={(e) => update('minSharpnessGain', Number(e.target.value))}
              />
            </label>
            <label className="nle-field">
              <span>Max Auto-Escalation Retries: <strong>{config.maxAutoRetries}</strong></span>
              <input
                type="range"
                min={0}
                max={3}
                step={1}
                value={config.maxAutoRetries}
                onChange={(e) => update('maxAutoRetries', Number(e.target.value))}
              />
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.temporalSeamCheck}
                onChange={(e) => update('temporalSeamCheck', e.target.checked)}
              />
              <span>Temporal Optical-Flow Flicker & Seam Continuity Gate</span>
            </label>
          </div>
        ) : null}

        {section === 'export' ? (
          <div className="nle-settings-grid">
            <label className="nle-field">
              <span>Video Codec (NVENC / Stream-Copy)</span>
              <select value={config.codec} onChange={(e) => update('codec', e.target.value as 'h264' | 'hevc' | 'av1')}>
                <option value="h264">H.264 (Maximum Compatibility)</option>
                <option value="hevc">HEVC / H.265 (High Efficiency)</option>
                <option value="av1">AV1 (RTX 40-Series Ada NVENC)</option>
              </select>
            </label>
            <label className="nle-field">
              <span>Encoding Quality</span>
              <select
                value={config.qualityMode}
                onChange={(e) => update('qualityMode', e.target.value as 'same_as_source' | 'higher')}
              >
                <option value="same_as_source">Same as source (Matched bitrate & color)</option>
                <option value="higher">Higher archival quality</option>
              </select>
            </label>
            <label className="nle-field">
              <span>GPU Memory Cap: <strong>{config.gpuMemoryCapPercent}%</strong> (Driver-safe ≤90%)</span>
              <input
                type="range"
                min={50}
                max={90}
                step={5}
                value={config.gpuMemoryCapPercent}
                onChange={(e) => update('gpuMemoryCapPercent', Number(e.target.value))}
              />
            </label>
            <label className="nle-field">
              <span>System RAM Cap: <strong>{config.ramCapGb} GB</strong> (Leaves ≥6 GB free)</span>
              <input
                type="range"
                min={8}
                max={64}
                step={2}
                value={config.ramCapGb}
                onChange={(e) => update('ramCapGb', Number(e.target.value))}
              />
            </label>
            <label className="nle-field">
              <span>Post-Job Power Action</span>
              <select
                value={config.postJobAction}
                onChange={(e) => update('postJobAction', e.target.value as 'none' | 'sleep' | 'shutdown')}
              >
                <option value="none">Do nothing when done</option>
                <option value="sleep">Sleep PC when queue finishes</option>
                <option value="shutdown">Shut down PC when queue finishes</option>
              </select>
            </label>
            <label className="nle-field">
              <span>Smart Non-C: Temp Folder</span>
              <input
                type="text"
                value={config.tempFolder}
                onChange={(e) => update('tempFolder', e.target.value)}
              />
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.limitTo1080p}
                onChange={(e) => update('limitTo1080p', e.target.checked)}
              />
              <span>Limit to 1080p (RTX 3060 6 GB friendly)</span>
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.keepHighFps}
                onChange={(e) => update('keepHighFps', e.target.checked)}
              />
              <span>Keep &gt;30 fps full frame rate</span>
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.vrVideo}
                onChange={(e) => update('vrVideo', e.target.checked)}
              />
              <span>VR Video Stereo Mode</span>
            </label>
            <label className="nle-toggle-tile">
              <input
                type="checkbox"
                checked={config.exportPatchFile}
                onChange={(e) => update('exportPatchFile', e.target.checked)}
              />
              <span>Export Optional Restored Patch File</span>
            </label>
          </div>
        ) : null}
      </FxSurface3D>
    </div>
  )
}
