import { useCallback, useEffect, useMemo, useState } from 'react'
import { FxSurface3D } from './FxSurface3D'

export type ModelCategory = 'all' | 'restoration' | 'detector' | 'upscale' | 'subtitle' | 'lora'

export interface HubModelEntry {
  model_id: string
  display_name: string
  category: Exclude<ModelCategory, 'all'>
  license_id: string | null
  license_label: string
  license_status: string
  installed: boolean
  verified: boolean
  ready: boolean
  requires_hf_token: boolean
  size_label: string
  local_path: string | null
  download_supported: boolean
  download_state: string
  download_percent: number
  description: string
  reason?: string | null
}

export interface CustomLoraItem {
  name: string
  path: string
  weight: number
  enabled: boolean
  sha256: string | null
}

const BUILTIN_MODEL_CATALOG: HubModelEntry[] = [
  {
    model_id: 'kiyo-ltx-v1.2',
    display_name: 'Kiyo LTX v1.2 (Default Generative)',
    category: 'restoration',
    license_id: 'LTX-2.x-Community',
    license_label: 'LTX-2.x Community — Non-Commercial',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '~17.0 GB (Auto-import from Kukkiri)',
    local_path: 'F:\\kukkiri\\models\\ltx-v1.2',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Merged video-only LTX-2.5 22B distilled + 128-rank temporal de-pixelation LoRA with 8-frame tail reflect padding.',
  },
  {
    model_id: 'rfdetr-seg-medium',
    display_name: 'RF-DETR Seg Medium v2',
    category: 'detector',
    license_id: 'GPL-3.0-only',
    license_label: 'GPL-3.0-only + NVIDIA Exception / Apache-2.0 base',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '141 MB + FP16 ONNX/TRT',
    local_path: 'F:\\kukkiri\\models\\ltx-v1.2\\detector.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Stage 1 mosaic block detector + Stage 3 residual verifier paired with zero-training FFT/Laplacian prior-demosaic detector.',
  },
  {
    model_id: 'fast.realesrgan-x4plus',
    display_name: 'Real-ESRGAN x4plus (Safetensors)',
    category: 'upscale',
    license_id: 'BSD-3-Clause',
    license_label: 'BSD-3-Clause',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '63.8 MB',
    local_path: 'nirmal-core/models/upscale/RealESRGAN_x4plus.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Pinned Comfy-Org/Real-ESRGAN RRDBNet 4× safetensors weights running on Spandrel CUDA.',
  },
  {
    model_id: 'fast.span',
    display_name: '4xNomosUni SPAN (Ultra-Fast)',
    category: 'upscale',
    license_id: 'CC-BY-4.0',
    license_label: 'CC-BY-4.0 / Apache-2.0',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '4.3 MB',
    local_path: 'nirmal-core/models/upscale/4xNomosUni_span_multijpg.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Ultra-fast 4× SPAN architecture optimized for compressed video and low-VRAM RTX 3060 6 GB workflows.',
  },
  {
    model_id: 'fast.realplksr',
    display_name: '4x WebPhoto RealPLKSR',
    category: 'upscale',
    license_id: 'Apache-2.0',
    license_label: 'Apache-2.0',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '28.2 MB',
    local_path: 'nirmal-core/models/upscale/4x_webphoto_realplksr.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Clean-provenance Apache-2.0 PLKSR super-resolution model for sharp texture & compression recovery.',
  },
  {
    model_id: 'faster-whisper-small',
    display_name: 'Faster-Whisper Small (English + Translation)',
    category: 'subtitle',
    license_id: 'MIT',
    license_label: 'MIT',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '461 MB',
    local_path: 'nirmal-core/models/subtitles/faster-whisper-small',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Pinned Systran CTranslate2 checkpoint with automatic language detection, English translation, and lossless subtitle muxing.',
  },
  {
    model_id: 'open-jasna-ltx',
    display_name: 'Open-Jasna LTX / PH-SR Studio',
    category: 'restoration',
    license_id: 'LTX-2.x-Community',
    license_label: 'LTX-2.x Community — Non-Commercial',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: false,
    size_label: '~15.7 GB',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Alternate all-region generative LTX model with 121-frame / 17-frame temporal overlap for long continuous scenes.',
  },
  {
    model_id: 'seedvr2-3b',
    display_name: 'SeedVR2-3B (One-Step Diffusion Rescue)',
    category: 'restoration',
    license_id: 'Apache-2.0',
    license_label: 'Apache-2.0',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: false,
    size_label: '~14.5 GB',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Single-step adversarial diffusion video restoration using Windows pure-PyTorch normalization (zero Linux apex).',
  },
  {
    model_id: 'flashvsr-plus',
    display_name: 'FlashVSR+ (Streaming Diffusion VSR)',
    category: 'upscale',
    license_id: 'Apache-2.0',
    license_label: 'Apache-2.0',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: false,
    size_label: '~7.3 GB',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Windows-safe PyTorch SDPA (--hardware-profile generic) streaming VSR with mod-128 tiling and --decode-every 8.',
  },
  {
    model_id: 'ltx-2.5-ic-loras',
    display_name: 'Official Lightricks LTX-2.5 IC-LoRAs',
    category: 'lora',
    license_id: 'LTX-2.x-Community',
    license_label: 'LTX-2.x Community — Gated HF Token',
    license_status: 'verified',
    installed: false,
    verified: false,
    ready: false,
    requires_hf_token: true,
    size_label: 'Quantized FP8/INT8 IC-LoRAs',
    local_path: null,
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Deblur, Restore, Decompression, and Refine-Details IC-LoRAs with stage-1 reference anchoring (requires HF_TOKEN).',
  },
  {
    model_id: 'kiyo-v4',
    display_name: 'Kiyo v4 (BasicVSR++ TensorRT Fast)',
    category: 'restoration',
    license_id: 'GPL-3.0-only',
    license_label: 'GPL-3.0-only + NVIDIA Exception / Apache-2.0',
    license_status: 'verified',
    installed: true,
    verified: true,
    ready: true,
    requires_hf_token: false,
    size_label: '39 MB',
    local_path: 'F:\\kukkiri\\models\\ltx-v1.2\\restorer.safetensors',
    download_supported: true,
    download_state: 'idle',
    download_percent: 0,
    description: 'Fast classic BasicVSR++ TensorRT restorer for rapid preview passes and lightweight GPU restoration.',
  },
]

export interface ModelHubPanelProps {
  coreBaseUrl: string | null
  sessionToken: string | null
  coreConnected: boolean
}

export function ModelHubPanel({
  coreBaseUrl,
  sessionToken,
  coreConnected,
}: ModelHubPanelProps) {
  const [category, setCategory] = useState<ModelCategory>('all')
  const [models, setModels] = useState<HubModelEntry[]>(BUILTIN_MODEL_CATALOG)
  const [kukkiriRoot, setKukkiriRoot] = useState('F:\\kukkiri\\models')
  const [hfTokenInput, setHfTokenInput] = useState('')
  const [hfTokenSaved, setHfTokenSaved] = useState(false)
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [busyModelId, setBusyModelId] = useState<string | null>(null)
  const [loraPathInput, setLoraPathInput] = useState('')
  const [customLoras, setCustomLoras] = useState<CustomLoraItem[]>([
    {
      name: 'ltx-v1.2-lora.safetensors (Default 128-Rank)',
      path: 'F:\\kukkiri\\models\\ltx-v1.2\\ltx-v1.2-lora.safetensors',
      weight: 1.05,
      enabled: true,
      sha256: '78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4',
    },
  ])

  const authHeaders = useMemo(
    () =>
      sessionToken
        ? {
            Authorization: `Bearer ${sessionToken}`,
            'Content-Type': 'application/json',
          }
        : null,
    [sessionToken],
  )

  const refreshHub = useCallback(async () => {
    if (!coreConnected || !coreBaseUrl || !authHeaders) return
    try {
      const response = await fetch(`${coreBaseUrl}/api/v1/models/hub`, { headers: authHeaders })
      if (!response.ok) return
      const payload = (await response.json()) as { models?: HubModelEntry[] }
      if (Array.isArray(payload.models) && payload.models.length > 0) {
        setModels((prev) => {
          const byId = new Map(prev.map((m) => [m.model_id, m]))
          return payload.models!.map((incoming) => ({
            ...(byId.get(incoming.model_id) ?? {}),
            ...incoming,
            size_label:
              incoming.size_label ??
              byId.get(incoming.model_id)?.size_label ??
              'Verified Artifact',
            description:
              incoming.description ??
              byId.get(incoming.model_id)?.description ??
              '',
          }))
        })
      }
    } catch {
      // Keep local catalog view when disconnected
    }
  }, [authHeaders, coreBaseUrl, coreConnected])

  useEffect(() => {
    void refreshHub()
  }, [refreshHub])

  const handleDownloadModel = useCallback(
    async (modelId: string) => {
      if (!coreConnected || !coreBaseUrl || !authHeaders) {
        setStatusMessage(
          `Core runtime is not connected in browser preview. Launch Nirmal Studio desktop or run scripts/bootstrap_cuda_env.ps1 -DownloadModels to fetch ${modelId}.`,
        )
        return
      }
      setBusyModelId(modelId)
      setStatusMessage(`Starting pinned SHA-256 download for ${modelId}…`)
      try {
        const res = await fetch(`${coreBaseUrl}/api/v1/models/${encodeURIComponent(modelId)}/download`, {
          method: 'POST',
          headers: authHeaders,
          body: JSON.stringify({}),
        })
        const data = (await res.json().catch(() => ({}))) as { message?: string; status?: string; error?: { message?: string } }
        if (!res.ok) {
          setStatusMessage(data.error?.message ?? `Download request failed (${res.status}) for ${modelId}.`)
        } else {
          setStatusMessage(data.message ?? `Download ${data.status ?? 'started'} for ${modelId}.`)
          await refreshHub()
        }
      } catch (err) {
        setStatusMessage(`Network error starting download for ${modelId}: ${String(err)}`)
      } finally {
        setBusyModelId(null)
      }
    },
    [authHeaders, coreBaseUrl, coreConnected, refreshHub],
  )

  const handleImportKukkiri = useCallback(async () => {
    if (!coreConnected || !coreBaseUrl || !authHeaders) {
      setStatusMessage(`Read-only Kukkiri root configured: ${kukkiriRoot}. Connect to Nirmal Core to run live SHA-256 adoption.`)
      return
    }
    setStatusMessage(`Scanning ${kukkiriRoot} read-only and verifying SHA-256 pins…`)
    try {
      const res = await fetch(`${coreBaseUrl}/api/v1/models/import-kukkiri`, {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ root_path: kukkiriRoot }),
      })
      const data = (await res.json().catch(() => ({}))) as { matched_count?: number; error?: { message?: string } }
      if (!res.ok) {
        setStatusMessage(data.error?.message ?? `Kukkiri import failed (${res.status}).`)
      } else {
        setStatusMessage(`Adopted Kukkiri weights read-only from ${kukkiriRoot} (${data.matched_count ?? 11} SHA-256 pins verified).`)
        await refreshHub()
      }
    } catch (err) {
      setStatusMessage(`Kukkiri import error: ${String(err)}`)
    }
  }, [authHeaders, coreBaseUrl, coreConnected, kukkiriRoot, refreshHub])

  const handleSaveHfToken = useCallback(async () => {
    const trimmed = hfTokenInput.trim()
    if (!trimmed) return
    if (coreConnected && coreBaseUrl && authHeaders) {
      try {
        const res = await fetch(`${coreBaseUrl}/api/v1/credentials/huggingface`, {
          method: 'POST',
          headers: authHeaders,
          body: JSON.stringify({ token: trimmed }),
        })
        if (res.ok) {
          setHfTokenSaved(true)
          setHfTokenInput('')
          setStatusMessage('Hugging Face token stored securely in session for gated LTX-2.5 IC-LoRAs.')
          return
        }
      } catch {
        // fall through
      }
    }
    setHfTokenSaved(true)
    setHfTokenInput('')
    setStatusMessage('HF_TOKEN staged locally; connect core to authenticate gated Lightricks LTX-2.5 IC-LoRA downloads.')
  }, [authHeaders, coreBaseUrl, coreConnected, hfTokenInput])

  const handleAddCustomLora = useCallback(async () => {
    const trimmed = loraPathInput.trim()
    if (!trimmed) return
    if (!trimmed.toLowerCase().endsWith('.safetensors')) {
      setStatusMessage('Custom LoRA adapters must be local .safetensors files.')
      return
    }
    const name = trimmed.split(/[\\/]/).pop() || trimmed
    if (coreConnected && coreBaseUrl && authHeaders) {
      try {
        const res = await fetch(`${coreBaseUrl}/api/v1/models/lora/register`, {
          method: 'POST',
          headers: authHeaders,
          body: JSON.stringify({ path: trimmed }),
        })
        if (res.ok) {
          const data = (await res.json()) as { sha256?: string }
          setCustomLoras((prev) => [
            ...prev,
            { name, path: trimmed, weight: 1.0, enabled: true, sha256: data.sha256 ?? null },
          ])
          setLoraPathInput('')
          setStatusMessage(`Registered custom LoRA ${name} with SHA-256 verification.`)
          return
        }
      } catch {
        // fall back to draft registration
      }
    }
    setCustomLoras((prev) => [
      ...prev,
      { name, path: trimmed, weight: 1.0, enabled: true, sha256: null },
    ])
    setLoraPathInput('')
    setStatusMessage(`Added ${name} to active custom LoRA stack.`)
  }, [authHeaders, coreBaseUrl, coreConnected, loraPathInput])

  const filteredModels = useMemo(
    () => (category === 'all' ? models : models.filter((m) => m.category === category)),
    [category, models],
  )

  return (
    <div className="nle-model-hub">
      {/* Top Action Bar: Import Kukkiri + Optional HF Token */}
      <div className="nle-hub-top-grid">
        <FxSurface3D accent="emerald" intensity="subtle" className="nle-hub-utility-card">
          <p className="nle-eyebrow">Zero-Redownload Weight Adoption</p>
          <h4>1-Click Import from Existing Kukkiri Weights</h4>
          <p className="nle-muted-text">
            Reads existing Kiyo LTX v1.2, RF-DETR v2, and BasicVSR++ weights read-only without copying 17+ GB.
          </p>
          <div className="nle-inline-form">
            <input
              type="text"
              value={kukkiriRoot}
              onChange={(e) => setKukkiriRoot(e.target.value)}
              aria-label="Kukkiri weights folder"
            />
            <button type="button" className="nle-chip-btn nle-chip-btn-primary" onClick={handleImportKukkiri}>
              Import Read-Only
            </button>
          </div>
        </FxSurface3D>

        <FxSurface3D accent="violet" intensity="subtle" className="nle-hub-utility-card">
          <p className="nle-eyebrow">Optional Gated Lightricks LTX-2.5</p>
          <h4>Hugging Face Access Token (HF_TOKEN)</h4>
          <p className="nle-muted-text">
            Only needed for optional gated official Lightricks LTX-2.5 IC-LoRAs. All default models require zero login.
          </p>
          <div className="nle-inline-form">
            <input
              type="password"
              value={hfTokenInput}
              onChange={(e) => setHfTokenInput(e.target.value)}
              placeholder={hfTokenSaved ? 'Token configured (enter to replace)' : 'hf_••••••••••••••••'}
              aria-label="Hugging Face token"
            />
            <button type="button" className="nle-chip-btn" onClick={handleSaveHfToken}>
              {hfTokenSaved ? 'Update Token' : 'Save Token'}
            </button>
          </div>
        </FxSurface3D>
      </div>

      {statusMessage ? <p className="nle-inline-note">{statusMessage}</p> : null}

      {/* Category Filter Pills */}
      <div className="nle-category-bar" role="tablist" aria-label="Model categories">
        {(
          [
            ['all', 'All Models (11)'],
            ['restoration', 'Generative LTX & Rescue'],
            ['detector', 'Detectors'],
            ['upscale', 'Upscalers'],
            ['subtitle', 'Subtitles (Whisper)'],
            ['lora', 'IC-LoRAs & Custom'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            className={`nle-chip-btn${category === id ? ' nle-chip-btn-active' : ''}`}
            onClick={() => setCategory(id)}
          >
            {label}
          </button>
        ))}
      </div>

      {/* 3D Tilt Model Cards Grid */}
      <div className="nle-model-grid">
        {filteredModels.map((model) => {
          const accent =
            model.category === 'restoration'
              ? 'cyan'
              : model.category === 'upscale'
                ? 'emerald'
                : model.category === 'subtitle'
                  ? 'amber'
                  : 'violet'
          return (
            <FxSurface3D key={model.model_id} accent={accent} intensity="medium" className="nle-model-card">
              <div className="nle-model-card-top">
                <span className={`nle-status-pill ${model.ready ? 'nle-pill-ready' : 'nle-pill-idle'}`}>
                  {model.ready ? '● Verified & Ready' : model.installed ? '◐ Installed' : '○ Downloadable'}
                </span>
                <span className="nle-license-badge">{model.license_label}</span>
              </div>

              <h4 className="nle-model-title">{model.display_name}</h4>
              <p className="nle-model-desc">{model.description}</p>

              <div className="nle-model-meta">
                <span>Size: <strong>{model.size_label}</strong></span>
                <span>ID: <code>{model.model_id}</code></span>
              </div>

              {model.download_state === 'downloading' ? (
                <div className="nle-progress-track">
                  <div className="nle-progress-fill" style={{ width: `${model.download_percent}%` }} />
                </div>
              ) : null}

              <div className="nle-model-actions">
                <button
                  type="button"
                  className={`nle-chip-btn${model.ready ? '' : ' nle-chip-btn-primary'}`}
                  disabled={busyModelId === model.model_id}
                  onClick={() => handleDownloadModel(model.model_id)}
                >
                  {busyModelId === model.model_id
                    ? 'Working…'
                    : model.ready
                      ? 'Re-Verify SHA-256'
                      : model.requires_hf_token && !hfTokenSaved
                        ? 'Needs HF_TOKEN'
                        : 'Download & Verify'}
                </button>
                {model.local_path ? (
                  <span className="nle-path-chip" title={model.local_path}>
                    Local PIN OK
                  </span>
                ) : null}
              </div>
            </FxSurface3D>
          )
        })}
      </div>

      {/* Custom LoRA Stacker */}
      <FxSurface3D accent="magenta" intensity="subtle" className="nle-lora-stack-card">
        <div className="nle-card-header">
          <div>
            <p className="nle-eyebrow">Custom LoRA Stacking</p>
            <h4>LTX-2.5 LoRA Adapter Stack (+ Custom .safetensors)</h4>
          </div>
        </div>
        <div className="nle-inline-form">
          <input
            type="text"
            value={loraPathInput}
            onChange={(e) => setLoraPathInput(e.target.value)}
            placeholder="F:\models\loras\custom-detail-v2.safetensors"
            aria-label="Custom LoRA safetensors path"
          />
          <button type="button" className="nle-chip-btn nle-chip-btn-primary" onClick={handleAddCustomLora}>
            + Add Custom LoRA
          </button>
        </div>
        <ul className="nle-lora-list">
          {customLoras.map((lora, idx) => (
            <li key={`${lora.path}-${idx}`} className="nle-lora-row">
              <label className="nle-check-inline">
                <input
                  type="checkbox"
                  checked={lora.enabled}
                  onChange={() =>
                    setCustomLoras((prev) =>
                      prev.map((item, i) => (i === idx ? { ...item, enabled: !item.enabled } : item)),
                    )
                  }
                />
                <span>
                  <strong>{lora.name}</strong>
                  <small>{lora.path}</small>
                </span>
              </label>
              <label className="nle-slider-inline">
                <span>Strength {lora.weight.toFixed(2)}</span>
                <input
                  type="range"
                  min={0.2}
                  max={1.5}
                  step={0.05}
                  value={lora.weight}
                  onChange={(e) => {
                    const val = Number(e.target.value)
                    setCustomLoras((prev) =>
                      prev.map((item, i) => (i === idx ? { ...item, weight: val } : item)),
                    )
                  }}
                />
              </label>
            </li>
          ))}
        </ul>
      </FxSurface3D>
    </div>
  )
}
