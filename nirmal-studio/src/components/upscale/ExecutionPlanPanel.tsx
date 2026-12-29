import type { CapabilitiesV2Response } from '../../lib/upscaleApiV2'
import type { OutputSettings, UpscaleMode, UpscaleSettings } from './types'
import './upscale.css'

type CapabilityProbe =
  | { state: 'pending' }
  | { state: 'loaded'; value: CapabilitiesV2Response }
  | { state: 'failed'; message: string }

type ExecutionPlanPanelProps = {
  mode: UpscaleMode
  upscale: UpscaleSettings
  output: OutputSettings
  sourceCount: number
  recursive: boolean
  capabilities: CapabilityProbe
}

const STAGES: readonly { id: 'scan' | 'restore' | 'verify' | 'upscale' | 'assemble' | 'output_verify'; label: string }[] = [
  { id: 'scan', label: 'Scan and probe' },
  { id: 'restore', label: 'Restore mosaics / blurred regions' },
  { id: 'verify', label: 'Verify restored spans' },
  { id: 'upscale', label: 'Upscale' },
  { id: 'assemble', label: 'Mux and assemble' },
  { id: 'output_verify', label: 'Verify final output' },
]

function stageRuns(mode: UpscaleMode, stage: (typeof STAGES)[number]['id']): boolean {
  if (mode === 'upscale_only') return stage === 'upscale' || stage === 'assemble' || stage === 'output_verify'
  if (mode === 'restore_only') return stage === 'scan' || stage === 'restore' || stage === 'verify' || stage === 'assemble' || stage === 'output_verify'
  return true
}

function encoderMatches(codec: OutputSettings['codec'], encoder: string): boolean {
  const name = encoder.toLowerCase()
  if (codec === 'h264') return name.includes('264')
  if (codec === 'hevc') return name.includes('265') || name.includes('hevc')
  return name.includes('av1')
}

function formatScale(settings: UpscaleSettings): string {
  return settings.scale.kind === 'factor'
    ? `${settings.scale.value}×`
    : `${settings.scale.width} × ${settings.scale.height}`
}

export function ExecutionPlanPanel({ mode, upscale, output, sourceCount, recursive, capabilities }: ExecutionPlanPanelProps) {
  const encoderCandidates = capabilities.state === 'loaded'
    ? capabilities.value.media_tools.ffmpeg_features.video_encoders.filter((name) => encoderMatches(output.codec, name))
    : []
  const mediaTools = capabilities.state === 'loaded' ? capabilities.value.media_tools : null

  return (
    <section className="nirmal-upscale-panel nirmal-execution-plan" aria-labelledby="nirmal-execution-plan-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">PREFLIGHT PLAN</p>
          <h2 id="nirmal-execution-plan-title">Proposed execution plan</h2>
        </div>
        <span className="nirmal-upscale-protocol">Draft · recheck before run</span>
      </header>
      <div className="nirmal-execution-plan-body">
        <div className="nirmal-execution-summary-grid">
          <div><span>Inputs</span><strong>{sourceCount} selected</strong><small>{recursive ? 'Folder expansion requested' : 'Folders are not expanded recursively'}</small></div>
          <div><span>Workflow</span><strong>{mode.replaceAll('_', ' ')}</strong><small>Profile: {upscale.model_id === 'auto' ? 'automatic selection requested' : upscale.model_id}</small></div>
          <div><span>Upscale</span><strong>{formatScale(upscale)}</strong><small>{upscale.quality_preset} · {upscale.family} engine family</small></div>
          <div><span>Output</span><strong>{output.container.toUpperCase()} · {output.codec.toUpperCase()}</strong><small>{output.quality.replaceAll('_', ' ')}</small></div>
        </div>

        <ol className="nirmal-execution-stage-plan" aria-label="Planned processing stages">
          {STAGES.map((stage, index) => {
            const active = stageRuns(mode, stage.id)
            return (
              <li key={stage.id} className={active ? 'nirmal-execution-stage-active' : 'nirmal-execution-stage-skipped'}>
                <span className="nirmal-execution-stage-index">{index + 1}</span>
                <span><strong>{stage.label}</strong><small>{active ? 'Planned' : `Skipped for ${mode.replaceAll('_', ' ')}`}</small></span>
              </li>
            )
          })}
        </ol>

        <div className="nirmal-execution-segmentation">
          <strong>Part plan</strong>
          <span>
            {upscale.segmentation.enabled === 'false'
              ? 'One continuous output part requested.'
              : `Target part duration: ${upscale.segmentation.target_part_duration_seconds}s; boundary may snap to a hard cut within ${upscale.segmentation.hard_cut_snap_tolerance_seconds}s.`}
          </span>
          <small>Actual part count and cut positions require source probing and are not known for this draft.</small>
        </div>

        <div className="nirmal-execution-capabilities" aria-live="polite">
          <strong>Detected media and encoder capabilities</strong>
          {capabilities.state === 'pending' ? (
            <p>Checking the local core capability endpoint…</p>
          ) : capabilities.state === 'failed' ? (
            <p className="nirmal-upscale-error-detail">Capability probe unavailable: {capabilities.message}</p>
          ) : (
            <>
              <p>
                FFmpeg: {mediaTools!.ffmpeg.available ? mediaTools!.ffmpeg.version ?? 'present; version unavailable' : 'not available'}
                {' · '}FFprobe: {mediaTools!.ffprobe.available ? mediaTools!.ffprobe.version ?? 'present; version unavailable' : 'not available'}
              </p>
              <p>
                {encoderCandidates.length > 0
                  ? `FFmpeg lists ${encoderCandidates.join(', ')} for ${output.codec.toUpperCase()}. This is a tool capability observation, not a verified Nirmal encode path.`
                  : `No matching ${output.codec.toUpperCase()} encoder was listed by the FFmpeg probe.`}
              </p>
              <p>
                {capabilities.value.pipeline.available
                  ? 'The core reports a processing pipeline available.'
                  : `The core reports processing unavailable${capabilities.value.pipeline.reason ? `: ${capabilities.value.pipeline.reason}` : '.'}`}
              </p>
            </>
          )}
        </div>
      </div>
    </section>
  )
}
