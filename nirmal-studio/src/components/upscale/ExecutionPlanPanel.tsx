import type { OutputSettings, SubtitleWorkflowSettings, UpscaleMode, UpscaleSettings } from './types'
import {
  describeSubtitleContainerBehavior,
  isSubtitleMode,
  isUnsupportedRestoreUpscaleMode,
  modeNeedsRestoration,
  modeNeedsUpscale,
  type CapabilitiesProbe,
} from './subtitleWorkflow'
import './upscale.css'

type ExecutionPlanPanelProps = {
  mode: UpscaleMode
  upscale: UpscaleSettings
  subtitle?: SubtitleWorkflowSettings
  output: OutputSettings
  sourceCount: number
  recursive: boolean
  capabilities: CapabilitiesProbe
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
  if (stage === 'scan' || stage === 'restore' || stage === 'verify') return modeNeedsRestoration(mode)
  if (stage === 'upscale') return modeNeedsUpscale(mode)
  return mode !== 'subtitle_only'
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

export function ExecutionPlanPanel({ mode, upscale, subtitle, output, sourceCount, recursive, capabilities }: ExecutionPlanPanelProps) {
  const encoderCandidates = capabilities.state === 'loaded'
    ? capabilities.value.media_tools.ffmpeg_features.video_encoders.filter((name) => encoderMatches(output.codec, name))
    : []
  const mediaTools = capabilities.state === 'loaded' ? capabilities.value.media_tools : null
  const includesSubtitles = isSubtitleMode(mode)

  if (mode === 'subtitle_only') {
    const sourceLang = subtitle?.source_language && subtitle.source_language !== 'auto'
      ? subtitle.source_language
      : 'Auto-detect'
    const taskLabel = subtitle?.task === 'transcribe'
      ? 'Transcribe source language'
      : subtitle?.task === 'translate'
        ? 'Translate to English (en)'
        : 'Auto → English (en)'
    const checkpointLabel = subtitle?.checkpoint ?? 'faster-whisper-small'
    const deviceLabel = subtitle?.device ?? 'auto'
    const vadLabel = subtitle?.vad_filter ? 'VAD on' : 'VAD off'
    const sidecarLabel = subtitle?.sidecar_srt ? 'sidecar .srt enabled' : 'muxed subtitles only'
    const subtitleReady = capabilities.state === 'loaded'
      ? (capabilities.value.subtitle_ready ?? capabilities.value.pipeline.components.subtitles?.ready ?? null)
      : null
    const badgeLabel = subtitleReady === true
      ? 'Subtitle engine ready'
      : subtitleReady === false
        ? 'Subtitle engine unavailable'
        : 'Checking subtitle readiness'
    return (
      <section className="nirmal-upscale-panel nirmal-execution-plan" aria-labelledby="nirmal-execution-plan-title">
        <header className="nirmal-upscale-panel-head">
          <div>
            <p className="nirmal-upscale-eyebrow">PREFLIGHT PLAN</p>
            <h2 id="nirmal-execution-plan-title">Subtitle execution plan</h2>
          </div>
          <span className="nirmal-upscale-protocol">{badgeLabel}</span>
        </header>
        <div className="nirmal-execution-plan-body">
          <div className="nirmal-execution-summary-grid">
            <div><span>Inputs</span><strong>{sourceCount} selected</strong><small>{recursive ? 'Folder expansion requested' : 'Folders are not expanded recursively'}</small></div>
            <div><span>Model &amp; device</span><strong>{checkpointLabel}</strong><small>Device: {deviceLabel} · {vadLabel} · {sidecarLabel}</small></div>
            <div><span>Language &amp; task</span><strong>{sourceLang} · {taskLabel}</strong><small>Sent in <code>request.subtitle</code> to the local Faster-Whisper engine</small></div>
            <div><span>Output container</span><strong>{output.container.toUpperCase()}</strong><small>{describeSubtitleContainerBehavior(output.container)}</small></div>
          </div>
          <p className="nirmal-upscale-muted">
            Existing subtitle policy: {subtitle?.skip_if_subtitles_exist === false ? 'regenerate requested (unsupported by backend)' : 'skip/preserve existing subtitle streams'}. Runs offline without requiring video restoration or upscaling workers.
          </p>
        </div>
      </section>
    )
  }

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
          <div><span>Workflow</span><strong>{mode.replaceAll('_', ' ')}</strong><small>{modeNeedsUpscale(mode) ? `Profile: ${upscale.model_id === 'auto' ? 'automatic selection requested' : upscale.model_id}` : modeNeedsRestoration(mode) ? 'Restoration profile' : 'No upscale model requested'}</small></div>
          <div><span>Upscale</span><strong>{modeNeedsUpscale(mode) ? formatScale(upscale) : 'Not requested'}</strong><small>{modeNeedsUpscale(mode) ? `${upscale.quality_preset} · ${upscale.family} engine family` : 'No upscale stage in this mode'}</small></div>
          <div><span>Output</span><strong>{output.container.toUpperCase()} · {output.codec.toUpperCase()}</strong><small>{output.quality.replaceAll('_', ' ')}</small></div>
        </div>
        {includesSubtitles && (
          <p className="nirmal-upscale-muted">
            Subtitle settings (sent in <code>request.subtitle</code>): checkpoint <code>{subtitle?.checkpoint ?? 'faster-whisper-small'}</code> ({subtitle?.device ?? 'auto'}), source language {subtitle?.source_language && subtitle.source_language !== 'auto' ? subtitle.source_language : 'auto-detect'}, task {subtitle?.task ?? 'auto'}, VAD {subtitle?.vad_filter ? 'enabled' : 'disabled'}, sidecar SRT {subtitle?.sidecar_srt ? 'enabled' : 'disabled'}. Existing subtitles: {subtitle?.skip_if_subtitles_exist === false ? 'no-skip override requested (unsupported by backend)' : 'skip/preserve existing subtitle streams'}. {describeSubtitleContainerBehavior(output.container)}
          </p>
        )}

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
          {output.splice_mode && (
            <small>Splice mode: {output.splice_mode.replaceAll('_', ' ')}</small>
          )}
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
              {(() => {
                const { pipeline } = capabilities.value
                const blockingSet = new Set(pipeline.blocking_components)
                const componentNames = [...new Set([...pipeline.blocking_components, ...Object.keys(pipeline.components)])]
                return (
                  <>
                    {isUnsupportedRestoreUpscaleMode(mode) && (
                      <p className="nirmal-upscale-error-detail">
                        Mode <code>{mode}</code> is unavailable until a v2 executor implements combined restoration and upscaling.
                      </p>
                    )}
                    <p>
                      {pipeline.available
                        ? 'The core reports a processing pipeline available.'
                        : (
                          <>
                            The core reports processing unavailable
                            {pipeline.reason_code ? <> (<code>{pipeline.reason_code}</code>)</> : null}
                            {pipeline.reason ? `: ${pipeline.reason}` : '.'}
                          </>
                        )}
                    </p>
                    {pipeline.blocking_components.length > 0 && (
                      <p className="nirmal-upscale-muted">
                        Blocking components: {pipeline.blocking_components.join(', ')}
                      </p>
                    )}
                    {componentNames.length > 0 && (
                      <ul className="nirmal-execution-components" aria-label="Pipeline component readiness">
                        {componentNames.map((name) => {
                          const component = pipeline.components[name]
                          const isBlocking = blockingSet.has(name) || !component || !component.ready
                          if (!component) {
                            return (
                              <li key={name} className="nirmal-execution-component nirmal-execution-component-blocked">
                                <span className="nirmal-execution-component-head">
                                  <strong>{name}</strong>
                                  <span className="nirmal-execution-component-badge">blocked</span>
                                </span>
                                <small>Reported as blocking; component details were not provided by capabilities.</small>
                              </li>
                            )
                          }
                          return (
                            <li
                              key={name}
                              className={`nirmal-execution-component ${isBlocking ? 'nirmal-execution-component-blocked' : 'nirmal-execution-component-ready'}`}
                            >
                              <span className="nirmal-execution-component-head">
                                <strong>{name}</strong>
                                <span className="nirmal-execution-component-badge">{isBlocking ? 'blocked' : 'ready'}</span>
                                {component.reason_code && <code>{component.reason_code}</code>}
                              </span>
                              <small>
                                implemented: {component.implemented ? 'yes' : 'no'}
                                {' · '}v2 bound: {component.v2_bound ? 'yes' : 'no'}
                                {' · '}ready: {component.ready ? 'yes' : 'no'}
                              </small>
                              {component.reason && <small>{component.reason}</small>}
                            </li>
                          )
                        })}
                      </ul>
                    )}
                  </>
                )
              })()}
            </>
          )}
        </div>
      </div>
    </section>
  )
}
