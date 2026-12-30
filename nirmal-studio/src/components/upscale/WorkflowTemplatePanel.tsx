import { useEffect, useState } from 'react'
import type { RestorationSettingsSubset } from '../../lib/upscaleApiV2'
import { createDefaultSubtitleWorkflowSettings } from './types'
import type { OutputSettings, SubtitleWorkflowSettings, UpscaleMode, UpscaleSettings } from './types'
import {
  NIR013_PINNED_CHECKPOINT,
  describeWorkflowTemplate,
  isValidSubtitleCheckpoint,
  isValidSubtitleDevice,
  modeNeedsRestoration,
} from './subtitleWorkflow'
import './upscale.css'

const STORAGE_KEY = 'nirmal.workflow-templates.v1'
const MODES: readonly UpscaleMode[] = [
  'restore_only',
  'upscale_only',
  'restore_then_upscale',
  'subtitle_only',
  'restore_only_and_subtitle',
  'upscale_only_and_subtitle',
  'restore_then_upscale_and_subtitle',
]
const CONTAINERS: readonly OutputSettings['container'][] = ['auto', 'mp4', 'mkv']
const CODECS: readonly OutputSettings['codec'][] = ['h264', 'hevc', 'av1']
const QUALITIES: readonly OutputSettings['quality'][] = ['same_as_source', 'higher']
const OVERWRITE: readonly OutputSettings['overwrite'][] = ['reject', 'replace']

export type WorkflowTemplate = {
  id: string
  name: string
  saved_at: string
  mode: UpscaleMode
  upscale: UpscaleSettings
  subtitle: SubtitleWorkflowSettings
  output: OutputSettings
  restorationSettings?: RestorationSettingsSubset
}

type WorkflowTemplateApplyPayload = Pick<WorkflowTemplate, 'mode' | 'upscale' | 'subtitle' | 'output'> & {
  restorationSettings?: RestorationSettingsSubset
}

type WorkflowTemplatePanelProps = {
  mode: UpscaleMode
  upscale: UpscaleSettings
  subtitle: SubtitleWorkflowSettings
  output: OutputSettings
  restorationSettings?: RestorationSettingsSubset
  onApply: (template: WorkflowTemplateApplyPayload) => void
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function cloneTemplateValue<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T
}

export type StoredWorkflowTemplatesResult = {
  templates: WorkflowTemplate[]
  droppedCount: number
  droppedLegacyCheckpoints: string[]
}

export function parseWorkflowTemplate(value: unknown): WorkflowTemplate | null {
  if (!isRecord(value) || !isRecord(value.upscale) || !isRecord(value.output)) return null
  if (typeof value.id !== 'string' || value.id.length === 0 || value.id.length > 128) return null
  if (typeof value.name !== 'string' || value.name.trim().length === 0 || value.name.length > 64) return null
  if (typeof value.saved_at !== 'string' || !Number.isFinite(Date.parse(value.saved_at))) return null
  if (!MODES.includes(value.mode as UpscaleMode)) return null

  const upscale = value.upscale
  const output = value.output
  const rawSubtitle = value.subtitle
  let subtitle: SubtitleWorkflowSettings
  if (rawSubtitle === undefined) {
    subtitle = createDefaultSubtitleWorkflowSettings()
  } else if (
    isRecord(rawSubtitle)
    && isValidSubtitleCheckpoint(rawSubtitle.checkpoint)
    && isValidSubtitleDevice(rawSubtitle.device)
    && (rawSubtitle.source_language === undefined || rawSubtitle.source_language === 'auto')
    && (rawSubtitle.output_language === undefined || rawSubtitle.output_language === 'en')
    && (rawSubtitle.skip_if_subtitles_exist === undefined || typeof rawSubtitle.skip_if_subtitles_exist === 'boolean')
  ) {
    subtitle = {
      source_language: 'auto',
      output_language: 'en',
      skip_if_subtitles_exist: rawSubtitle.skip_if_subtitles_exist ?? true,
      checkpoint: rawSubtitle.checkpoint,
      device: rawSubtitle.device,
    }
  } else {
    return null
  }
  if (
    !['fast', 'temporal', 'generative'].includes(String(upscale.family))
    || !['fast', 'balanced', 'detail'].includes(String(upscale.quality_preset))
    || typeof upscale.model_id !== 'string'
    || !['factor', 'target'].includes(String((upscale.scale as Record<string, unknown> | null)?.kind))
    || !['preserve_aspect', 'crop', 'pad'].includes(String(upscale.target_policy))
    || !['native', 'off', 'flow_confidence'].includes(String(upscale.temporal_stability))
    || !['conservative', 'balanced', 'high'].includes(String(upscale.detail_synthesis))
    || !['auto', 'explicit'].includes(String(upscale.device_policy))
    || !Array.isArray(upscale.device_ids)
    || upscale.device_ids.some((id) => typeof id !== 'string')
    || !isRecord(upscale.segmentation)
    || !['auto', 'true', 'false'].includes(String(upscale.segmentation.enabled))
    || !Number.isInteger(upscale.segmentation.target_part_duration_seconds)
    || !Number.isInteger(upscale.segmentation.hard_cut_snap_tolerance_seconds)
    || typeof upscale.segmentation.keep_parts !== 'boolean'
  ) return null
  if (
    typeof output.output_root !== 'string'
    || (output.temp_root !== null && typeof output.temp_root !== 'string')
    || !CONTAINERS.includes(output.container as OutputSettings['container'])
    || !CODECS.includes(output.codec as OutputSettings['codec'])
    || !QUALITIES.includes(output.quality as OutputSettings['quality'])
    || !OVERWRITE.includes(output.overwrite as OutputSettings['overwrite'])
    || output.color_policy !== 'sdr_bt709_only'
  ) return null

  const scale = upscale.scale as Record<string, unknown>
  if (scale.kind === 'factor' && ![1.5, 2, 4].includes(Number(scale.value))) return null
  if (scale.kind === 'target' && (!Number.isInteger(scale.width) || !Number.isInteger(scale.height))) return null

  let restorationSettings: RestorationSettingsSubset | undefined
  if (value.restorationSettings !== undefined) {
    const rawRestoration = value.restorationSettings
    if (
      !isRecord(rawRestoration)
      || typeof rawRestoration.model_id !== 'string'
      || rawRestoration.model_id.trim().length === 0
      || !['normal', 'high'].includes(String(rawRestoration.sensitivity))
      || !['auto_guided', 'direct_diffusion', 'two_stage'].includes(String(rawRestoration.rescue_mode))
    ) return null
    restorationSettings = cloneTemplateValue(rawRestoration) as unknown as RestorationSettingsSubset
  }

  return {
    id: value.id,
    name: value.name.trim(),
    saved_at: value.saved_at,
    mode: value.mode as UpscaleMode,
    upscale: cloneTemplateValue(upscale) as unknown as UpscaleSettings,
    subtitle: cloneTemplateValue(subtitle),
    output: cloneTemplateValue(output) as unknown as OutputSettings,
    ...(restorationSettings !== undefined ? { restorationSettings } : {}),
  }
}

export function parseStoredWorkflowTemplates(raw: string | null): StoredWorkflowTemplatesResult {
  if (raw === null) {
    return { templates: [], droppedCount: 0, droppedLegacyCheckpoints: [] }
  }
  try {
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) {
      return { templates: [], droppedCount: 0, droppedLegacyCheckpoints: [] }
    }
    const templates: WorkflowTemplate[] = []
    const droppedLegacyCheckpoints = new Set<string>()
    let droppedCount = 0
    for (const entry of parsed) {
      const template = parseWorkflowTemplate(entry)
      if (template !== null) {
        templates.push(template)
        continue
      }
      droppedCount += 1
      if (isRecord(entry) && isRecord(entry.subtitle)) {
        const checkpoint = entry.subtitle.checkpoint
        if (typeof checkpoint === 'string' && checkpoint.length > 0 && !isValidSubtitleCheckpoint(checkpoint)) {
          droppedLegacyCheckpoints.add(checkpoint)
        }
      }
    }
    return {
      templates,
      droppedCount,
      droppedLegacyCheckpoints: [...droppedLegacyCheckpoints],
    }
  } catch {
    return { templates: [], droppedCount: 0, droppedLegacyCheckpoints: [] }
  }
}

export function formatDroppedTemplatesNotice(result: StoredWorkflowTemplatesResult): string {
  if (result.droppedCount <= 0) return ''
  const subject = result.droppedCount === 1
    ? '1 saved template was ignored because it no longer matches'
    : `${result.droppedCount} saved templates were ignored because they no longer match`
  const checkpointNote = result.droppedLegacyCheckpoints.length > 0
    ? ` (unsupported legacy checkpoint${result.droppedLegacyCheckpoints.length === 1 ? '' : 's'}: ${result.droppedLegacyCheckpoints.join(', ')}; only ${NIR013_PINNED_CHECKPOINT} is supported)`
    : ''
  return `${subject} the current schema${checkpointNote}.`
}

function readTemplates(): StoredWorkflowTemplatesResult {
  try {
    return parseStoredWorkflowTemplates(window.localStorage.getItem(STORAGE_KEY))
  } catch {
    return { templates: [], droppedCount: 0, droppedLegacyCheckpoints: [] }
  }
}

function persistTemplates(templates: WorkflowTemplate[]): boolean {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(templates))
    return true
  } catch {
    return false
  }
}

function describeTemplate(template: WorkflowTemplate): string {
  const base = describeWorkflowTemplate(template)
  if (template.restorationSettings && modeNeedsRestoration(template.mode)) {
    const { model_id, sensitivity, rescue_mode } = template.restorationSettings
    return `${base} · demosaic ${model_id} (${sensitivity}, ${rescue_mode})`
  }
  return base
}

export function WorkflowTemplatePanel({
  mode,
  upscale,
  subtitle,
  output,
  restorationSettings,
  onApply,
}: WorkflowTemplatePanelProps) {
  const [templates, setTemplates] = useState<WorkflowTemplate[]>([])
  const [name, setName] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    const result = readTemplates()
    setTemplates(result.templates)
    const droppedNotice = formatDroppedTemplatesNotice(result)
    if (droppedNotice) {
      setNotice(droppedNotice)
    }
  }, [])

  const save = () => {
    const cleanName = name.trim()
    if (!cleanName || cleanName.length > 64) {
      setNotice('Enter a template name from 1 to 64 characters.')
      return
    }
    if (templates.some((template) => template.name.toLocaleLowerCase() === cleanName.toLocaleLowerCase())) {
      setNotice('A template with that name already exists. Delete it first, or choose another name.')
      return
    }
    const template: WorkflowTemplate = {
      id: `workflow-${Date.now().toString(36)}`,
      name: cleanName,
      saved_at: new Date().toISOString(),
      mode,
      upscale: cloneTemplateValue(upscale),
      subtitle: cloneTemplateValue(subtitle),
      output: cloneTemplateValue(output),
      ...(restorationSettings !== undefined
        ? { restorationSettings: cloneTemplateValue(restorationSettings) }
        : {}),
    }
    const next = [template, ...templates]
    if (!persistTemplates(next)) {
      setNotice('Could not save the template in this Studio profile.')
      return
    }
    setTemplates(next)
    setName('')
    setNotice(`Saved “${cleanName}” on this device.`)
  }

  const remove = (template: WorkflowTemplate) => {
    const next = templates.filter((item) => item.id !== template.id)
    if (!persistTemplates(next)) {
      setNotice('Could not remove the template from this Studio profile.')
      return
    }
    setTemplates(next)
    setNotice(`Deleted “${template.name}”.`)
  }

  return (
    <section className="nirmal-upscale-panel nirmal-workflow-templates" aria-labelledby="nirmal-workflow-templates-title">
      <header className="nirmal-upscale-panel-head">
        <div>
          <p className="nirmal-upscale-eyebrow">REUSABLE WORKFLOWS</p>
          <h2 id="nirmal-workflow-templates-title">Pipeline templates</h2>
        </div>
        <span className="nirmal-upscale-protocol">Local to this device</span>
      </header>
      <div className="nirmal-workflow-template-save">
        <label className="nirmal-upscale-field" htmlFor="nirmal-workflow-template-name">
          <span>Template name</span>
          <input
            id="nirmal-workflow-template-name"
            value={name}
            maxLength={64}
            onChange={(event) => setName(event.currentTarget.value)}
            placeholder="For example: 2× MKV batch"
          />
        </label>
        <button className="nirmal-upscale-button" type="button" onClick={save} disabled={!name.trim()}>
          Save current workflow
        </button>
      </div>
      <p className="nirmal-upscale-hint">Saves mode, restoration/demosaic model, model/upscale settings, subtitle policy/checkpoint/device, and output/mux choices. Source files are never saved in a template.</p>
      {templates.length === 0 ? (
        <p className="nirmal-upscale-muted">No local templates yet.</p>
      ) : (
        <ul className="nirmal-workflow-template-list">
          {templates.map((template) => (
            <li key={template.id}>
              <div>
                <strong>{template.name}</strong>
                <small>{describeTemplate(template)}</small>
              </div>
              <div className="nirmal-upscale-row-actions">
                <button className="nirmal-upscale-button nirmal-upscale-button-small" type="button" onClick={() => {
                  onApply({
                    mode: template.mode,
                    upscale: cloneTemplateValue(template.upscale),
                    subtitle: cloneTemplateValue(template.subtitle),
                    output: cloneTemplateValue(template.output),
                    ...(template.restorationSettings !== undefined
                      ? { restorationSettings: cloneTemplateValue(template.restorationSettings) }
                      : {}),
                  })
                  setNotice(`Loaded “${template.name}”. Check the execution plan before submitting.`)
                }}>Load</button>
                <button className="nirmal-upscale-button nirmal-upscale-button-small nirmal-upscale-button-danger" type="button" onClick={() => remove(template)}>Delete</button>
              </div>
            </li>
          ))}
        </ul>
      )}
      {notice && <p className="nirmal-upscale-template-notice" role="status">{notice}</p>}
    </section>
  )
}
