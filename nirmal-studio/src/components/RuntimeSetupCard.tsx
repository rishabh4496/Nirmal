import { useCallback, useEffect, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import {
  cancelStandaloneInstall,
  createBrowserPreviewBootstrapStatus,
  getStandaloneBootstrapStatus,
  installStandaloneComponent,
  listenBootstrapProgress,
  MANAGED_COMPONENTS_META,
  type BootstrapProgressEvent,
  type ComponentCheckStatus,
  type ComputeProfile,
  type ManagedComponentId,
  type StandaloneBootstrapStatus,
  type StandaloneComponentId,
} from '../lib/bootstrapClient'
import { pickOutputDirectory } from '../lib/upscalePicker'
import type { CapabilitiesProbe } from './upscale/subtitleWorkflow'

export interface RuntimeConfig {
  python_executable: string | null
  weights_roots: string[]
  ltx_worker_python: string | null
}

export interface RuntimeConfigSnapshot extends RuntimeConfig {
  active_python?: string | null
  active_weights_roots?: string[]
}

export interface SaveRuntimeConfigResponse {
  config: RuntimeConfigSnapshot
}

export type RuntimeReadiness = {
  kind: 'desktop-required' | 'base-mode' | 'connected'
  label: string
}

export const RUNTIME_COMPONENT_NAMES = [
  'scanner',
  'restore',
  'upscale',
  'verifier',
  'ltx_worker',
  'executor',
  'subtitles',
  'muxer',
  'scheduler',
] as const

export const EMPTY_RUNTIME_CONFIG: RuntimeConfig = {
  python_executable: null,
  weights_roots: [],
  ltx_worker_python: null,
}

const BASE_MODE_LABEL = 'Base Mode — Connect CUDA Python & Models to enable GPU processing'

function normalizeRuntimeSnapshot(raw: unknown): RuntimeConfigSnapshot {
  if (!raw || typeof raw !== 'object') return EMPTY_RUNTIME_CONFIG
  const obj = raw as Record<string, unknown>
  const nested = obj.config && typeof obj.config === 'object' ? (obj.config as Record<string, unknown>) : obj
  const roots = Array.isArray(nested.weights_roots)
    ? nested.weights_roots.filter((r): r is string => typeof r === 'string')
    : []
  const activeRoots = Array.isArray(obj.active_weights_roots)
    ? obj.active_weights_roots.filter((r): r is string => typeof r === 'string')
    : undefined
  return {
    python_executable: typeof nested.python_executable === 'string' ? nested.python_executable : null,
    weights_roots: roots,
    ltx_worker_python: typeof nested.ltx_worker_python === 'string' ? nested.ltx_worker_python : null,
    active_python: typeof obj.active_python_executable === 'string'
      ? obj.active_python_executable
      : typeof obj.active_python === 'string'
        ? obj.active_python
        : null,
    active_weights_roots: activeRoots,
  }
}

export async function getRuntimeConfig(): Promise<RuntimeConfigSnapshot> {
  if (!isTauri()) throw new Error('Runtime setup is available in the Nirmal Studio desktop app.')
  const raw = await invoke<unknown>('get_runtime_config')
  return normalizeRuntimeSnapshot(raw)
}

export async function saveRuntimeConfig(config: RuntimeConfig): Promise<SaveRuntimeConfigResponse> {
  if (!isTauri()) throw new Error('Runtime setup is available in the Nirmal Studio desktop app.')
  await invoke<unknown>('save_runtime_config', { config })
  const refreshed = await getRuntimeConfig()
  return { config: refreshed }
}

export async function resetRuntimeConfig(): Promise<void> {
  if (!isTauri()) throw new Error('Runtime setup is available in the Nirmal Studio desktop app.')
  await invoke<void>('reset_runtime_config')
}

export function getRuntimeReadiness(
  desktopApp: boolean,
  config: RuntimeConfigSnapshot | null,
  capabilities?: CapabilitiesProbe,
): RuntimeReadiness {
  if (!desktopApp) return { kind: 'desktop-required', label: 'Desktop App Required' }

  const configured = Boolean(config?.python_executable?.trim())
    && (config?.weights_roots.some((root) => root.trim()) ?? false)
  const componentsReady = capabilities?.state === 'loaded'
    && RUNTIME_COMPONENT_NAMES.every((name) => capabilities.value.pipeline.components[name]?.ready === true)
  const gpuReady = capabilities?.state === 'loaded'
    && capabilities.value.gpu_probe.available
    && capabilities.value.pipeline.available

  if (configured && componentsReady && gpuReady) {
    return { kind: 'connected', label: 'GPU Engine Connected' }
  }
  return { kind: 'base-mode', label: BASE_MODE_LABEL }
}

function errorDetail(error: unknown): string {
  if (error instanceof Error) return error.stack || error.message
  try {
    return JSON.stringify(error) ?? String(error)
  } catch {
    return String(error)
  }
}

function safePath(value: string | null | undefined): string {
  return value?.trim() || 'Not configured'
}

function componentState(capabilities: CapabilitiesProbe | undefined, name: string): {
  label: string
  detail: string
  ready: boolean | null
} {
  if (!capabilities || capabilities.state === 'pending') {
    return { label: 'Waiting for probe', detail: 'No live component result has been reported.', ready: null }
  }
  if (capabilities.state === 'failed') {
    return { label: 'Probe unavailable', detail: capabilities.message, ready: null }
  }
  const component = capabilities.value.pipeline.components[name]
  if (!component) {
    return { label: 'Not reported', detail: 'This component was not included in the capabilities response.', ready: null }
  }
  const detail = [component.reason_code, component.reason].filter(Boolean).join(' — ')
  return {
    label: component.ready ? 'Ready' : 'Not ready',
    detail: detail || `Implemented: ${component.implemented ? 'yes' : 'no'}; API v2 bound: ${component.v2_bound ? 'yes' : 'no'}.`,
    ready: component.ready,
  }
}

const styles = `
.runtime-setup-card {
  --rt-bg-panel: var(--nrm-bg-panel, #202428);
  --rt-bg-raised: var(--nrm-bg-raised, #292E33);
  --rt-bg-matte: var(--nrm-bg-matte, #101214);
  --rt-text: var(--nrm-text-primary, #F2F4F6);
  --rt-muted: var(--nrm-text-muted, #A8B0B8);
  --rt-line: var(--nrm-border, #3B4249);
  --rt-line-strong: var(--nrm-border-strong, #515B64);
  --rt-accent: var(--nrm-accent, #79BFFF);
  --rt-on-accent: var(--nrm-on-accent, #101214);
  --rt-success: var(--nrm-success, #56C596);
  --rt-warning: var(--nrm-warning, #E6B45E);
  --rt-danger: var(--nrm-danger, #F47D7D);
  --rt-radius-sm: var(--nrm-radius-sm, 4px);
  --rt-radius-md: var(--nrm-radius-md, 6px);
  --rt-radius-lg: var(--nrm-radius-lg, 8px);
  --rt-mono: var(--nrm-font-mono, 'Cascadia Code', 'Cascadia Mono', ui-monospace, Consolas, monospace);
  --rt-success-bg: color-mix(in srgb, var(--rt-success) 13%, var(--rt-bg-panel));
  --rt-warning-bg: color-mix(in srgb, var(--rt-warning) 13%, var(--rt-bg-panel));
  --rt-danger-bg: color-mix(in srgb, var(--rt-danger) 13%, var(--rt-bg-panel));
  --rt-accent-bg: color-mix(in srgb, var(--rt-accent) 12%, var(--rt-bg-panel));
  display: grid;
  gap: 16px;
  padding: 20px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-lg);
  background: var(--rt-bg-panel);
  color: var(--rt-text);
  box-shadow: none;
}

html[data-nirmal-theme="slate"] .runtime-setup-card {
  --rt-bg-panel: var(--nrm-bg-panel, #1C232C);
  --rt-bg-raised: var(--nrm-bg-raised, #252E3A);
  --rt-bg-matte: var(--nrm-bg-matte, #0C1015);
  --rt-text: var(--nrm-text-primary, #EEF2F7);
  --rt-muted: var(--nrm-text-muted, #9CA8B7);
  --rt-line: var(--nrm-border, #364252);
  --rt-line-strong: var(--nrm-border-strong, #4A5A6E);
  --rt-accent: var(--nrm-accent, #82C4FF);
  --rt-on-accent: var(--nrm-on-accent, #0C1015);
  --rt-success: var(--nrm-success, #56C596);
  --rt-warning: var(--nrm-warning, #E6B45E);
  --rt-danger: var(--nrm-danger, #F47D7D);
}

html[data-nirmal-theme="paper"] .runtime-setup-card {
  --rt-bg-panel: var(--nrm-bg-panel, #FFFFFF);
  --rt-bg-raised: var(--nrm-bg-raised, #E9ECEF);
  --rt-bg-matte: var(--nrm-bg-matte, #101214);
  --rt-text: var(--nrm-text-primary, #1C2329);
  --rt-muted: var(--nrm-text-muted, #56616A);
  --rt-line: var(--nrm-border, #CBD2D8);
  --rt-line-strong: var(--nrm-border-strong, #9AA6B2);
  --rt-accent: var(--nrm-accent, #005FAE);
  --rt-on-accent: var(--nrm-on-accent, #FFFFFF);
  --rt-success: var(--nrm-success, #167346);
  --rt-warning: var(--nrm-warning, #835000);
  --rt-danger: var(--nrm-danger, #B42318);
}

html[data-nirmal-theme="high-contrast"] .runtime-setup-card {
  --rt-bg-panel: var(--nrm-bg-panel, #0B0D10);
  --rt-bg-raised: var(--nrm-bg-raised, #161A20);
  --rt-bg-matte: var(--nrm-bg-matte, #000000);
  --rt-text: var(--nrm-text-primary, #FFFFFF);
  --rt-muted: var(--nrm-text-muted, #D8E0E8);
  --rt-line: var(--nrm-border, #8CA0B5);
  --rt-line-strong: var(--nrm-border-strong, #FFFFFF);
  --rt-accent: var(--nrm-accent, #7CC4FF);
  --rt-on-accent: var(--nrm-on-accent, #000000);
  --rt-success: var(--nrm-success, #6EE7B7);
  --rt-warning: var(--nrm-warning, #FCD34D);
  --rt-danger: var(--nrm-danger, #FCA5A5);
}

.runtime-setup-card * {
  box-sizing: border-box;
}

.runtime-setup-card__head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
}

.runtime-setup-card__eyebrow {
  margin: 0 0 4px;
  color: var(--rt-muted);
  font-size: 0.75rem;
  font-weight: 600;
}

.runtime-setup-card h2 {
  margin: 0;
  color: var(--rt-text);
  font-size: 1.125rem;
  font-weight: 600;
  letter-spacing: -0.015em;
}

.runtime-setup-card__intro {
  margin: 6px 0 0;
  color: var(--rt-muted);
  font-size: 0.875rem;
  line-height: 1.5;
}

.runtime-setup-card__banner {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 12px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-md);
  background: var(--rt-bg-raised);
  color: var(--rt-text);
  font-size: 0.875rem;
  font-weight: 600;
  line-height: 1.4;
}

.runtime-setup-card__banner[data-state="connected"] {
  border-color: var(--rt-success);
  background: var(--rt-success-bg);
}

.runtime-setup-card__banner[data-state="base-mode"] {
  border-color: var(--rt-warning);
  background: var(--rt-warning-bg);
}

.runtime-setup-card__banner-icon {
  width: 16px;
  height: 16px;
  flex: none;
  color: var(--rt-muted);
}

.runtime-setup-card__banner[data-state="connected"] .runtime-setup-card__banner-icon {
  color: var(--rt-success);
}

.runtime-setup-card__banner[data-state="base-mode"] .runtime-setup-card__banner-icon {
  color: var(--rt-warning);
}

.runtime-setup-card__manager {
  display: grid;
  gap: 12px;
  padding: 14px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-md);
  background: var(--rt-bg-raised);
}

.runtime-setup-card__manager-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
}

.runtime-setup-card__manager-head h3 {
  margin: 0;
  color: var(--rt-text);
  font-size: 0.9375rem;
  font-weight: 600;
}

.runtime-setup-card__manager-head p {
  margin: 4px 0 0;
  color: var(--rt-muted);
  font-size: 0.8125rem;
  line-height: 1.45;
}

.runtime-setup-card__manager-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.runtime-setup-card__profile-field {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--rt-muted);
}

.runtime-setup-card select {
  height: 32px;
  padding: 0 10px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-sm);
  background: var(--rt-bg-panel);
  color: var(--rt-text);
  font: inherit;
  font-size: 0.8125rem;
  font-weight: 600;
}

.runtime-setup-card select:focus-visible {
  outline: none;
  box-shadow: var(--nrm-focus-ring, 0 0 0 2px var(--rt-bg-panel), 0 0 0 4px var(--rt-accent));
}

.runtime-setup-card select:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

.runtime-setup-card__install-all {
  border-color: var(--rt-accent);
  background: var(--rt-accent);
  color: var(--rt-on-accent);
}

.runtime-setup-card__install-all:hover:not(:disabled) {
  border-color: var(--rt-accent);
  background: color-mix(in srgb, var(--rt-accent) 88%, var(--rt-text));
}

.runtime-setup-card__cancel-btn {
  border-color: var(--rt-danger);
  background: var(--rt-danger-bg);
  color: var(--rt-danger);
}

.runtime-setup-card__progress {
  display: grid;
  gap: 6px;
  padding: 10px 12px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-sm);
  background: var(--rt-bg-panel);
}

.runtime-setup-card__progress[data-error="true"] {
  border-color: var(--rt-danger);
  background: var(--rt-danger-bg);
}

.runtime-setup-card__progress-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
}

.runtime-setup-card__progress-head strong {
  color: var(--rt-text);
  font-size: 0.8125rem;
}

.runtime-setup-card__progress-track {
  width: 100%;
  height: 6px;
  border-radius: 999px;
  background: var(--rt-bg-raised);
  border: 1px solid var(--rt-line);
  overflow: hidden;
}

.runtime-setup-card__progress-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--rt-accent);
  transition: width 160ms ease-out;
}

.runtime-setup-card__progress-fill[data-indeterminate="true"] {
  width: 38%;
  animation: rt-progress-slide 1.2s ease-in-out infinite;
}

@keyframes rt-progress-slide {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(300%); }
}

.runtime-setup-card__progress-note {
  margin: 0;
  color: var(--rt-muted);
  font-size: 0.75rem;
  line-height: 1.4;
}

.runtime-setup-card__progress-error {
  margin: 0;
  color: var(--rt-danger);
  font-size: 0.75rem;
  line-height: 1.4;
}

.runtime-setup-card__managed-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 15.5rem), 1fr));
  gap: 8px;
}

.runtime-setup-card__managed-card {
  display: grid;
  gap: 6px;
  padding: 10px 12px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-md);
  background: var(--rt-bg-panel);
  align-content: space-between;
}

.runtime-setup-card__managed-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
}

.runtime-setup-card__managed-title {
  display: grid;
  gap: 2px;
  min-width: 0;
}

.runtime-setup-card__managed-title strong {
  color: var(--rt-text);
  font-size: 0.8125rem;
  line-height: 1.3;
}

.runtime-setup-card__managed-title span {
  color: var(--rt-muted);
  font-size: 0.75rem;
  line-height: 1.35;
}

.runtime-setup-card__status-chip {
  flex: none;
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--rt-line);
  background: var(--rt-bg-raised);
  color: var(--rt-muted);
  font-size: 0.6875rem;
  font-weight: 600;
  white-space: nowrap;
}

.runtime-setup-card__status-chip[data-installed="true"] {
  border-color: color-mix(in srgb, var(--rt-success) 45%, transparent);
  background: var(--rt-success-bg);
  color: var(--rt-success);
}

.runtime-setup-card__status-chip[data-installed="false"] {
  border-color: color-mix(in srgb, var(--rt-warning) 45%, transparent);
  background: var(--rt-warning-bg);
  color: var(--rt-warning);
}

.runtime-setup-card__managed-meta {
  display: grid;
  gap: 2px;
  font-size: 0.75rem;
  color: var(--rt-muted);
  overflow-wrap: anywhere;
}

.runtime-setup-card__managed-meta code {
  font-family: var(--rt-mono);
  font-size: 0.7rem;
  color: var(--rt-text);
}

.runtime-setup-card__managed-actions {
  display: flex;
  justify-content: flex-end;
  padding-top: 2px;
}

.runtime-setup-card__managed-actions button {
  height: 28px;
  padding: 0 10px;
  font-size: 0.75rem;
}

.runtime-setup-card__form {
  display: grid;
  gap: 16px;
}

.runtime-setup-card__field {
  display: grid;
  gap: 6px;
  min-width: 0;
}

.runtime-setup-card__field label,
.runtime-setup-card__field-label {
  color: var(--rt-text);
  font-size: 0.8125rem;
  font-weight: 600;
}

.runtime-setup-card__field small {
  color: var(--rt-muted);
  font-size: 0.75rem;
  line-height: 1.45;
}

.runtime-setup-card__input-row {
  display: flex;
  gap: 8px;
}

.runtime-setup-card input {
  width: 100%;
  min-width: 0;
  height: 32px;
  padding: 0 10px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-sm);
  background: var(--rt-bg-raised);
  color: var(--rt-text);
  font-family: var(--rt-mono);
  font-size: 0.8125rem;
  font-variant-numeric: tabular-nums;
  transition: border-color 140ms ease-out;
}

.runtime-setup-card input::placeholder {
  color: var(--rt-muted);
  opacity: 0.85;
}

.runtime-setup-card input:hover:not(:disabled) {
  border-color: var(--rt-line-strong);
}

.runtime-setup-card input:focus-visible,
.runtime-setup-card button:focus-visible,
.runtime-setup-card summary:focus-visible {
  outline: none;
  box-shadow: var(--nrm-focus-ring, 0 0 0 2px var(--rt-bg-panel), 0 0 0 4px var(--rt-accent));
}

.runtime-setup-card button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  height: 32px;
  padding: 0 12px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-sm);
  background: var(--rt-bg-raised);
  color: var(--rt-text);
  font: inherit;
  font-size: 0.8125rem;
  font-weight: 600;
  cursor: pointer;
  transition: background-color 100ms ease-out, border-color 100ms ease-out;
}

.runtime-setup-card button svg {
  width: 14px;
  height: 14px;
  flex: none;
}

.runtime-setup-card button:hover:not(:disabled) {
  border-color: var(--rt-line-strong);
  background: var(--rt-accent-bg);
}

.runtime-setup-card button:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

.runtime-setup-card__browse {
  white-space: nowrap;
}

.runtime-setup-card__root-list {
  display: grid;
  gap: 8px;
}

.runtime-setup-card__add-root {
  justify-self: start;
}

.runtime-setup-card__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding-top: 4px;
}

.runtime-setup-card__actions .runtime-setup-card__primary {
  border-color: var(--rt-accent);
  background: var(--rt-accent);
  color: var(--rt-on-accent);
}

.runtime-setup-card__actions .runtime-setup-card__primary:hover:not(:disabled) {
  border-color: var(--rt-accent);
  background: color-mix(in srgb, var(--rt-accent) 88%, var(--rt-text));
}

.runtime-setup-card__message {
  margin: 0;
  padding: 10px 12px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-md);
  background: var(--rt-accent-bg);
  color: var(--rt-text);
  font-size: 0.8125rem;
  line-height: 1.45;
}

.runtime-setup-card__message[data-kind="error"] {
  border-color: var(--rt-danger);
  background: var(--rt-danger-bg);
  color: var(--rt-danger);
}

.runtime-setup-card__details {
  border-top: 1px solid var(--rt-line);
  padding-top: 12px;
}

.runtime-setup-card__details summary {
  color: var(--rt-text);
  font-size: 0.8125rem;
  font-weight: 600;
  cursor: pointer;
}

.runtime-setup-card__detail-content {
  display: grid;
  gap: 12px;
  padding-top: 12px;
}

.runtime-setup-card__engine-summary {
  display: grid;
  gap: 4px;
  color: var(--rt-muted);
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
}

.runtime-setup-card__engine-summary strong {
  color: var(--rt-text);
  font-size: 0.8125rem;
}

.runtime-setup-card__component-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 12.5rem), 1fr));
  gap: 8px;
}

.runtime-setup-card__component {
  display: grid;
  gap: 4px;
  padding: 10px 12px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-md);
  background: var(--rt-bg-raised);
}

.runtime-setup-card__component-head {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-size: 0.75rem;
}

.runtime-setup-card__component-state {
  color: var(--rt-muted);
  font-weight: 600;
}

.runtime-setup-card__component-state[data-ready="true"] {
  color: var(--rt-success);
}

.runtime-setup-card__component-state[data-ready="false"] {
  color: var(--rt-warning);
}

.runtime-setup-card__component small {
  overflow-wrap: anywhere;
  color: var(--rt-muted);
  font-size: 0.75rem;
  line-height: 1.4;
}

.runtime-setup-card__tool-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr));
  gap: 8px;
}

.runtime-setup-card__tool {
  display: grid;
  gap: 4px;
  padding: 10px 12px;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-md);
  background: var(--rt-bg-raised);
  font-size: 0.75rem;
}

.runtime-setup-card__tool strong {
  color: var(--rt-text);
  font-size: 0.8125rem;
}

.runtime-setup-card__tool span,
.runtime-setup-card__tool code {
  overflow-wrap: anywhere;
  color: var(--rt-muted);
}

.runtime-setup-card__tool code {
  font-family: var(--rt-mono);
  font-size: 0.75rem;
}

.runtime-setup-card__technical {
  margin: 0;
  padding: 10px 12px;
  overflow: auto;
  border: 1px solid var(--rt-line);
  border-radius: var(--rt-radius-md);
  background: var(--rt-bg-matte);
  color: #F2F4F6;
  font-family: var(--rt-mono);
  font-size: 0.75rem;
  line-height: 1.5;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

@media (max-width: 620px) {
  .runtime-setup-card__head {
    display: grid;
  }
  .runtime-setup-card__input-row {
    align-items: stretch;
  }
  .runtime-setup-card .runtime-setup-card__browse {
    padding-inline: 10px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .runtime-setup-card,
  .runtime-setup-card * {
    transition: none !important;
    animation: none !important;
  }
}

html[data-nirmal-motion="off"] .runtime-setup-card,
html[data-nirmal-motion="off"] .runtime-setup-card *,
html[data-nirmal-lite="on"] .runtime-setup-card,
html[data-nirmal-lite="on"] .runtime-setup-card *,
html[data-nirmal-gpu-saver="active"] .runtime-setup-card,
html[data-nirmal-gpu-saver="active"] .runtime-setup-card * {
  transition: none !important;
  animation: none !important;
  box-shadow: none !important;
}
`

export interface RuntimeSetupCardProps {
  capabilities?: CapabilitiesProbe
  onRuntimeChanged?: () => void
}

export function RuntimeSetupCard({ capabilities, onRuntimeChanged }: RuntimeSetupCardProps) {
  const desktopApp = isTauri()
  const [config, setConfig] = useState<RuntimeConfigSnapshot | null>(null)
  const [loading, setLoading] = useState(desktopApp)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [messageKind, setMessageKind] = useState<'info' | 'error'>('info')
  const [technicalError, setTechnicalError] = useState<string | null>(null)
  const [bootstrapStatus, setBootstrapStatus] = useState<StandaloneBootstrapStatus>(() =>
    createBrowserPreviewBootstrapStatus(),
  )
  const [bootstrapLoading, setBootstrapLoading] = useState(desktopApp)
  const [bootstrapBusy, setBootstrapBusy] = useState(false)
  const [computeProfile, setComputeProfile] = useState<ComputeProfile>('cuda')
  const [progressEvent, setProgressEvent] = useState<BootstrapProgressEvent | null>(null)
  const readiness = getRuntimeReadiness(desktopApp, config, capabilities)

  const refreshBootstrapStatus = useCallback(async () => {
    if (!desktopApp) return
    setBootstrapLoading(true)
    try {
      const status = await getStandaloneBootstrapStatus()
      setBootstrapStatus(status)
    } catch (error) {
      setMessage('Could not check standalone environment status.')
      setMessageKind('error')
      setTechnicalError(errorDetail(error))
    } finally {
      setBootstrapLoading(false)
    }
  }, [desktopApp])

  useEffect(() => {
    if (!desktopApp) return
    let current = true
    void getRuntimeConfig()
      .then((nextConfig) => {
        if (current) setConfig(nextConfig)
      })
      .catch((error: unknown) => {
        if (!current) return
        setMessage('Local setup could not be loaded. You can still enter the paths below.')
        setMessageKind('error')
        setTechnicalError(errorDetail(error))
      })
      .finally(() => {
        if (current) setLoading(false)
      })
    void getStandaloneBootstrapStatus()
      .then((status) => {
        if (current) setBootstrapStatus(status)
      })
      .catch((error: unknown) => {
        if (!current) return
        setTechnicalError(errorDetail(error))
      })
      .finally(() => {
        if (current) setBootstrapLoading(false)
      })

    let unlisten: (() => void) | null = null
    void listenBootstrapProgress((event) => {
      if (!current) return
      setProgressEvent(event)
      if (event.done) {
        setBootstrapBusy(false)
        void getStandaloneBootstrapStatus()
          .then((status) => {
            if (current) setBootstrapStatus(status)
          })
          .catch(() => undefined)
        if (!event.error) {
          setMessage(event.message || 'Standalone component installation completed.')
          setMessageKind('info')
          onRuntimeChanged?.()
        } else {
          setMessage(`Installation failed (${event.component}): ${event.error}`)
          setMessageKind('error')
          setTechnicalError(event.error)
        }
      }
    }).then((fn) => {
      if (!current) {
        fn()
      } else {
        unlisten = fn
      }
    })

    return () => {
      current = false
      unlisten?.()
    }
  }, [desktopApp, onRuntimeChanged])

  const startInstall = async (component: StandaloneComponentId) => {
    if (!desktopApp) return
    setBootstrapBusy(true)
    setMessage(null)
    setTechnicalError(null)
    setProgressEvent({
      component,
      stage: 'starting',
      percent: null,
      message: `Starting ${component === 'all' ? 'full standalone environment' : component} installation (${computeProfile.toUpperCase()})…`,
      done: false,
      error: null,
    })
    try {
      const nextStatus = await installStandaloneComponent(component, computeProfile)
      setBootstrapStatus(nextStatus)
      if (!nextStatus.installing) {
        setBootstrapBusy(false)
        onRuntimeChanged?.()
      }
    } catch (error) {
      setBootstrapBusy(false)
      setProgressEvent((current) =>
        current
          ? { ...current, done: true, error: errorDetail(error) }
          : null,
      )
      setMessage('Standalone installation could not be started.')
      setMessageKind('error')
      setTechnicalError(errorDetail(error))
    }
  }

  const cancelInstall = async () => {
    if (!desktopApp) return
    try {
      await cancelStandaloneInstall()
      setMessage('Cancelling active standalone installation…')
      setMessageKind('info')
    } catch (error) {
      setMessage('Could not cancel the active installation.')
      setMessageKind('error')
      setTechnicalError(errorDetail(error))
    }
  }

  const isInstalling = bootstrapBusy || bootstrapStatus.installing
  const statusById = new Map<ManagedComponentId, ComponentCheckStatus>(
    bootstrapStatus.components.map((item) => [item.id, item]),
  )
  const missingRequiredCount = MANAGED_COMPONENTS_META.filter(
    (meta) => !meta.optional && !statusById.get(meta.id)?.installed,
  ).length
  const missingAnyCount = MANAGED_COMPONENTS_META.filter(
    (meta) => !statusById.get(meta.id)?.installed,
  ).length

  const draft = config ?? EMPTY_RUNTIME_CONFIG
  const updateConfig = (patch: Partial<RuntimeConfig>) => {
    setConfig((current) => ({ ...(current ?? EMPTY_RUNTIME_CONFIG), ...patch }))
    setTechnicalError(null)
  }

  const browseWeights = async (index: number) => {
    const result = await pickOutputDirectory('Choose a local models folder')
    if (result.status === 'selected' && result.paths[0]) {
      const roots = [...draft.weights_roots]
      roots[index] = result.paths[0]
      updateConfig({ weights_roots: roots })
      return
    }
    if (result.status === 'cancelled') return
    setMessage('The folder picker could not be opened. You can paste the folder path instead.')
    setMessageKind('error')
    setTechnicalError(result.message || `Folder picker status: ${result.status}`)
  }

  const save = async () => {
    setBusy(true)
    setMessage(null)
    setTechnicalError(null)
    try {
      const nextConfig: RuntimeConfig = {
        python_executable: draft.python_executable?.trim() || null,
        weights_roots: draft.weights_roots.map((root) => root.trim()).filter(Boolean),
        ltx_worker_python: draft.ltx_worker_python?.trim() || null,
      }
      const response = await saveRuntimeConfig(nextConfig)
      setConfig(response.config)
      onRuntimeChanged?.()
      setMessage('Setup saved. Core restarted with your local GPU environment.')
      setMessageKind('info')
    } catch (error) {
      setMessage('Setup could not be saved. Check the paths and try again.')
      setMessageKind('error')
      setTechnicalError(errorDetail(error))
    } finally {
      setBusy(false)
    }
  }

  const reset = async () => {
    setBusy(true)
    setMessage(null)
    setTechnicalError(null)
    try {
      await resetRuntimeConfig()
      setConfig(EMPTY_RUNTIME_CONFIG)
      onRuntimeChanged?.()
      setMessage('Setup has been reset to the default configuration.')
      setMessageKind('info')
    } catch (error) {
      setMessage('Setup could not be reset. Please try again.')
      setMessageKind('error')
      setTechnicalError(errorDetail(error))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="runtime-setup-card" aria-labelledby="runtime-setup-title">
      <style>{styles}</style>
      <header className="runtime-setup-card__head">
        <div>
          <p className="runtime-setup-card__eyebrow">Standalone runtime</p>
          <h2 id="runtime-setup-title">Runtime &amp; Models</h2>
          <p className="runtime-setup-card__intro">
            Install the managed Python runtime, FFmpeg, core AI stack, and optional LTX worker directly inside Nirmal Studio — zero external software required.
          </p>
        </div>
      </header>

      <div className="runtime-setup-card__banner" data-state={readiness.kind} role="status" aria-live="polite">
        <svg className="runtime-setup-card__banner-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          {readiness.kind === 'connected' ? (
            <>
              <circle cx="12" cy="12" r="9" />
              <path d="m8.5 12.5 2.3 2.3 4.7-5.1" />
            </>
          ) : readiness.kind === 'base-mode' ? (
            <>
              <circle cx="12" cy="12" r="9" />
              <path d="M12 8v4.5" />
              <path d="M12 16h.01" />
            </>
          ) : (
            <>
              <rect x="3" y="4" width="18" height="12" rx="2" />
              <path d="M8 20h8" />
              <path d="M12 16v4" />
            </>
          )}
        </svg>
        <span>{readiness.label}</span>
      </div>

      <section className="runtime-setup-card__manager" aria-labelledby="standalone-manager-title">
        <div className="runtime-setup-card__manager-head">
          <div>
            <h3 id="standalone-manager-title">Standalone 1-Click Environment Manager</h3>
            <p>
              {bootstrapLoading
                ? 'Checking managed runtime components…'
                : bootstrapStatus.ready_for_processing
                  ? 'All core standalone components are installed and ready.'
                  : missingRequiredCount > 0
                    ? `${missingRequiredCount} core component(s) missing. Click once to install everything into Nirmal’s isolated app folder.`
                    : `${missingAnyCount} optional component available to install.`}
            </p>
          </div>

          <div className="runtime-setup-card__manager-controls">
            <label className="runtime-setup-card__profile-field">
              <span>Profile</span>
              <select
                aria-label="Compute profile"
                value={computeProfile}
                onChange={(event) => setComputeProfile(event.currentTarget.value as ComputeProfile)}
                disabled={!desktopApp || isInstalling}
              >
                <option value="cuda">NVIDIA CUDA (Recommended)</option>
                <option value="cpu">CPU Fallback</option>
              </select>
            </label>
            <button
              className="runtime-setup-card__install-all"
              type="button"
              onClick={() => void startInstall('all')}
              disabled={!desktopApp || isInstalling}
            >
              {isInstalling ? 'Installing…' : 'Install All Missing Components'}
            </button>
            {isInstalling && (
              <button
                className="runtime-setup-card__cancel-btn"
                type="button"
                onClick={() => void cancelInstall()}
              >
                Cancel
              </button>
            )}
            <button
              type="button"
              onClick={() => void refreshBootstrapStatus()}
              disabled={!desktopApp || bootstrapLoading || isInstalling}
            >
              Refresh Status
            </button>
          </div>
        </div>

        {(isInstalling || progressEvent) && (
          <div
            className="runtime-setup-card__progress"
            data-error={progressEvent?.error ? 'true' : 'false'}
            role="status"
            aria-live="polite"
          >
            <div className="runtime-setup-card__progress-head">
              <strong>
                {progressEvent?.component ?? bootstrapStatus.active_component ?? 'Environment'}
                {progressEvent?.stage ? ` · ${progressEvent.stage}` : ''}
              </strong>
              <span>
                {progressEvent?.percent !== null && progressEvent?.percent !== undefined
                  ? `${Math.round(progressEvent.percent)}%`
                  : isInstalling
                    ? 'Working…'
                    : progressEvent?.done
                      ? (progressEvent.error ? 'Failed' : 'Done')
                      : ''}
              </span>
            </div>
            <div
              className="runtime-setup-card__progress-track"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={
                progressEvent?.percent !== null && progressEvent?.percent !== undefined
                  ? Math.round(progressEvent.percent)
                  : undefined
              }
            >
              <div
                className="runtime-setup-card__progress-fill"
                data-indeterminate={
                  isInstalling && (progressEvent?.percent === null || progressEvent?.percent === undefined)
                    ? 'true'
                    : 'false'
                }
                style={
                  progressEvent?.percent !== null && progressEvent?.percent !== undefined
                    ? { width: `${Math.min(100, Math.max(0, progressEvent.percent))}%` }
                    : undefined
                }
              />
            </div>
            {progressEvent?.message && (
              <p className="runtime-setup-card__progress-note">{progressEvent.message}</p>
            )}
            {progressEvent?.error && (
              <p className="runtime-setup-card__progress-error" role="alert">{progressEvent.error}</p>
            )}
            <p className="runtime-setup-card__progress-note">
              Detailed installation logs stream live in the <strong>Live Terminal</strong> dock.
            </p>
          </div>
        )}

        <div className="runtime-setup-card__managed-grid" aria-label="Managed standalone components">
          {MANAGED_COMPONENTS_META.map((meta) => {
            const status = statusById.get(meta.id)
            const installed = Boolean(status?.installed)
            const active = isInstalling && (bootstrapStatus.active_component === meta.id || progressEvent?.component === meta.id)
            return (
              <article
                className="runtime-setup-card__managed-card"
                key={meta.id}
                data-component-id={meta.id}
              >
                <div className="runtime-setup-card__managed-top">
                  <div className="runtime-setup-card__managed-title">
                    <strong>
                      {meta.label}
                      {meta.optional ? ' (Optional)' : ''}
                    </strong>
                    <span>{meta.description}</span>
                  </div>
                  <span
                    className="runtime-setup-card__status-chip"
                    data-installed={installed ? 'true' : 'false'}
                  >
                    {active ? 'Installing…' : installed ? 'Installed' : 'Missing'}
                  </span>
                </div>

                <div className="runtime-setup-card__managed-meta">
                  {status?.version && <span>Version: {status.version}</span>}
                  {status?.path && <code>{status.path}</code>}
                  <span>{status?.detail ?? (installed ? 'Ready in managed app directory.' : 'Not installed yet.')}</span>
                </div>

                <div className="runtime-setup-card__managed-actions">
                  <button
                    type="button"
                    onClick={() => void startInstall(meta.id)}
                    disabled={!desktopApp || isInstalling}
                  >
                    {active ? 'Installing…' : installed ? 'Reinstall' : 'Install'}
                  </button>
                </div>
              </article>
            )
          })}
        </div>

        {!isInstalling && !progressEvent && (
          <p className="runtime-setup-card__progress-note">
            {desktopApp
              ? 'Detailed logs and download output stream live in the Live Terminal dock.'
              : '1-click installation runs inside the Nirmal Studio desktop app. Detailed logs stream live in the Live Terminal dock.'}
          </p>
        )}
      </section>

      {loading && <p className="runtime-setup-card__intro" aria-live="polite">Checking saved local setup…</p>}

      <details className="runtime-setup-card__details">
        <summary>Advanced / Custom External Paths (Optional)</summary>
        <div className="runtime-setup-card__detail-content">
          <div className="runtime-setup-card__form">
            <div className="runtime-setup-card__field">
              <label htmlFor="runtime-python">Custom Python executable</label>
              <input
                id="runtime-python"
                type="text"
                autoComplete="off"
                spellCheck={false}
                placeholder={String.raw`C:\Users\<you>\AppData\Local\Nirmal\runtime\python.exe`}
                value={draft.python_executable ?? ''}
                onChange={(event) => updateConfig({ python_executable: event.currentTarget.value || null })}
                disabled={!desktopApp || loading || busy}
              />
              <small>Leave blank to use Nirmal’s managed runtime. Optional override example: F:\Nirmal\.venv\Scripts\python.exe.</small>
            </div>

            <div className="runtime-setup-card__field">
              <span className="runtime-setup-card__field-label">Model folders</span>
              <small>Default managed folder: C:\Users\&lt;you&gt;\AppData\Local\Nirmal\models. Optional existing folders (e.g. F:\Nirmal\nirmal-core\models or F:\kukkiri\models) can also be added.</small>
              <div className="runtime-setup-card__root-list">
                {(draft.weights_roots.length > 0 ? draft.weights_roots : ['']).map((root, index) => (
                  <div className="runtime-setup-card__input-row" key={`weights-root-${index}`}>
                    <input
                      aria-label={`Model folder ${index + 1}`}
                      type="text"
                      autoComplete="off"
                      spellCheck={false}
                      placeholder={
                        index === 0
                          ? String.raw`C:\Users\<you>\AppData\Local\Nirmal\models`
                          : String.raw`C:\Users\<you>\AppData\Local\Nirmal\extra-models`
                      }
                      value={root}
                      onChange={(event) => {
                        const roots = [...draft.weights_roots]
                        roots[index] = event.currentTarget.value
                        updateConfig({ weights_roots: roots })
                      }}
                      disabled={!desktopApp || loading || busy}
                    />
                    <button className="runtime-setup-card__browse" type="button" onClick={() => void browseWeights(index)} disabled={!desktopApp || loading || busy}>
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
                      </svg>
                      <span>Browse</span>
                    </button>
                  </div>
                ))}
              </div>
              <button
                className="runtime-setup-card__add-root"
                type="button"
                onClick={() => updateConfig({ weights_roots: [...draft.weights_roots, ''] })}
                disabled={!desktopApp || loading || busy}
              >
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M12 5v14" />
                  <path d="M5 12h14" />
                </svg>
                <span>Add another folder</span>
              </button>
            </div>

            <div className="runtime-setup-card__field">
              <label htmlFor="runtime-ltx-python">Optional LTX Python executable</label>
              <input
                id="runtime-ltx-python"
                type="text"
                autoComplete="off"
                spellCheck={false}
                placeholder={String.raw`C:\Users\<you>\AppData\Local\Nirmal\runtime\ltx-venv\Scripts\python.exe`}
                value={draft.ltx_worker_python ?? ''}
                onChange={(event) => updateConfig({ ltx_worker_python: event.currentTarget.value || null })}
                disabled={!desktopApp || loading || busy}
              />
            </div>

            <div className="runtime-setup-card__actions">
              <button className="runtime-setup-card__primary" type="button" onClick={() => void save()} disabled={!desktopApp || loading || busy}>
                {busy ? 'Working…' : 'Save & Restart Core'}
              </button>
              <button type="button" onClick={() => void reset()} disabled={!desktopApp || loading || busy}>
                {busy ? 'Please wait…' : 'Reset to Default'}
              </button>
            </div>
          </div>
        </div>
      </details>

      {message && <p className="runtime-setup-card__message" data-kind={messageKind} role={messageKind === 'error' ? 'alert' : 'status'}>{message}</p>}

      <details className="pro-diagnostics-disclosure runtime-setup-card__details">
        <summary>Developer Diagnostics (Engine Components &amp; FFmpeg)</summary>
        <div className="runtime-setup-card__detail-content">
          <div className="runtime-setup-card__engine-summary">
            {capabilities?.state === 'loaded' ? (
              <>
                <strong>Pipeline: {capabilities.value.pipeline.available ? 'available' : 'unavailable'}</strong>
                <span>GPU probe: {capabilities.value.gpu_probe.available ? 'available' : 'unavailable'}</span>
              </>
            ) : (
              <strong>{capabilities?.state === 'failed' ? 'Capabilities probe failed' : 'Capabilities probe not available'}</strong>
            )}
            {capabilities?.state === 'failed' && <span>{capabilities.message}</span>}
          </div>

          <div className="runtime-setup-card__component-grid" aria-label="Engine components">
            {RUNTIME_COMPONENT_NAMES.map((name) => {
              const state = componentState(capabilities, name)
              return (
                <div className="runtime-setup-card__component" key={name}>
                  <div className="runtime-setup-card__component-head">
                    <strong>{name}</strong>
                    <span className="runtime-setup-card__component-state" data-ready={state.ready === null ? 'unknown' : String(state.ready)}>{state.label}</span>
                  </div>
                  <small>{state.detail}</small>
                </div>
              )
            })}
          </div>

          <div className="runtime-setup-card__tool-grid">
            {(['ffmpeg', 'ffprobe'] as const).map((toolName) => {
              const tool = capabilities?.state === 'loaded' ? capabilities.value.media_tools[toolName] : null
              return (
                <div className="runtime-setup-card__tool" key={toolName}>
                  <strong>{toolName}</strong>
                  <span>{tool ? (tool.available ? 'Available' : 'Unavailable') : 'Not reported'}</span>
                  <span>Version: {tool?.version ?? 'Not reported'}</span>
                  <code>{tool?.path ?? 'Path not reported'}</code>
                  {tool?.reason && <span>{tool.reason}</span>}
                </div>
              )
            })}
            {capabilities?.state === 'loaded' && (
              <div className="runtime-setup-card__tool">
                <strong>FFmpeg GPU features</strong>
                <span>Verified: {capabilities.value.media_tools.ffmpeg_features.verified ? 'yes' : 'no'}</span>
                <span>NVENC: {capabilities.value.media_tools.ffmpeg_features.nvenc_encoders.join(', ') || 'None reported'}</span>
                <span>Hardware acceleration: {capabilities.value.media_tools.ffmpeg_features.hwaccels.join(', ') || 'None reported'}</span>
              </div>
            )}
          </div>

          <div className="runtime-setup-card__engine-summary">
            <strong>Saved runtime paths</strong>
            <span>CUDA Python: {safePath(config?.python_executable)}</span>
            <span>Active Python: {safePath(config?.active_python)}</span>
            <span>Model folders: {config?.weights_roots.filter(Boolean).join(' · ') || 'Not configured'}</span>
            <span>Active model folders: {config?.active_weights_roots?.filter(Boolean).join(' · ') || 'Not reported'}</span>
          </div>

          {technicalError && <pre className="runtime-setup-card__technical">{technicalError}</pre>}
        </div>
      </details>
    </section>
  )
}

export default RuntimeSetupCard
