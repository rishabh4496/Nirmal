import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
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
import { loadCoreConnection, type CoreConnection } from '../lib/coreClient'
import { loadShellStatus, type ShellStatus } from '../lib/shell'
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

export const REQUIRED_BOOTSTRAP_COMPONENTS: readonly ManagedComponentId[] = [
  'uv_python',
  'ffmpeg',
  'ai_stack',
] as const

export const BOOTSTRAP_CANCELLED_STORAGE_KEY = 'nirmal:bootstrap-cancelled'

export interface ComponentDownloadEstimate {
  summary: string
  estimatedBytes: number
}

export const COMPONENT_DOWNLOAD_ESTIMATES: Record<ManagedComponentId, {
  cuda: ComponentDownloadEstimate
  cpu: ComponentDownloadEstimate
}> = {
  uv_python: {
    cuda: { summary: 'uv archive & Python 3.12 runtime', estimatedBytes: 50 * 1024 * 1024 },
    cpu: { summary: 'uv archive & Python 3.12 runtime', estimatedBytes: 50 * 1024 * 1024 },
  },
  ffmpeg: {
    cuda: { summary: 'FFmpeg & ffprobe static essentials archive', estimatedBytes: 100 * 1024 * 1024 },
    cpu: { summary: 'FFmpeg & ffprobe static essentials archive', estimatedBytes: 100 * 1024 * 1024 },
  },
  ai_stack: {
    cuda: {
      summary: 'PyTorch CUDA, TorchVision, RF-DETR, Spandrel, Faster-Whisper, ONNX Runtime GPU',
      estimatedBytes: 3800 * 1024 * 1024,
    },
    cpu: {
      summary: 'PyTorch CPU, TorchVision, RF-DETR, Spandrel, Faster-Whisper, ONNX Runtime',
      estimatedBytes: 650 * 1024 * 1024,
    },
  },
  ltx_worker: {
    cuda: {
      summary: 'Pinned PyTorch CUDA, torchaudio, transformers, and LTX-2 packages',
      estimatedBytes: 3500 * 1024 * 1024,
    },
    cpu: {
      summary: 'CUDA-only optional worker for kiyo-ltx-v1.2',
      estimatedBytes: 3500 * 1024 * 1024,
    },
  },
}

const MB = 1024 * 1024
const GB = 1024 * 1024 * 1024

export function formatApproxSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '~0 MB'
  if (bytes >= GB) return `~${(bytes / GB).toFixed(1)} GB`
  return `~${Math.max(1, Math.round(bytes / MB))} MB`
}

export function estimateComponentDownload(
  id: ManagedComponentId,
  profile: ComputeProfile,
): ComponentDownloadEstimate & { approxLabel: string } {
  const entry = COMPONENT_DOWNLOAD_ESTIMATES[id][profile]
  return {
    ...entry,
    approxLabel: formatApproxSize(entry.estimatedBytes),
  }
}

export function estimatePlanDownload(
  components: readonly ManagedComponentId[],
  profile: ComputeProfile,
): { totalBytes: number; approxLabel: string } {
  const totalBytes = components.reduce(
    (sum, id) => sum + COMPONENT_DOWNLOAD_ESTIMATES[id][profile].estimatedBytes,
    0,
  )
  return {
    totalBytes,
    approxLabel: formatApproxSize(totalBytes),
  }
}

const NVIDIA_GPU_PATTERN = /\b(nvidia|geforce|quadro|rtx|gtx|tesla|titan)\b/i

export interface NvidiaGpuDetection {
  detected: boolean
  source: 'capabilities' | 'webgl' | 'unknown'
  gpuName: string | null
}

export function detectNvidiaCudaGpu(
  capabilities?: CapabilitiesProbe,
  webglRenderer?: string | null,
): NvidiaGpuDetection {
  if (capabilities?.state === 'loaded') {
    const gpus = Array.isArray(capabilities.value.gpus) ? capabilities.value.gpus : []
    const nvidiaGpu = gpus.find((gpu) => typeof gpu.name === 'string' && NVIDIA_GPU_PATTERN.test(gpu.name))
    if (nvidiaGpu) {
      return { detected: true, source: 'capabilities', gpuName: nvidiaGpu.name.trim() }
    }
    const ffmpegFeatures = capabilities.value.media_tools?.ffmpeg_features
    const hasNvenc = Boolean(ffmpegFeatures?.nvenc_encoders?.length)
    const hasCudaHwaccel = Boolean(ffmpegFeatures?.hwaccels?.some((item) => item.toLowerCase() === 'cuda'))
    if (hasNvenc || hasCudaHwaccel) {
      return { detected: true, source: 'capabilities', gpuName: null }
    }
    if (gpus.length > 0 || capabilities.value.gpu_probe?.available === false) {
      return {
        detected: false,
        source: 'capabilities',
        gpuName: gpus[0]?.name?.trim() || null,
      }
    }
  }

  if (typeof webglRenderer === 'string' && webglRenderer.trim().length > 0) {
    const trimmed = webglRenderer.trim()
    return {
      detected: NVIDIA_GPU_PATTERN.test(trimmed),
      source: 'webgl',
      gpuName: trimmed,
    }
  }

  return { detected: false, source: 'unknown', gpuName: null }
}

export function probeWebglRenderer(): string | null {
  if (typeof document === 'undefined' || typeof document.createElement !== 'function') return null
  try {
    const canvas = document.createElement('canvas')
    const gl = (
      canvas.getContext('webgl2')
      ?? canvas.getContext('webgl')
      ?? canvas.getContext('experimental-webgl')
    ) as WebGLRenderingContext | null
    if (!gl) return null
    const debugInfo = gl.getExtension('WEBGL_debug_renderer_info')
    if (debugInfo) {
      const renderer = gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL)
      if (typeof renderer === 'string' && renderer.trim().length > 0) return renderer.trim()
    }
    const fallback = gl.getParameter(gl.RENDERER)
    return typeof fallback === 'string' && fallback.trim().length > 0 ? fallback.trim() : null
  } catch {
    return null
  }
}

export function resolveAutoComputeProfile(detection: NvidiaGpuDetection): ComputeProfile {
  if (detection.source === 'capabilities' && !detection.detected) return 'cpu'
  return 'cuda'
}

export function buildBootstrapInstallPlan(
  status: StandaloneBootstrapStatus,
  options: { hasNvidiaCudaGpu: boolean; profile: ComputeProfile; includeOptionalLtx?: boolean },
): ManagedComponentId[] {
  const installedIds = new Set(
    status.components.filter((component) => component.installed).map((component) => component.id),
  )
  const desired: ManagedComponentId[] = [...REQUIRED_BOOTSTRAP_COMPONENTS]
  const wantLtx = options.includeOptionalLtx ?? (options.hasNvidiaCudaGpu && options.profile === 'cuda')
  if (wantLtx) {
    desired.push('ltx_worker')
  }
  return desired.filter((id) => !installedIds.has(id))
}

export type AutoStartDecisionReason =
  | 'not-desktop'
  | 'status-unavailable'
  | 'unsupported'
  | 'already-attempted'
  | 'user-cancelled'
  | 'already-installing'
  | 'all-installed'
  | 'missing-required'

export interface AutoStartDecisionInput {
  desktopApp: boolean
  status: StandaloneBootstrapStatus | null
  attemptedThisLaunch: boolean
  userCancelled: boolean
  activeInstall: boolean
  hasNvidiaCudaGpu: boolean
  profile?: ComputeProfile
}

export interface AutoStartDecision {
  shouldStart: boolean
  componentsToInstall: ManagedComponentId[]
  reason: AutoStartDecisionReason
}

export function shouldAutoStartBootstrap(input: AutoStartDecisionInput): AutoStartDecision {
  if (!input.desktopApp) {
    return { shouldStart: false, componentsToInstall: [], reason: 'not-desktop' }
  }
  if (!input.status) {
    return { shouldStart: false, componentsToInstall: [], reason: 'status-unavailable' }
  }
  if (!input.status.supported) {
    return { shouldStart: false, componentsToInstall: [], reason: 'unsupported' }
  }
  if (input.attemptedThisLaunch) {
    return { shouldStart: false, componentsToInstall: [], reason: 'already-attempted' }
  }
  if (input.userCancelled) {
    return { shouldStart: false, componentsToInstall: [], reason: 'user-cancelled' }
  }
  if (input.activeInstall || input.status.installing) {
    return { shouldStart: false, componentsToInstall: [], reason: 'already-installing' }
  }
  const installedIds = new Set(
    input.status.components.filter((component) => component.installed).map((component) => component.id),
  )
  const missingRequired = REQUIRED_BOOTSTRAP_COMPONENTS.filter((id) => !installedIds.has(id))
  if (missingRequired.length === 0) {
    return { shouldStart: false, componentsToInstall: [], reason: 'all-installed' }
  }
  const profile = input.profile ?? 'cuda'
  return {
    shouldStart: true,
    componentsToInstall: buildBootstrapInstallPlan(input.status, {
      hasNvidiaCudaGpu: input.hasNvidiaCudaGpu,
      profile,
    }),
    reason: 'missing-required',
  }
}

export type ComponentInstallState =
  | 'waiting'
  | 'installing'
  | 'done'
  | 'skipped'
  | 'failed'
  | 'cancelled'

export interface ComponentProgressEntry {
  id: ManagedComponentId
  label: string
  state: ComponentInstallState
  percent: number | null
  stage: string | null
  message: string | null
  error: string | null
  downloadSummary: string
  approxSize: string
  estimatedBytes: number
}

export function createInitialComponentProgress(
  components: readonly ManagedComponentId[],
  status: StandaloneBootstrapStatus,
  profile: ComputeProfile,
): ComponentProgressEntry[] {
  const statusById = new Map(status.components.map((item) => [item.id, item]))
  const metaById = new Map(MANAGED_COMPONENTS_META.map((item) => [item.id, item]))
  return components.map((id) => {
    const installed = Boolean(statusById.get(id)?.installed)
    const estimate = estimateComponentDownload(id, profile)
    return {
      id,
      label: metaById.get(id)?.label ?? statusById.get(id)?.label ?? id,
      state: installed ? 'skipped' : 'waiting',
      percent: installed ? 100 : null,
      stage: installed ? 'installed' : null,
      message: installed ? 'Already installed.' : 'Waiting to start.',
      error: null,
      downloadSummary: estimate.summary,
      approxSize: estimate.approxLabel,
      estimatedBytes: estimate.estimatedBytes,
    }
  })
}

export function isCancellationError(error: unknown): boolean {
  const text = error instanceof Error ? error.message : typeof error === 'string' ? error : String(error ?? '')
  return /cancelled by user|installation cancelled|aborted by user/i.test(text)
}

export function applyBootstrapProgressEvent(
  entries: readonly ComponentProgressEntry[],
  event: BootstrapProgressEvent,
): ComponentProgressEntry[] {
  const index = entries.findIndex((entry) => entry.id === event.component)
  if (index < 0) return [...entries]
  const next = [...entries]
  const current = next[index]!
  const clampedPercent = event.percent !== null && Number.isFinite(event.percent)
    ? Math.min(100, Math.max(0, Math.round(event.percent)))
    : current.percent

  let nextState: ComponentInstallState = current.state
  let nextError = current.error
  if (event.done) {
    if (event.error) {
      nextState = isCancellationError(event.error) ? 'cancelled' : 'failed'
      nextError = event.error
    } else {
      nextState = 'done'
      nextError = null
    }
  } else {
    nextState = 'installing'
    nextError = null
  }

  next[index] = {
    ...current,
    state: nextState,
    percent: nextState === 'done' ? 100 : clampedPercent,
    stage: event.stage || current.stage,
    message: event.message || current.message,
    error: nextError,
  }
  return next
}

export function markComponentPlanOutcome(
  entries: readonly ComponentProgressEntry[],
  component: ManagedComponentId,
  outcome: Exclude<ComponentInstallState, 'waiting'>,
  error?: string | null,
): ComponentProgressEntry[] {
  return entries.map((entry) => {
    if (entry.id !== component) return entry
    return {
      ...entry,
      state: outcome,
      percent: outcome === 'done' || outcome === 'skipped' ? 100 : entry.percent,
      stage: outcome === 'done' ? 'complete' : outcome === 'cancelled' ? 'cancelled' : outcome === 'failed' ? 'failed' : entry.stage,
      message: error ?? (outcome === 'done' ? 'Installed.' : outcome === 'cancelled' ? 'Cancelled by user.' : outcome === 'skipped' ? 'Already installed.' : entry.message),
      error: outcome === 'failed' ? (error ?? entry.error ?? 'Installation failed.') : outcome === 'cancelled' ? null : entry.error,
    }
  })
}

export interface StorageLike {
  getItem: (key: string) => string | null
  setItem: (key: string, value: string) => void
  removeItem: (key: string) => void
}

function defaultStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return null
    return window.localStorage
  } catch {
    return null
  }
}

export function readBootstrapCancelledPreference(storage: StorageLike | null = defaultStorage()): boolean {
  if (!storage) return false
  try {
    return storage.getItem(BOOTSTRAP_CANCELLED_STORAGE_KEY) === '1'
  } catch {
    return false
  }
}

export function writeBootstrapCancelledPreference(
  cancelled: boolean,
  storage: StorageLike | null = defaultStorage(),
): void {
  if (!storage) return
  try {
    if (cancelled) storage.setItem(BOOTSTRAP_CANCELLED_STORAGE_KEY, '1')
    else storage.removeItem(BOOTSTRAP_CANCELLED_STORAGE_KEY)
  } catch {
    // Ignore storage failures (e.g. restricted webview storage)
  }
}

export interface CoreRecoveryDeps {
  loadShellStatus: () => Promise<ShellStatus>
  loadCoreConnection: () => Promise<CoreConnection>
  getRuntimeConfig: () => Promise<RuntimeConfigSnapshot>
  saveRuntimeConfig: (config: RuntimeConfig) => Promise<SaveRuntimeConfigResponse>
}

export interface CoreRecoveryResult {
  outcome: 'connected' | 'restart-required'
  status: ShellStatus
  connection: CoreConnection
  message: string
  detail: string | null
}

export async function recoverCoreConnectionAfterSetup(deps: CoreRecoveryDeps): Promise<CoreRecoveryResult> {
  let [status, connection] = await Promise.all([
    deps.loadShellStatus(),
    deps.loadCoreConnection(),
  ])
  if (connection.connected) {
    return {
      outcome: 'connected',
      status,
      connection,
      message: 'Setup complete. Core runtime is connected and ready.',
      detail: null,
    }
  }

  let saveError: string | null = null
  try {
    const snapshot = await deps.getRuntimeConfig()
    await deps.saveRuntimeConfig({
      python_executable: snapshot.python_executable?.trim() || null,
      weights_roots: snapshot.weights_roots.map((root) => root.trim()).filter(Boolean),
      ltx_worker_python: snapshot.ltx_worker_python?.trim() || null,
    })
  } catch (error) {
    saveError = error instanceof Error ? error.message : String(error)
  }

  ;[status, connection] = await Promise.all([
    deps.loadShellStatus(),
    deps.loadCoreConnection(),
  ])
  if (connection.connected) {
    return {
      outcome: 'connected',
      status,
      connection,
      message: 'Setup complete. Core runtime restarted and connected without restarting the app.',
      detail: null,
    }
  }

  return {
    outcome: 'restart-required',
    status,
    connection,
    message: 'Setup finished, but the core runtime did not reconnect automatically. Please restart Nirmal Studio to connect to the installed runtime.',
    detail: saveError ?? connection.statusMessage ?? null,
  }
}

export type FirstLaunchBannerPhase =
  | 'idle'
  | 'installing'
  | 'reconnecting'
  | 'complete'
  | 'restart-required'
  | 'cancelled'
  | 'failed'

export function shouldShowFirstLaunchBanner(state: {
  desktopApp: boolean
  supported: boolean
  phase: FirstLaunchBannerPhase
  missingRequiredCount: number
  dismissed?: boolean
}): boolean {
  if (!state.desktopApp || !state.supported) return false
  if (state.phase === 'installing' || state.phase === 'reconnecting' || state.phase === 'failed' || state.phase === 'restart-required') {
    return true
  }
  if (state.dismissed) return false
  if (state.phase === 'cancelled' || state.phase === 'complete') return true
  return state.missingRequiredCount > 0
}

const firstLaunchBannerStyles = `
.nrm-bootstrap-banner {
  --bs-bg: var(--nrm-bg-panel, #202428);
  --bs-raised: var(--nrm-bg-raised, #292E33);
  --bs-text: var(--nrm-text-primary, #F2F4F6);
  --bs-muted: var(--nrm-text-muted, #A8B0B8);
  --bs-line: var(--nrm-border, #3B4249);
  --bs-accent: var(--nrm-accent, #79BFFF);
  --bs-on-accent: var(--nrm-on-accent, #101214);
  --bs-success: var(--nrm-success, #56C596);
  --bs-warning: var(--nrm-warning, #E6B45E);
  --bs-danger: var(--nrm-danger, #F47D7D);
  --bs-mono: var(--nrm-font-mono, 'Cascadia Code', ui-monospace, Consolas, monospace);
  display: grid;
  gap: 12px;
  margin: 0 0 12px;
  padding: 14px 16px;
  border: 1px solid var(--bs-accent);
  border-radius: var(--nrm-radius-lg, 8px);
  background: color-mix(in srgb, var(--bs-accent) 8%, var(--bs-bg));
  color: var(--bs-text);
}
.nrm-bootstrap-banner[data-phase="failed"],
.nrm-bootstrap-banner[data-phase="restart-required"] {
  border-color: var(--bs-danger);
  background: color-mix(in srgb, var(--bs-danger) 10%, var(--bs-bg));
}
.nrm-bootstrap-banner[data-phase="cancelled"] {
  border-color: var(--bs-warning);
  background: color-mix(in srgb, var(--bs-warning) 10%, var(--bs-bg));
}
.nrm-bootstrap-banner[data-phase="complete"] {
  border-color: var(--bs-success);
  background: color-mix(in srgb, var(--bs-success) 10%, var(--bs-bg));
}
.nrm-bootstrap-banner__head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
}
.nrm-bootstrap-banner__title-group {
  display: grid;
  gap: 3px;
  min-width: 0;
  flex: 1 1 280px;
}
.nrm-bootstrap-banner__title-group strong {
  font-size: 0.95rem;
  font-weight: 650;
}
.nrm-bootstrap-banner__subtitle {
  margin: 0;
  font-size: 0.8125rem;
  color: var(--bs-muted);
  line-height: 1.4;
}
.nrm-bootstrap-banner__actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.nrm-bootstrap-banner__actions button {
  height: 30px;
  padding: 0 12px;
  border: 1px solid var(--bs-line);
  border-radius: var(--nrm-radius-sm, 4px);
  background: var(--bs-raised);
  color: var(--bs-text);
  font: inherit;
  font-size: 0.8125rem;
  font-weight: 600;
  cursor: pointer;
}
.nrm-bootstrap-banner__actions button:hover:not(:disabled) {
  border-color: var(--bs-accent);
}
.nrm-bootstrap-banner__actions button:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
.nrm-bootstrap-banner__actions .nrm-bootstrap-banner__primary {
  border-color: var(--bs-accent);
  background: var(--bs-accent);
  color: var(--bs-on-accent);
}
.nrm-bootstrap-banner__actions .nrm-bootstrap-banner__cancel {
  border-color: var(--bs-danger);
  background: color-mix(in srgb, var(--bs-danger) 14%, var(--bs-bg));
  color: var(--bs-danger);
}
.nrm-bootstrap-banner__error {
  margin: 0;
  padding: 8px 10px;
  border: 1px solid color-mix(in srgb, var(--bs-danger) 55%, transparent);
  border-radius: var(--nrm-radius-sm, 4px);
  background: color-mix(in srgb, var(--bs-danger) 12%, var(--bs-bg));
  color: var(--bs-danger);
  font-family: var(--bs-mono);
  font-size: 0.75rem;
  line-height: 1.45;
  overflow-wrap: anywhere;
}
.nrm-bootstrap-banner__list {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr));
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}
.nrm-bootstrap-banner__item {
  display: grid;
  gap: 5px;
  padding: 8px 10px;
  border: 1px solid var(--bs-line);
  border-radius: var(--nrm-radius-md, 6px);
  background: var(--bs-bg);
}
.nrm-bootstrap-banner__item-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 0.8rem;
}
.nrm-bootstrap-banner__item-head strong {
  font-size: 0.8rem;
  font-weight: 600;
}
.nrm-bootstrap-banner__pill {
  flex: none;
  padding: 1px 7px;
  border-radius: 999px;
  border: 1px solid var(--bs-line);
  font-size: 0.6875rem;
  font-weight: 600;
  color: var(--bs-muted);
  white-space: nowrap;
}
.nrm-bootstrap-banner__pill[data-state="done"],
.nrm-bootstrap-banner__pill[data-state="skipped"] {
  border-color: color-mix(in srgb, var(--bs-success) 45%, transparent);
  color: var(--bs-success);
}
.nrm-bootstrap-banner__pill[data-state="installing"] {
  border-color: color-mix(in srgb, var(--bs-accent) 50%, transparent);
  color: var(--bs-accent);
}
.nrm-bootstrap-banner__pill[data-state="failed"] {
  border-color: color-mix(in srgb, var(--bs-danger) 50%, transparent);
  color: var(--bs-danger);
}
.nrm-bootstrap-banner__pill[data-state="cancelled"] {
  border-color: color-mix(in srgb, var(--bs-warning) 50%, transparent);
  color: var(--bs-warning);
}
.nrm-bootstrap-banner__item-meta {
  font-size: 0.72rem;
  color: var(--bs-muted);
  line-height: 1.35;
}
.nrm-bootstrap-banner__item-msg {
  margin: 0;
  font-size: 0.72rem;
  color: var(--bs-text);
  overflow-wrap: anywhere;
}
.nrm-bootstrap-banner__item-err {
  margin: 0;
  font-size: 0.72rem;
  color: var(--bs-danger);
  font-family: var(--bs-mono);
  overflow-wrap: anywhere;
}
.nrm-bootstrap-banner__track {
  width: 100%;
  height: 5px;
  border-radius: 999px;
  background: var(--bs-raised);
  overflow: hidden;
}
.nrm-bootstrap-banner__fill {
  height: 100%;
  border-radius: 999px;
  background: var(--bs-accent);
  transition: width 160ms ease-out;
}
.nrm-bootstrap-banner__fill[data-state="done"],
.nrm-bootstrap-banner__fill[data-state="skipped"] {
  background: var(--bs-success);
}
.nrm-bootstrap-banner__fill[data-state="failed"] {
  background: var(--bs-danger);
}
.nrm-bootstrap-banner__fill[data-state="cancelled"] {
  background: var(--bs-warning);
}
.nrm-bootstrap-banner__fill[data-indeterminate="true"] {
  width: 38%;
  animation: nrm-bs-slide 1.2s ease-in-out infinite;
}
.nrm-bootstrap-banner__foot {
  margin: 0;
  font-size: 0.75rem;
  color: var(--bs-muted);
  line-height: 1.4;
}
@keyframes nrm-bs-slide {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(300%); }
}
@media (prefers-reduced-motion: reduce) {
  .nrm-bootstrap-banner *, .nrm-bootstrap-banner *::before, .nrm-bootstrap-banner *::after {
    animation: none !important;
    transition: none !important;
  }
}
html[data-nirmal-motion="off"] .nrm-bootstrap-banner *,
html[data-nirmal-lite="on"] .nrm-bootstrap-banner *,
html[data-nirmal-gpu-saver="active"] .nrm-bootstrap-banner * {
  animation: none !important;
  transition: none !important;
}
`

export interface FirstLaunchSetupBannerProps {
  desktopApp: boolean
  supported: boolean
  phase: FirstLaunchBannerPhase
  components: readonly ComponentProgressEntry[]
  missingRequiredCount: number
  profile: ComputeProfile
  hasNvidiaCudaGpu: boolean
  gpuName: string | null
  error: string | null
  recoveryMessage: string | null
  recoveryDetail: string | null
  dismissed?: boolean
  cancelling?: boolean
  onCancel: () => void
  onRetry: () => void
  onStart: () => void
  onOpenSystem: () => void
  onChooseModels: () => void
  onDismiss: () => void
}

function componentStateLabel(entry: ComponentProgressEntry): string {
  switch (entry.state) {
    case 'waiting':
      return 'Waiting'
    case 'installing':
      return entry.percent !== null ? `${Math.round(entry.percent)}%` : (entry.stage ? entry.stage : 'Installing…')
    case 'done':
      return 'Done'
    case 'skipped':
      return 'Installed'
    case 'failed':
      return 'Failed'
    case 'cancelled':
      return 'Cancelled'
  }
}

export function FirstLaunchSetupBanner({
  desktopApp,
  supported,
  phase,
  components,
  missingRequiredCount,
  profile,
  hasNvidiaCudaGpu,
  gpuName,
  error,
  recoveryMessage,
  recoveryDetail,
  dismissed = false,
  cancelling = false,
  onCancel,
  onRetry,
  onStart,
  onOpenSystem,
  onChooseModels,
  onDismiss,
}: FirstLaunchSetupBannerProps) {
  if (!shouldShowFirstLaunchBanner({ desktopApp, supported, phase, missingRequiredCount, dismissed })) {
    return null
  }

  const pendingIds = components
    .filter((entry) => entry.state !== 'done' && entry.state !== 'skipped')
    .map((entry) => entry.id)
  const totalEstimate = estimatePlanDownload(
    pendingIds.length > 0 ? pendingIds : components.map((entry) => entry.id),
    profile,
  )

  const heading = phase === 'installing'
    ? 'Setting up Nirmal Studio'
    : phase === 'reconnecting'
      ? 'Connecting local core runtime…'
      : phase === 'complete'
        ? 'Nirmal Studio is ready'
        : phase === 'restart-required'
          ? 'Restart Nirmal Studio to finish setup'
          : phase === 'cancelled'
            ? 'First-launch setup cancelled'
            : phase === 'failed'
              ? 'First-launch setup failed'
              : 'Required runtime components are missing'

  const subtitle = phase === 'installing'
    ? `Downloading and installing required components automatically (${totalEstimate.approxLabel} approximate${hasNvidiaCudaGpu ? `, includes LTX worker for ${gpuName ?? 'NVIDIA CUDA GPU'}` : ''}). Large download — you can cancel at any time on a metered connection.`
    : phase === 'reconnecting'
      ? 'All components finished installing. Starting and connecting to the local core runtime…'
      : phase === 'complete'
        ? (recoveryMessage ?? 'All required components are installed and the core runtime is connected.')
        : phase === 'restart-required'
          ? (recoveryMessage ?? 'Setup finished, but the core runtime did not reconnect automatically. Please restart Nirmal Studio.')
          : phase === 'cancelled'
            ? 'Automatic setup will not restart on its own. Click Install Missing whenever you are on a suitable connection.'
            : phase === 'failed'
              ? 'One or more required components could not be installed. Review the error below and retry when ready.'
              : `${missingRequiredCount} required component(s) are missing (${totalEstimate.approxLabel} approximate download).`

  return (
    <section
      className="nrm-bootstrap-banner"
      data-phase={phase}
      role={phase === 'failed' || phase === 'restart-required' ? 'alert' : 'status'}
      aria-live="polite"
      aria-label="First-launch runtime setup"
    >
      <style>{firstLaunchBannerStyles}</style>
      <div className="nrm-bootstrap-banner__head">
        <div className="nrm-bootstrap-banner__title-group">
          <strong>{heading}</strong>
          <p className="nrm-bootstrap-banner__subtitle">{subtitle}</p>
        </div>

        <div className="nrm-bootstrap-banner__actions">
          {(phase === 'installing' || phase === 'reconnecting') && (
            <button
              type="button"
              className="nrm-bootstrap-banner__cancel"
              onClick={onCancel}
              disabled={cancelling || phase === 'reconnecting'}
            >
              {cancelling ? 'Cancelling…' : 'Cancel'}
            </button>
          )}
          {phase === 'failed' && (
            <button
              type="button"
              className="nrm-bootstrap-banner__primary"
              onClick={onRetry}
            >
              Retry
            </button>
          )}
          {(phase === 'cancelled' || phase === 'idle') && (
            <button
              type="button"
              className="nrm-bootstrap-banner__primary"
              onClick={onStart}
            >
              Install Missing
            </button>
          )}
          {phase === 'complete' && (
            <button
              type="button"
              className="nrm-bootstrap-banner__primary"
              onClick={onChooseModels}
            >
              Choose Models &amp; Downloads
            </button>
          )}
          <button type="button" onClick={onOpenSystem}>
            Open System
          </button>
          {(phase === 'complete' || phase === 'cancelled' || phase === 'failed') && (
            <button type="button" onClick={onDismiss}>
              Dismiss
            </button>
          )}
        </div>
      </div>

      {error && (
        <p className="nrm-bootstrap-banner__error" role="alert">
          {error}
        </p>
      )}
      {phase === 'restart-required' && recoveryDetail && (
        <p className="nrm-bootstrap-banner__error" role="alert">
          {recoveryDetail}
        </p>
      )}

      {components.length > 0 && (
        <ul className="nrm-bootstrap-banner__list" aria-label="Setup component progress">
          {components.map((entry) => {
            const indeterminate = entry.state === 'installing' && entry.percent === null
            const fillWidth = entry.state === 'done' || entry.state === 'skipped'
              ? 100
              : entry.percent !== null
                ? Math.min(100, Math.max(0, entry.percent))
                : 0
            return (
              <li className="nrm-bootstrap-banner__item" key={entry.id} data-component-id={entry.id}>
                <div className="nrm-bootstrap-banner__item-head">
                  <strong>{entry.label}</strong>
                  <span className="nrm-bootstrap-banner__pill" data-state={entry.state}>
                    {componentStateLabel(entry)}
                  </span>
                </div>
                <span className="nrm-bootstrap-banner__item-meta">
                  {entry.approxSize} · {entry.downloadSummary}
                </span>
                <div
                  className="nrm-bootstrap-banner__track"
                  role="progressbar"
                  aria-label={`${entry.label} progress`}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={indeterminate ? undefined : Math.round(fillWidth)}
                >
                  <div
                    className="nrm-bootstrap-banner__fill"
                    data-state={entry.state}
                    data-indeterminate={indeterminate ? 'true' : 'false'}
                    style={indeterminate ? undefined : { width: `${fillWidth}%` }}
                  />
                </div>
                {entry.error ? (
                  <p className="nrm-bootstrap-banner__item-err">{entry.error}</p>
                ) : entry.message ? (
                  <p className="nrm-bootstrap-banner__item-msg">{entry.message}</p>
                ) : null}
              </li>
            )
          })}
        </ul>
      )}

      <p className="nrm-bootstrap-banner__foot">
        {phase === 'installing'
          ? 'Detailed installer output streams live in the Terminal dock. Downloads are multi-GB; Cancel stops the active download cleanly.'
          : hasNvidiaCudaGpu
            ? `NVIDIA CUDA GPU detected${gpuName ? ` (${gpuName})` : ''} — LTX worker is included automatically with first-launch setup.`
            : 'No NVIDIA CUDA GPU detected before core startup — optional LTX worker can be installed later in System → Runtime & Models.'}
      </p>
    </section>
  )
}

let autoStartAttemptedThisLaunch = false

export interface FirstLaunchBootstrapController {
  desktopApp: boolean
  status: StandaloneBootstrapStatus
  loading: boolean
  installing: boolean
  phase: FirstLaunchBannerPhase
  components: ComponentProgressEntry[]
  computeProfile: ComputeProfile
  setComputeProfile: (profile: ComputeProfile) => void
  gpuDetection: NvidiaGpuDetection
  progressEvent: BootstrapProgressEvent | null
  error: string | null
  recoveryMessage: string | null
  recoveryDetail: string | null
  cancelling: boolean
  dismissed: boolean
  dismiss: () => void
  refreshStatus: () => Promise<void>
  startPlan: (components?: readonly ManagedComponentId[], profileOverride?: ComputeProfile) => Promise<void>
  startSingle: (component: StandaloneComponentId, profileOverride?: ComputeProfile) => Promise<void>
  cancel: () => Promise<void>
  retry: () => Promise<void>
}

export interface UseFirstLaunchBootstrapOptions {
  capabilities?: CapabilitiesProbe
  onConnectionRecovered?: (status: ShellStatus, connection: CoreConnection) => void
}

export function useFirstLaunchBootstrap({
  capabilities,
  onConnectionRecovered,
}: UseFirstLaunchBootstrapOptions = {}): FirstLaunchBootstrapController {
  const desktopApp = isTauri()
  const [status, setStatus] = useState<StandaloneBootstrapStatus>(() => createBrowserPreviewBootstrapStatus())
  const [loading, setLoading] = useState(desktopApp)
  const [installing, setInstalling] = useState(false)
  const [phase, setPhase] = useState<FirstLaunchBannerPhase>('idle')
  const [components, setComponents] = useState<ComponentProgressEntry[]>([])
  const [computeProfile, setComputeProfile] = useState<ComputeProfile>('cuda')
  const [progressEvent, setProgressEvent] = useState<BootstrapProgressEvent | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [recoveryMessage, setRecoveryMessage] = useState<string | null>(null)
  const [recoveryDetail, setRecoveryDetail] = useState<string | null>(null)
  const [cancelling, setCancelling] = useState(false)
  const [dismissed, setDismissed] = useState(false)
  const [webglRenderer, setWebglRenderer] = useState<string | null>(null)

  const mountedRef = useRef(true)
  const cancelRequestedRef = useRef(false)
  const installingRef = useRef(false)
  const onConnectionRecoveredRef = useRef(onConnectionRecovered)
  onConnectionRecoveredRef.current = onConnectionRecovered
  const statusRef = useRef(status)
  statusRef.current = status
  const capabilitiesRef = useRef(capabilities)
  capabilitiesRef.current = capabilities
  const webglRendererRef = useRef<string | null>(null)
  webglRendererRef.current = webglRenderer

  useEffect(() => {
    mountedRef.current = true
    if (desktopApp) {
      const detectedRenderer = probeWebglRenderer()
      webglRendererRef.current = detectedRenderer
      setWebglRenderer(detectedRenderer)
    }
    return () => {
      mountedRef.current = false
    }
  }, [desktopApp])

  const gpuDetection = useMemo(
    () => detectNvidiaCudaGpu(capabilities, webglRenderer),
    [capabilities, webglRenderer],
  )

  const refreshStatus = useCallback(async () => {
    if (!desktopApp) return
    setLoading(true)
    try {
      const nextStatus = await getStandaloneBootstrapStatus()
      if (!mountedRef.current) return
      setStatus(nextStatus)
      statusRef.current = nextStatus
      if (nextStatus.installing && !installingRef.current) {
        setPhase('installing')
      }
    } catch (err) {
      if (!mountedRef.current) return
      setError(errorDetail(err))
    } finally {
      if (mountedRef.current) setLoading(false)
    }
  }, [desktopApp])

  const runRecovery = useCallback(async () => {
    if (mountedRef.current) setPhase('reconnecting')
    const recovery = await recoverCoreConnectionAfterSetup({
      loadShellStatus,
      loadCoreConnection,
      getRuntimeConfig,
      saveRuntimeConfig,
    })
    if (!mountedRef.current) return
    setRecoveryMessage(recovery.message)
    setRecoveryDetail(recovery.detail)
    setPhase(recovery.outcome === 'connected' ? 'complete' : 'restart-required')
    onConnectionRecoveredRef.current?.(recovery.status, recovery.connection)
  }, [])

  const startPlan = useCallback(async (
    requestedComponents?: readonly ManagedComponentId[],
    profileOverride?: ComputeProfile,
  ) => {
    if (!desktopApp || installingRef.current) return
    const currentStatus = statusRef.current
    const detection = detectNvidiaCudaGpu(capabilitiesRef.current, webglRendererRef.current)
    const profile = profileOverride ?? resolveAutoComputeProfile(detection)
    const plan = requestedComponents && requestedComponents.length > 0
      ? [...requestedComponents]
      : buildBootstrapInstallPlan(currentStatus, {
        hasNvidiaCudaGpu: detection.detected,
        profile,
      })
    if (plan.length === 0) return

    writeBootstrapCancelledPreference(false)
    cancelRequestedRef.current = false
    installingRef.current = true
    setInstalling(true)
    setCancelling(false)
    setDismissed(false)
    setError(null)
    setRecoveryMessage(null)
    setRecoveryDetail(null)
    setComputeProfile(profile)
    setPhase('installing')
    setComponents(createInitialComponentProgress(plan, currentStatus, profile))

    let failed = false
    let cancelled = false

    for (const componentId of plan) {
      if (cancelRequestedRef.current) {
        cancelled = true
        setComponents((prev) => markComponentPlanOutcome(prev, componentId, 'cancelled'))
        continue
      }

      setProgressEvent({
        component: componentId,
        stage: 'starting',
        percent: null,
        message: `Starting ${componentId} (${profile.toUpperCase()})…`,
        done: false,
        error: null,
      })
      setComponents((prev) =>
        prev.map((entry) =>
          entry.id === componentId
            ? { ...entry, state: 'installing', stage: 'starting', message: `Starting ${entry.label} (${profile.toUpperCase()})…`, error: null }
            : entry,
        ),
      )

      try {
        const nextStatus = await installStandaloneComponent(componentId, profile)
        statusRef.current = nextStatus
        if (mountedRef.current) setStatus(nextStatus)
        if (cancelRequestedRef.current) {
          cancelled = true
          if (mountedRef.current) {
            setComponents((prev) => markComponentPlanOutcome(prev, componentId, 'cancelled'))
          }
          continue
        }
        if (mountedRef.current) {
          setComponents((prev) => markComponentPlanOutcome(prev, componentId, 'done'))
        }
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err)
        if (cancelRequestedRef.current || isCancellationError(err)) {
          cancelled = true
          writeBootstrapCancelledPreference(true)
          if (mountedRef.current) {
            setComponents((prev) => markComponentPlanOutcome(prev, componentId, 'cancelled'))
          }
        } else {
          failed = true
          if (mountedRef.current) {
            setError(detail)
            setComponents((prev) => markComponentPlanOutcome(prev, componentId, 'failed', detail))
          }
        }
        // Refresh status and stop remaining components
        const remaining = plan.slice(plan.indexOf(componentId) + 1)
        if (cancelled && mountedRef.current) {
          setComponents((prev) => {
            let next = prev
            for (const remId of remaining) {
              next = markComponentPlanOutcome(next, remId, 'cancelled')
            }
            return next
          })
        }
        break
      }
    }

    installingRef.current = false
    if (mountedRef.current) {
      setInstalling(false)
      setCancelling(false)
    }

    try {
      const latestStatus = await getStandaloneBootstrapStatus()
      statusRef.current = latestStatus
      if (mountedRef.current) setStatus(latestStatus)
    } catch {
      // keep last known status
    }

    if (cancelled) {
      if (mountedRef.current) setPhase('cancelled')
      return
    }
    if (failed) {
      if (mountedRef.current) setPhase('failed')
      return
    }

    await runRecovery()
  }, [desktopApp, runRecovery])

  const startSingle = useCallback(async (
    component: StandaloneComponentId,
    profileOverride?: ComputeProfile,
  ) => {
    const profile = profileOverride ?? computeProfile
    if (component === 'all') {
      await startPlan(undefined, profile)
      return
    }
    await startPlan([component], profile)
  }, [computeProfile, startPlan])

  const cancel = useCallback(async () => {
    if (!desktopApp) return
    cancelRequestedRef.current = true
    writeBootstrapCancelledPreference(true)
    setCancelling(true)
    try {
      await cancelStandaloneInstall()
    } catch (err) {
      if (mountedRef.current) {
        setError(errorDetail(err))
        setCancelling(false)
      }
    }
  }, [desktopApp])

  const retry = useCallback(async () => {
    const detection = detectNvidiaCudaGpu(capabilitiesRef.current, webglRendererRef.current)
    const profile = resolveAutoComputeProfile(detection)
    const remaining = buildBootstrapInstallPlan(statusRef.current, {
      hasNvidiaCudaGpu: detection.detected,
      profile,
    })
    await startPlan(remaining.length > 0 ? remaining : undefined, profile)
  }, [startPlan])

  useEffect(() => {
    if (!desktopApp) return
    let active = true
    let unlisten: (() => void) | null = null

    void listenBootstrapProgress((event) => {
      if (!active) return
      setProgressEvent(event)
      setComponents((prev) => applyBootstrapProgressEvent(prev, event))
      if (event.done && !installingRef.current) {
        void getStandaloneBootstrapStatus()
          .then((nextStatus) => {
            if (!active) return
            statusRef.current = nextStatus
            setStatus(nextStatus)
            if (!nextStatus.installing) {
              setPhase(event.error ? (isCancellationError(event.error) ? 'cancelled' : 'failed') : 'complete')
              if (event.error && !isCancellationError(event.error)) setError(event.error)
            }
          })
          .catch(() => undefined)
      }
    }).then((fn) => {
      if (!active) fn()
      else unlisten = fn
    })

    void getStandaloneBootstrapStatus()
      .then((initialStatus) => {
        if (!active) return
        statusRef.current = initialStatus
        setStatus(initialStatus)
        setLoading(false)

        if (initialStatus.installing) {
          const detection = detectNvidiaCudaGpu(
            capabilitiesRef.current,
            webglRendererRef.current ?? probeWebglRenderer(),
          )
          const profile = resolveAutoComputeProfile(detection)
          const activePlan = buildBootstrapInstallPlan(initialStatus, {
            hasNvidiaCudaGpu: detection.detected,
            profile,
          })
          if (activePlan.length > 0) {
            setComponents(createInitialComponentProgress(activePlan, initialStatus, profile))
          }
          setPhase('installing')
          return
        }

        const detection = detectNvidiaCudaGpu(
          capabilitiesRef.current,
          webglRendererRef.current ?? probeWebglRenderer(),
        )
        const profile = resolveAutoComputeProfile(detection)
        const decision = shouldAutoStartBootstrap({
          desktopApp: true,
          status: initialStatus,
          attemptedThisLaunch: autoStartAttemptedThisLaunch,
          userCancelled: readBootstrapCancelledPreference(),
          activeInstall: installingRef.current,
          hasNvidiaCudaGpu: detection.detected,
          profile,
        })
        if (decision.shouldStart) {
          autoStartAttemptedThisLaunch = true
          void startPlan(decision.componentsToInstall, profile)
        } else if (decision.reason === 'user-cancelled') {
          setComponents(createInitialComponentProgress(
            buildBootstrapInstallPlan(initialStatus, { hasNvidiaCudaGpu: detection.detected, profile }),
            initialStatus,
            profile,
          ))
          setPhase('cancelled')
        }
      })
      .catch((err) => {
        if (!active) return
        setLoading(false)
        setError(errorDetail(err))
      })

    return () => {
      active = false
      unlisten?.()
    }
  }, [desktopApp, startPlan])

  return {
    desktopApp,
    status,
    loading,
    installing,
    phase,
    components,
    computeProfile,
    setComputeProfile,
    gpuDetection,
    progressEvent,
    error,
    recoveryMessage,
    recoveryDetail,
    cancelling,
    dismissed,
    dismiss: () => setDismissed(true),
    refreshStatus,
    startPlan,
    startSingle,
    cancel,
    retry,
  }
}

export interface RuntimeSetupCardProps {
  capabilities?: CapabilitiesProbe
  onRuntimeChanged?: () => void
  bootstrap?: FirstLaunchBootstrapController
}

export function RuntimeSetupCard({ capabilities, onRuntimeChanged, bootstrap }: RuntimeSetupCardProps) {
  const desktopApp = isTauri()
  const [config, setConfig] = useState<RuntimeConfigSnapshot | null>(null)
  const [loading, setLoading] = useState(desktopApp)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [messageKind, setMessageKind] = useState<'info' | 'error'>('info')
  const [technicalError, setTechnicalError] = useState<string | null>(null)
  const [localBootstrapStatus, setLocalBootstrapStatus] = useState<StandaloneBootstrapStatus>(() =>
    createBrowserPreviewBootstrapStatus(),
  )
  const [localBootstrapLoading, setLocalBootstrapLoading] = useState(desktopApp && !bootstrap)
  const [localBootstrapBusy, setLocalBootstrapBusy] = useState(false)
  const [localComputeProfile, setLocalComputeProfile] = useState<ComputeProfile>('cuda')
  const [localProgressEvent, setLocalProgressEvent] = useState<BootstrapProgressEvent | null>(null)
  const readiness = getRuntimeReadiness(desktopApp, config, capabilities)

  const bootstrapStatus = bootstrap?.status ?? localBootstrapStatus
  const bootstrapLoading = bootstrap?.loading ?? localBootstrapLoading
  const bootstrapBusy = bootstrap?.installing ?? localBootstrapBusy
  const computeProfile = bootstrap?.computeProfile ?? localComputeProfile
  const setComputeProfile = bootstrap?.setComputeProfile ?? setLocalComputeProfile
  const progressEvent = bootstrap?.progressEvent ?? localProgressEvent

  const refreshBootstrapStatus = useCallback(async () => {
    if (!desktopApp) return
    if (bootstrap) {
      await bootstrap.refreshStatus()
      return
    }
    setLocalBootstrapLoading(true)
    try {
      const status = await getStandaloneBootstrapStatus()
      setLocalBootstrapStatus(status)
    } catch (error) {
      setMessage('Could not check standalone environment status.')
      setMessageKind('error')
      setTechnicalError(errorDetail(error))
    } finally {
      setLocalBootstrapLoading(false)
    }
  }, [bootstrap, desktopApp])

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

    if (bootstrap) {
      return () => {
        current = false
      }
    }

    void getStandaloneBootstrapStatus()
      .then((status) => {
        if (current) setLocalBootstrapStatus(status)
      })
      .catch((error: unknown) => {
        if (!current) return
        setTechnicalError(errorDetail(error))
      })
      .finally(() => {
        if (current) setLocalBootstrapLoading(false)
      })

    let unlisten: (() => void) | null = null
    void listenBootstrapProgress((event) => {
      if (!current) return
      setLocalProgressEvent(event)
      if (event.done) {
        setLocalBootstrapBusy(false)
        void getStandaloneBootstrapStatus()
          .then((status) => {
            if (current) setLocalBootstrapStatus(status)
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
  }, [bootstrap, desktopApp, onRuntimeChanged])

  const startInstall = async (component: StandaloneComponentId) => {
    if (!desktopApp) return
    if (bootstrap) {
      setMessage(null)
      setTechnicalError(null)
      await bootstrap.startSingle(component, computeProfile)
      return
    }
    setLocalBootstrapBusy(true)
    setMessage(null)
    setTechnicalError(null)
    setLocalProgressEvent({
      component,
      stage: 'starting',
      percent: null,
      message: `Starting ${component === 'all' ? 'full standalone environment' : component} installation (${computeProfile.toUpperCase()})…`,
      done: false,
      error: null,
    })
    try {
      const nextStatus = await installStandaloneComponent(component, computeProfile)
      setLocalBootstrapStatus(nextStatus)
      if (!nextStatus.installing) {
        setLocalBootstrapBusy(false)
        onRuntimeChanged?.()
      }
    } catch (error) {
      setLocalBootstrapBusy(false)
      setLocalProgressEvent((current) =>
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
    if (bootstrap) {
      await bootstrap.cancel()
      setMessage('Cancelling active standalone installation…')
      setMessageKind('info')
      return
    }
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
