import type { CoreConnection } from './coreClient'

export type NeMoComponentState = 'available' | 'unavailable' | 'not_applicable' | 'unprobed'
export type LicenseStatus = 'verified' | 'unverified' | 'unknown'
export type VideoAdapterFormat = 'lora' | 'ic_lora'

export interface NeMoComponentStatus {
  state: NeMoComponentState
  available: boolean
  path: string | null
  detail: string | null
  reason: string | null
}

export interface NeMoGpuInfo {
  uuid: string
  name: string
  vramTotalBytes: number | null
  vramFreeBytes: number | null
}

export interface NeMoQLoRAStatus {
  available: false
  workflow: 'qlora'
  runtimeFamily: 'nemo_framework'
  distinctFromNemoRl: true
  documentationUrl: string | null
  reason: string
}

export interface NeMoPrerequisiteReport {
  hostOs: string
  hostPlatform: string
  dockerCli: NeMoComponentStatus
  dockerDaemon: NeMoComponentStatus
  nvidiaContainerRuntime: NeMoComponentStatus
  wsl: NeMoComponentStatus
  nvidiaSmi: NeMoComponentStatus
  nemoRlImage: NeMoComponentStatus
  gpus: NeMoGpuInfo[]
  containerReady: boolean
  localTrainingVerified: false
  qlora: NeMoQLoRAStatus
  blockers: string[]
}

export interface VideoModuleStatus {
  adapterFamily: string
  manifestFormat: string
  verifierAvailable: boolean
  inferenceAvailable: boolean
  trainingAvailable: boolean
  reason: string
}

export type NeMoBackends =
  | { kind: 'list'; items: string[] }
  | { kind: 'map'; entries: Array<{ name: string; configPrefix: string }> }

export interface NeMoModuleStatus {
  adapterFamily: string
  workflowSupport: string[]
  backends: NeMoBackends
  prerequisites: NeMoPrerequisiteReport
  containerPlanAvailable: boolean
  executionAvailable: boolean
  reason: string
}

export interface NeMoFrameworkQLoRAModuleStatus {
  available: false
  distinctFromNemoRl: true
  reason: string
}

export interface LoraModulesStatus {
  video: VideoModuleStatus
  nemoRl: NeMoModuleStatus
  nemoFrameworkQlora: NeMoFrameworkQLoRAModuleStatus
}

export interface BaseModelRef {
  modelId: string
  revision: string
  modelFamily: string
}

export interface AdapterLicense {
  licenseId: string
  status: LicenseStatus
  evidence: string | null
  sourceUrl: string | null
}

export interface SafetensorsSummary {
  fileBytes: number
  headerBytes: number
  tensorCount: number
  dtypes: string[]
  metadataCount: number
  tensorNamesSample: string[]
}

export interface VerifiedVideoAdapter {
  orderIndex: number
  adapterId: string
  displayName: string
  path: string
  sha256: string
  bytes: number
  modelFamily: string
  baseModel: BaseModelRef
  adapterFormat: VideoAdapterFormat
  weightFormat: 'safetensors'
  weight: number
  enabled: boolean
  license: AdapterLicense
  source: string | null
  safetensors: SafetensorsSummary
  verificationState: 'verified'
  weightsLoaded: false
  active: false
  runtimeState: 'validated_not_loaded'
}

export interface VideoAdapterStackDescriptor {
  manifestVersion: 1
  workflow: 'video_restoration'
  baseModel: BaseModelRef
  adapters: VerifiedVideoAdapter[]
  orderedLoraPaths: string[]
  weightsLoaded: false
  active: false
  inferenceBackendAvailable: false
  runtimeState: 'validated_not_loaded'
  runtimeReason: string
  localTrainingAvailable: false
  localTrainingReason: string
}

export interface VerifyVideoAdapterResult {
  descriptor: VideoAdapterStackDescriptor
  inferenceAvailable: false
  reason: string
}

export interface VerifyVideoAdapterInput {
  manifestPath: string
  allowedRoot: string
}

export type LoraClientErrorKind =
  | 'offline'
  | 'endpoint_unavailable'
  | 'api_error'
  | 'invalid_response'
  | 'invalid_input'
  | 'aborted'

export class LoraClientError extends Error {
  readonly kind: LoraClientErrorKind
  readonly status: number | null
  readonly code: string | null

  constructor(
    kind: LoraClientErrorKind,
    message: string,
    options: { status?: number | null; code?: string | null } = {},
  ) {
    super(message)
    this.name = 'LoraClientError'
    this.kind = kind
    this.status = options.status ?? null
    this.code = options.code ?? null
  }
}

const MAX_STRING_LEN = 4096
const MAX_LIST_ITEMS = 64
const MAX_SAFE_TEXT_LEN = 2000
const REQUEST_TIMEOUT_MS = 15_000
const SHA256_RE = /^[0-9a-f]{64}$/i
const URI_SCHEME_RE = /^[A-Za-z][A-Za-z0-9+.-]*:\/\//
const WINDOWS_ABS_RE = /^[A-Za-z]:[\\/]/
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype'])
const VALID_COMPONENT_STATES = new Set<NeMoComponentState>([
  'available',
  'unavailable',
  'not_applicable',
  'unprobed',
])
const VALID_LICENSE_STATUSES = new Set<LicenseStatus>(['verified', 'unverified', 'unknown'])
const VALID_ADAPTER_FORMATS = new Set<VideoAdapterFormat>(['lora', 'ic_lora'])

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function hasControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i)
    if (code < 0x20 || code === 0x7f) return true
  }
  return false
}

function stripControlChars(value: string, maxLen = MAX_SAFE_TEXT_LEN): string {
  let out = ''
  for (let i = 0; i < value.length && out.length < maxLen; i += 1) {
    const code = value.charCodeAt(i)
    out += code >= 0x20 && code !== 0x7f ? value[i] : ' '
  }
  return out.trim()
}

function invalidResponse(message: string): never {
  throw new LoraClientError('invalid_response', message)
}

function requireNonEmptyString(value: unknown, field: string): string {
  if (typeof value !== 'string') invalidResponse(`Invalid response: ${field} must be a string.`)
  if (value.length > MAX_STRING_LEN) invalidResponse(`Invalid response: ${field} exceeds maximum length.`)
  if (hasControlChars(value)) invalidResponse(`Invalid response: ${field} contains control characters.`)
  const trimmed = value.trim()
  if (!trimmed) invalidResponse(`Invalid response: ${field} must not be empty.`)
  return trimmed
}

function optionalNullableString(value: unknown, field: string): string | null {
  if (value === undefined || value === null) return null
  return requireNonEmptyString(value, field)
}

function requireBoolean(value: unknown, field: string): boolean {
  if (typeof value !== 'boolean') invalidResponse(`Invalid response: ${field} must be a boolean.`)
  return value
}

function requireLiteral<T extends string | number | boolean>(value: unknown, expected: T, field: string): T {
  if (value !== expected) {
    invalidResponse(`Invalid response: ${field} must equal ${String(expected)}.`)
  }
  return expected
}

function requireNonNegativeSafeInt(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    invalidResponse(`Invalid response: ${field} must be a non-negative integer.`)
  }
  return value
}

function optionalNullableNonNegativeInt(value: unknown, field: string): number | null {
  if (value === undefined || value === null) return null
  return requireNonNegativeSafeInt(value, field)
}

function requireFiniteWeight(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0 || value > 2) {
    invalidResponse(`Invalid response: ${field} must be a finite number in (0, 2].`)
  }
  return value
}

function requireStringArray(value: unknown, field: string): string[] {
  if (!Array.isArray(value)) invalidResponse(`Invalid response: ${field} must be an array.`)
  if (value.length > MAX_LIST_ITEMS) invalidResponse(`Invalid response: ${field} has too many items.`)
  return value.map((item, index) => requireNonEmptyString(item, `${field}[${index}]`))
}

function requireSafeHttpsUrlOrNull(value: unknown, field: string): string | null {
  const raw = optionalNullableString(value, field)
  if (raw === null) return null
  try {
    const parsed = new URL(raw)
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return null
    return parsed.toString()
  } catch {
    return null
  }
}

function parseComponentStatus(value: unknown, field: string): NeMoComponentStatus {
  if (!isRecord(value)) invalidResponse(`Invalid response: ${field} must be an object.`)
  const state = requireNonEmptyString(value.state, `${field}.state`) as NeMoComponentState
  if (!VALID_COMPONENT_STATES.has(state)) {
    invalidResponse(`Invalid response: ${field}.state is unrecognized.`)
  }
  return {
    state,
    available: requireBoolean(value.available, `${field}.available`),
    path: optionalNullableString(value.path, `${field}.path`),
    detail: optionalNullableString(value.detail, `${field}.detail`),
    reason: optionalNullableString(value.reason, `${field}.reason`),
  }
}

function parseGpuInfo(value: unknown, field: string): NeMoGpuInfo {
  if (!isRecord(value)) invalidResponse(`Invalid response: ${field} must be an object.`)
  return {
    uuid: requireNonEmptyString(value.uuid, `${field}.uuid`),
    name: requireNonEmptyString(value.name, `${field}.name`),
    vramTotalBytes: optionalNullableNonNegativeInt(value.vram_total_bytes, `${field}.vram_total_bytes`),
    vramFreeBytes: optionalNullableNonNegativeInt(value.vram_free_bytes, `${field}.vram_free_bytes`),
  }
}

function parseNeMoQLoRAStatus(value: unknown, field: string): NeMoQLoRAStatus {
  if (!isRecord(value)) invalidResponse(`Invalid response: ${field} must be an object.`)
  return {
    available: requireLiteral(value.available, false, `${field}.available`),
    workflow: requireLiteral(value.workflow, 'qlora', `${field}.workflow`),
    runtimeFamily: requireLiteral(value.runtime_family, 'nemo_framework', `${field}.runtime_family`),
    distinctFromNemoRl: requireLiteral(value.distinct_from_nemo_rl, true, `${field}.distinct_from_nemo_rl`),
    documentationUrl: requireSafeHttpsUrlOrNull(value.documentation_url, `${field}.documentation_url`),
    reason: requireNonEmptyString(value.reason, `${field}.reason`),
  }
}

function parseNeMoPrerequisites(value: unknown, field: string): NeMoPrerequisiteReport {
  if (!isRecord(value)) invalidResponse(`Invalid response: ${field} must be an object.`)
  const rawGpus = value.gpus ?? []
  if (!Array.isArray(rawGpus) || rawGpus.length > MAX_LIST_ITEMS) {
    invalidResponse(`Invalid response: ${field}.gpus must be a bounded array.`)
  }
  return {
    hostOs: requireNonEmptyString(value.host_os, `${field}.host_os`),
    hostPlatform: requireNonEmptyString(value.host_platform, `${field}.host_platform`),
    dockerCli: parseComponentStatus(value.docker_cli, `${field}.docker_cli`),
    dockerDaemon: parseComponentStatus(value.docker_daemon, `${field}.docker_daemon`),
    nvidiaContainerRuntime: parseComponentStatus(
      value.nvidia_container_runtime,
      `${field}.nvidia_container_runtime`,
    ),
    wsl: parseComponentStatus(value.wsl, `${field}.wsl`),
    nvidiaSmi: parseComponentStatus(value.nvidia_smi, `${field}.nvidia_smi`),
    nemoRlImage: parseComponentStatus(value.nemo_rl_image, `${field}.nemo_rl_image`),
    gpus: rawGpus.map((gpu, index) => parseGpuInfo(gpu, `${field}.gpus[${index}]`)),
    containerReady: requireBoolean(value.container_ready, `${field}.container_ready`),
    localTrainingVerified: requireLiteral(
      value.local_training_verified,
      false,
      `${field}.local_training_verified`,
    ),
    qlora: parseNeMoQLoRAStatus(value.qlora, `${field}.qlora`),
    blockers: requireStringArray(value.blockers ?? [], `${field}.blockers`),
  }
}

function parseBackends(value: unknown, field: string): NeMoBackends {
  if (Array.isArray(value)) {
    return { kind: 'list', items: requireStringArray(value, field) }
  }
  if (!isRecord(value)) {
    invalidResponse(`Invalid response: ${field} must be an array or object mapping backend names to strings.`)
  }
  const keys = Object.keys(value)
  if (keys.length > MAX_LIST_ITEMS) {
    invalidResponse(`Invalid response: ${field} has too many entries.`)
  }
  const entries: Array<{ name: string; configPrefix: string }> = []
  for (const key of keys) {
    if (FORBIDDEN_KEYS.has(key)) continue
    entries.push({
      name: requireNonEmptyString(key, `${field} key`),
      configPrefix: requireNonEmptyString(value[key], `${field}.${key}`),
    })
  }
  return { kind: 'map', entries }
}

export function parseLoraModulesResponse(payload: unknown): LoraModulesStatus {
  if (!isRecord(payload)) invalidResponse('Invalid response: expected a JSON object from /api/v1/lora/modules.')

  if (!isRecord(payload.video)) invalidResponse('Invalid response: video must be an object.')
  const video: VideoModuleStatus = {
    adapterFamily: requireNonEmptyString(payload.video.adapter_family, 'video.adapter_family'),
    manifestFormat: requireNonEmptyString(payload.video.manifest_format, 'video.manifest_format'),
    verifierAvailable: requireBoolean(payload.video.verifier_available, 'video.verifier_available'),
    inferenceAvailable: requireBoolean(payload.video.inference_available, 'video.inference_available'),
    trainingAvailable: requireBoolean(payload.video.training_available, 'video.training_available'),
    reason: requireNonEmptyString(payload.video.reason, 'video.reason'),
  }

  if (!isRecord(payload.nemo_rl)) invalidResponse('Invalid response: nemo_rl must be an object.')
  const nemoRl: NeMoModuleStatus = {
    adapterFamily: requireNonEmptyString(payload.nemo_rl.adapter_family, 'nemo_rl.adapter_family'),
    workflowSupport: requireStringArray(payload.nemo_rl.workflow_support, 'nemo_rl.workflow_support'),
    backends: parseBackends(payload.nemo_rl.backends, 'nemo_rl.backends'),
    prerequisites: parseNeMoPrerequisites(payload.nemo_rl.prerequisites, 'nemo_rl.prerequisites'),
    containerPlanAvailable: requireBoolean(
      payload.nemo_rl.container_plan_available,
      'nemo_rl.container_plan_available',
    ),
    executionAvailable: requireBoolean(payload.nemo_rl.execution_available, 'nemo_rl.execution_available'),
    reason: requireNonEmptyString(payload.nemo_rl.reason, 'nemo_rl.reason'),
  }

  if (!isRecord(payload.nemo_framework_qlora)) {
    invalidResponse('Invalid response: nemo_framework_qlora must be an object.')
  }
  const nemoFrameworkQlora: NeMoFrameworkQLoRAModuleStatus = {
    available: requireLiteral(
      payload.nemo_framework_qlora.available,
      false,
      'nemo_framework_qlora.available',
    ),
    distinctFromNemoRl: requireLiteral(
      payload.nemo_framework_qlora.distinct_from_nemo_rl,
      true,
      'nemo_framework_qlora.distinct_from_nemo_rl',
    ),
    reason: requireNonEmptyString(payload.nemo_framework_qlora.reason, 'nemo_framework_qlora.reason'),
  }

  return { video, nemoRl, nemoFrameworkQlora }
}

function parseBaseModelRef(value: unknown, field: string): BaseModelRef {
  if (!isRecord(value)) invalidResponse(`Invalid response: ${field} must be an object.`)
  return {
    modelId: requireNonEmptyString(value.model_id, `${field}.model_id`),
    revision: requireNonEmptyString(value.revision, `${field}.revision`),
    modelFamily: requireNonEmptyString(value.model_family, `${field}.model_family`),
  }
}

function parseLicense(value: unknown, field: string): AdapterLicense {
  if (!isRecord(value)) invalidResponse(`Invalid response: ${field} must be an object.`)
  const status = requireNonEmptyString(value.status, `${field}.status`) as LicenseStatus
  if (!VALID_LICENSE_STATUSES.has(status)) {
    invalidResponse(`Invalid response: ${field}.status is unrecognized.`)
  }
  return {
    licenseId: requireNonEmptyString(value.license_id, `${field}.license_id`),
    status,
    evidence: optionalNullableString(value.evidence, `${field}.evidence`),
    sourceUrl: requireSafeHttpsUrlOrNull(value.source_url, `${field}.source_url`),
  }
}

function parseSafetensorsSummary(value: unknown, field: string): SafetensorsSummary {
  if (!isRecord(value)) invalidResponse(`Invalid response: ${field} must be an object.`)
  const metadataCount = isRecord(value.metadata) ? Object.keys(value.metadata).length : 0
  return {
    fileBytes: requireNonNegativeSafeInt(value.file_bytes, `${field}.file_bytes`),
    headerBytes: requireNonNegativeSafeInt(value.header_bytes, `${field}.header_bytes`),
    tensorCount: requireNonNegativeSafeInt(value.tensor_count, `${field}.tensor_count`),
    dtypes: requireStringArray(value.dtypes, `${field}.dtypes`),
    metadataCount,
    tensorNamesSample: requireStringArray(value.tensor_names_sample ?? [], `${field}.tensor_names_sample`),
  }
}

function parseVerifiedAdapter(value: unknown, field: string): VerifiedVideoAdapter {
  if (!isRecord(value)) invalidResponse(`Invalid response: ${field} must be an object.`)
  const sha256 = requireNonEmptyString(value.sha256, `${field}.sha256`).toLowerCase()
  if (!SHA256_RE.test(sha256)) {
    invalidResponse(`Invalid response: ${field}.sha256 must be a 64-character hex digest.`)
  }
  const adapterFormat = requireNonEmptyString(value.adapter_format, `${field}.adapter_format`) as VideoAdapterFormat
  if (!VALID_ADAPTER_FORMATS.has(adapterFormat)) {
    invalidResponse(`Invalid response: ${field}.adapter_format is unrecognized.`)
  }
  return {
    orderIndex: requireNonNegativeSafeInt(value.order_index, `${field}.order_index`),
    adapterId: requireNonEmptyString(value.adapter_id, `${field}.adapter_id`),
    displayName: requireNonEmptyString(value.display_name, `${field}.display_name`),
    path: requireNonEmptyString(value.path, `${field}.path`),
    sha256,
    bytes: requireNonNegativeSafeInt(value.bytes, `${field}.bytes`),
    modelFamily: requireNonEmptyString(value.model_family, `${field}.model_family`),
    baseModel: parseBaseModelRef(value.base_model, `${field}.base_model`),
    adapterFormat,
    weightFormat: requireLiteral(value.weight_format, 'safetensors', `${field}.weight_format`),
    weight: requireFiniteWeight(value.weight, `${field}.weight`),
    enabled: requireBoolean(value.enabled, `${field}.enabled`),
    license: parseLicense(value.license, `${field}.license`),
    source: optionalNullableString(value.source, `${field}.source`),
    safetensors: parseSafetensorsSummary(value.safetensors, `${field}.safetensors`),
    verificationState: requireLiteral(value.verification_state, 'verified', `${field}.verification_state`),
    weightsLoaded: requireLiteral(value.weights_loaded, false, `${field}.weights_loaded`),
    active: requireLiteral(value.active, false, `${field}.active`),
    runtimeState: requireLiteral(value.runtime_state, 'validated_not_loaded', `${field}.runtime_state`),
  }
}

export function parseVerifyVideoAdapterResponse(payload: unknown): VerifyVideoAdapterResult {
  if (!isRecord(payload)) {
    invalidResponse('Invalid response: expected a JSON object from /api/v1/video-adapters/verify.')
  }
  if (!isRecord(payload.descriptor)) {
    invalidResponse('Invalid response: descriptor must be an object.')
  }
  const d = payload.descriptor
  if (!Array.isArray(d.adapters) || d.adapters.length > MAX_LIST_ITEMS) {
    invalidResponse('Invalid response: descriptor.adapters must be a bounded array.')
  }
  const adapters = d.adapters
    .map((entry, index) => parseVerifiedAdapter(entry, `descriptor.adapters[${index}]`))
    .sort((a, b) => a.orderIndex - b.orderIndex)

  const seenIndices = new Set<number>()
  const seenIds = new Set<string>()
  for (const adapter of adapters) {
    if (seenIndices.has(adapter.orderIndex)) {
      invalidResponse('Invalid response: descriptor.adapters contains duplicate order_index values.')
    }
    if (seenIds.has(adapter.adapterId)) {
      invalidResponse('Invalid response: descriptor.adapters contains duplicate adapter_id values.')
    }
    seenIndices.add(adapter.orderIndex)
    seenIds.add(adapter.adapterId)
  }

  return {
    descriptor: {
      manifestVersion: requireLiteral(d.manifest_version, 1, 'descriptor.manifest_version'),
      workflow: requireLiteral(d.workflow, 'video_restoration', 'descriptor.workflow'),
      baseModel: parseBaseModelRef(d.base_model, 'descriptor.base_model'),
      adapters,
      orderedLoraPaths: requireStringArray(d.ordered_lora_paths ?? [], 'descriptor.ordered_lora_paths'),
      weightsLoaded: requireLiteral(d.weights_loaded, false, 'descriptor.weights_loaded'),
      active: requireLiteral(d.active, false, 'descriptor.active'),
      inferenceBackendAvailable: requireLiteral(
        d.inference_backend_available,
        false,
        'descriptor.inference_backend_available',
      ),
      runtimeState: requireLiteral(d.runtime_state, 'validated_not_loaded', 'descriptor.runtime_state'),
      runtimeReason: requireNonEmptyString(d.runtime_reason, 'descriptor.runtime_reason'),
      localTrainingAvailable: requireLiteral(
        d.local_training_available,
        false,
        'descriptor.local_training_available',
      ),
      localTrainingReason: requireNonEmptyString(d.local_training_reason, 'descriptor.local_training_reason'),
    },
    inferenceAvailable: requireLiteral(payload.inference_available, false, 'inference_available'),
    reason: requireNonEmptyString(payload.reason, 'reason'),
  }
}

export function validateLocalInputPath(raw: string, label: string): string {
  const trimmed = raw.trim()
  if (!trimmed) {
    throw new LoraClientError('invalid_input', `${label} is required.`)
  }
  if (trimmed.length > MAX_STRING_LEN) {
    throw new LoraClientError('invalid_input', `${label} is too long.`)
  }
  if (hasControlChars(trimmed)) {
    throw new LoraClientError('invalid_input', `${label} must not contain control characters.`)
  }
  if (trimmed.startsWith('\\\\') || trimmed.startsWith('//') || URI_SCHEME_RE.test(trimmed)) {
    throw new LoraClientError('invalid_input', `${label} must be a local absolute path, not a network share or URI.`)
  }
  const isAbsolute = WINDOWS_ABS_RE.test(trimmed) || trimmed.startsWith('/')
  if (!isAbsolute) {
    throw new LoraClientError('invalid_input', `${label} must be an absolute local path.`)
  }
  const segments = trimmed.split(/[\\/]+/)
  if (segments.some((segment) => segment === '..')) {
    throw new LoraClientError('invalid_input', `${label} must not contain parent traversal segments (..).`)
  }
  return trimmed
}

function resolveApiBase(connection: CoreConnection): string {
  if (
    !connection.connected ||
    typeof connection.port !== 'number' ||
    !Number.isInteger(connection.port) ||
    connection.port < 1 ||
    connection.port > 65535 ||
    !connection.sessionToken
  ) {
    throw new LoraClientError('offline', connection.statusMessage || 'Core API is offline.')
  }
  return `http://127.0.0.1:${connection.port}`
}

function extractApiError(payload: unknown, status: number): { code: string | null; message: string } {
  const errorObj = isRecord(payload) && isRecord(payload.error) ? payload.error : payload
  const code = isRecord(errorObj) && typeof errorObj.code === 'string'
    ? stripControlChars(errorObj.code, 80) || null
    : null
  const message = isRecord(errorObj) && typeof errorObj.message === 'string'
    ? stripControlChars(errorObj.message) || `Core request failed (${status}).`
    : `Core request failed (${status}).`
  return { code, message }
}

async function loraRequest(
  connection: CoreConnection,
  path: string,
  init: RequestInit = {},
): Promise<unknown> {
  const base = resolveApiBase(connection)
  const controller = new AbortController()
  const timeoutId = globalThis.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS)
  const externalSignal = init.signal

  const onExternalAbort = () => controller.abort()
  if (externalSignal) {
    if (externalSignal.aborted) {
      globalThis.clearTimeout(timeoutId)
      throw new LoraClientError('aborted', 'Request cancelled.')
    }
    externalSignal.addEventListener('abort', onExternalAbort, { once: true })
  }

  try {
    let response: Response
    try {
      response = await fetch(`${base}${path}`, {
        ...init,
        signal: controller.signal,
        headers: {
          Accept: 'application/json',
          ...(init.body === undefined ? {} : { 'Content-Type': 'application/json' }),
          Authorization: `Bearer ${connection.sessionToken}`,
          ...init.headers,
        },
      })
    } catch (error) {
      if (externalSignal?.aborted) {
        throw new LoraClientError('aborted', 'Request cancelled.')
      }
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new LoraClientError('offline', 'Core API did not respond in time (API may be offline).')
      }
      throw new LoraClientError('offline', 'Could not reach the local core API. Verify nirmal-core is running.')
    }

    const payload = await response.json().catch(() => {
      // The body read shares the request timeout; a timeout here means the core stalled, not that it sent bad JSON.
      if (externalSignal?.aborted) throw new LoraClientError('aborted', 'Request cancelled.')
      if (controller.signal.aborted) {
        throw new LoraClientError('offline', 'Core API did not respond in time (API may be offline).')
      }
      return undefined
    }) as unknown
    if (!response.ok) {
      const { code, message } = extractApiError(payload, response.status)
      if (response.status === 404 || response.status === 405 || response.status === 501) {
        throw new LoraClientError(
          'endpoint_unavailable',
          `This core build does not expose ${path} (HTTP ${response.status}).`,
          { status: response.status, code },
        )
      }
      throw new LoraClientError('api_error', message, { status: response.status, code })
    }
    if (payload === undefined) {
      invalidResponse(`Invalid response: ${path} returned non-JSON content.`)
    }
    return payload
  } finally {
    globalThis.clearTimeout(timeoutId)
    if (externalSignal) {
      externalSignal.removeEventListener('abort', onExternalAbort)
    }
  }
}

export async function fetchLoraModules(
  connection: CoreConnection,
  options: { signal?: AbortSignal } = {},
): Promise<LoraModulesStatus> {
  const payload = await loraRequest(connection, '/api/v1/lora/modules', {
    method: 'GET',
    signal: options.signal,
  })
  return parseLoraModulesResponse(payload)
}

export async function verifyVideoAdapterManifest(
  connection: CoreConnection,
  input: VerifyVideoAdapterInput,
  options: { signal?: AbortSignal } = {},
): Promise<VerifyVideoAdapterResult> {
  const manifestPath = validateLocalInputPath(input.manifestPath, 'Manifest path')
  const allowedRoot = validateLocalInputPath(input.allowedRoot, 'Allowed root directory')
  const payload = await loraRequest(connection, '/api/v1/video-adapters/verify', {
    method: 'POST',
    body: JSON.stringify({
      manifest_path: manifestPath,
      allowed_root: allowedRoot,
    }),
    signal: options.signal,
  })
  return parseVerifyVideoAdapterResponse(payload)
}

export function formatBytes(bytes: number | null): string {
  if (bytes === null || !Number.isFinite(bytes) || bytes < 0) return '—'
  if (bytes < 1024) return `${bytes} B`
  const units = ['KiB', 'MiB', 'GiB', 'TiB']
  let value = bytes
  let unitIndex = -1
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024
    unitIndex += 1
  }
  return `${value.toFixed(value >= 10 ? 1 : 2)} ${units[unitIndex]}`
}

export function shortDigest(sha256: string): string {
  if (sha256.length <= 16) return sha256
  return `${sha256.slice(0, 12)}…${sha256.slice(-8)}`
}
