/**
 * Strict validation helpers for local output paths before display as openable
 * artifacts or invoking any desktop file opener.
 *
 * Rules mirror `nirmal-core/nirmal/core/models_v2.py` (`_absolute_local_path`),
 * `store.py` (`publish_job_part`), and `src-tauri/src/upscale_picker.rs`.
 */

import { isTauri } from '@tauri-apps/api/core';
import { isValidLocalAbsolutePath } from '../../lib/upscaleApiV2';
import { inspectUpscaleSourcePath } from '../../lib/upscalePicker';
import type { JobPartView, PartialOutputView } from './types';

const SHA256_RE = /^[0-9a-f]{64}$/i;
const ALLOWED_MEDIA_EXTENSIONS = new Set([
  '.mp4',
  '.mkv',
  '.mov',
  '.avi',
  '.webm',
  '.m4v',
  '.ts',
  '.m2ts',
  '.wmv',
]);

export type OutputPathValidationResult =
  | { valid: true; normalizedPath: string; note: string }
  | { valid: false; reason: string };

function hasUriScheme(value: string): boolean {
  return /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(value);
}

function hasAllowedMediaExtension(path: string): boolean {
  const lower = path.toLowerCase();
  const dotIndex = lower.lastIndexOf('.');
  const slashIndex = Math.max(lower.lastIndexOf('/'), lower.lastIndexOf('\\'));
  if (dotIndex <= slashIndex) return false;
  return ALLOWED_MEDIA_EXTENSIONS.has(lower.slice(dotIndex));
}

function comparablePathKey(path: string): string {
  const unified = path.replace(/\//g, '\\').replace(/\\+$/, '');
  return /^[a-zA-Z]:/.test(unified) ? unified.toLowerCase() : path.replace(/\/+$/, '');
}

function isWithinRoot(candidate: string, root: string): boolean {
  const cKey = comparablePathKey(candidate);
  const rKey = comparablePathKey(root);
  if (cKey === rKey) return false;
  const separator = /^[a-zA-Z]:/.test(rKey) ? '\\' : '/';
  const normalizedRoot = rKey.endsWith(separator) ? rKey : `${rKey}${separator}`;
  return cKey.startsWith(normalizedRoot);
}

/** Validate an absolute local output file path lexically (no filesystem access). */
export function validateLocalOutputFilePath(
  path: string | null | undefined,
  options: { sourceInputPath?: string | null; allowedRoot?: string | null } = {},
): OutputPathValidationResult {
  if (typeof path !== 'string' || path.trim().length === 0) {
    return { valid: false, reason: 'Output path is missing.' };
  }
  const trimmed = path.trim();
  if (trimmed.includes('\0')) {
    return { valid: false, reason: 'Output path contains a null byte.' };
  }
  if (hasUriScheme(trimmed)) {
    return { valid: false, reason: 'URI schemes are not allowed for local output files.' };
  }
  if (trimmed.startsWith('\\\\') || trimmed.startsWith('//')) {
    return { valid: false, reason: 'UNC and network paths are not allowed.' };
  }
  if (!isValidLocalAbsolutePath(trimmed)) {
    return { valid: false, reason: 'Output path must be an absolute local path without traversal segments.' };
  }
  if (!hasAllowedMediaExtension(trimmed)) {
    return { valid: false, reason: 'Output path does not have a supported video file extension.' };
  }
  if (options.sourceInputPath && comparablePathKey(trimmed) === comparablePathKey(options.sourceInputPath)) {
    return { valid: false, reason: 'Output path matches the source input path and cannot be opened as an output.' };
  }
  if (options.allowedRoot && isValidLocalAbsolutePath(options.allowedRoot)) {
    if (!isWithinRoot(trimmed, options.allowedRoot)) {
      return { valid: false, reason: 'Output path is outside the configured job output root.' };
    }
  }
  return { valid: true, normalizedPath: trimmed, note: 'Lexical local path check passed.' };
}

/**
 * Resolve and validate a relative part path (`output_relpath`) strictly inside
 * the job's configured root (`temp_root ?? output_root`).
 */
export function resolveAndValidatePartPath(
  relpath: string | null | undefined,
  root: string | null | undefined,
  sourceInputPath?: string | null,
): OutputPathValidationResult {
  if (typeof relpath !== 'string' || relpath.trim().length === 0) {
    return { valid: false, reason: 'Part relative path is missing.' };
  }
  const trimmedRel = relpath.trim();
  if (trimmedRel.includes('\0')) {
    return { valid: false, reason: 'Part path contains a null byte.' };
  }
  if (hasUriScheme(trimmedRel)) {
    return { valid: false, reason: 'URI schemes are not allowed in part paths.' };
  }
  if (/^[a-zA-Z]:/.test(trimmedRel) || trimmedRel.startsWith('\\') || trimmedRel.startsWith('/')) {
    return { valid: false, reason: 'Part output_relpath must be relative to the configured job root.' };
  }
  const segments = trimmedRel.split(/[\\/]/);
  if (segments.some((segment) => segment === '' || segment === '.' || segment === '..')) {
    return { valid: false, reason: 'Part path contains invalid or traversal segments.' };
  }
  if (typeof root !== 'string' || !isValidLocalAbsolutePath(root.trim())) {
    return { valid: false, reason: 'Job output root is missing or invalid; part path cannot be resolved safely.' };
  }
  const trimmedRoot = root.trim();
  const separator = /^[a-zA-Z]:/.test(trimmedRoot) ? '\\' : '/';
  const cleanRoot = trimmedRoot.replace(/[\\/]+$/, '');
  const cleanRel = segments.join(separator);
  const combined = `${cleanRoot}${separator}${cleanRel}`;
  return validateLocalOutputFilePath(combined, {
    sourceInputPath,
    allowedRoot: cleanRoot,
  });
}

/** Validate that a partial output is both media-verified and path-safe. */
export function validateVerifiedPartialOutput(
  partial: PartialOutputView | null | undefined,
  options: { sourceInputPath?: string | null; allowedRoot?: string | null } = {},
): OutputPathValidationResult {
  if (!partial) return { valid: false, reason: 'No partial output has been published.' };
  if (!partial.verified) {
    return { valid: false, reason: 'Partial output has not passed backend media verification.' };
  }
  if (partial.verification_verdict !== null && partial.verification_verdict !== 'pass') {
    return { valid: false, reason: `Partial output verification verdict is "${partial.verification_verdict}".` };
  }
  if (partial.playable === false) {
    return { valid: false, reason: 'Partial output is marked non-playable by the backend verifier.' };
  }
  return validateLocalOutputFilePath(partial.output_path, options);
}

/** Validate that a committed part is atomically verified and path-safe. */
export function validateVerifiedPartOutput(
  part: JobPartView,
  options: { root?: string | null; sourceInputPath?: string | null } = {},
): OutputPathValidationResult {
  if (part.state !== 'ready' && part.state !== 'partial_ready') {
    return { valid: false, reason: `Part is in state "${part.state}", not verified ready.` };
  }
  if (!part.sha256 || !SHA256_RE.test(part.sha256)) {
    return { valid: false, reason: 'Part is missing a valid SHA-256 content hash.' };
  }
  if (part.frame_count === null || !Number.isSafeInteger(part.frame_count) || part.frame_count <= 0) {
    return { valid: false, reason: 'Part is missing a positive verified frame count.' };
  }
  if (!part.verification_result || part.verification_result.verdict !== 'pass' || part.verification_result.playable === false) {
    return { valid: false, reason: 'Part has not passed backend playability verification.' };
  }
  return resolveAndValidatePartPath(part.output_relpath, options.root, options.sourceInputPath);
}

/**
 * Full pre-open verification combining lexical checks with the Tauri desktop
 * shell's non-following metadata inspection (`inspect_upscale_source_path`).
 */
export async function verifyLocalOutputBeforeOpen(
  path: string,
  options: { sourceInputPath?: string | null; allowedRoot?: string | null } = {},
): Promise<OutputPathValidationResult> {
  const lexical = validateLocalOutputFilePath(path, options);
  if (!lexical.valid) return lexical;

  if (!isTauri()) {
    return {
      valid: false,
      reason: 'Desktop shell file verification is unavailable in browser preview. Copy the path instead.',
    };
  }

  const inspection = await inspectUpscaleSourcePath(lexical.normalizedPath);
  if (inspection.is_reparse_point) {
    return { valid: false, reason: inspection.note ?? 'Refusing to open a symlink or Windows reparse point.' };
  }
  if (!inspection.is_absolute || inspection.kind === 'invalid') {
    return { valid: false, reason: inspection.note ?? 'Local path failed desktop shell validation.' };
  }
  if (!inspection.exists || inspection.kind === 'missing') {
    return { valid: false, reason: inspection.note ?? 'Verified output file does not exist on disk.' };
  }
  if (inspection.kind !== 'file') {
    return { valid: false, reason: `Expected a regular file, but found a ${inspection.kind}.` };
  }
  return {
    valid: true,
    normalizedPath: lexical.normalizedPath,
    note: 'Verified regular local file with no symlink/reparse components.',
  };
}
