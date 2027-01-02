/**
 * Strict validation helpers for local output paths before display as openable
 * artifacts or invoking any desktop file opener.
 *
 * Rules mirror `nirmal-core/nirmal/core/models_v2.py` (`_absolute_local_path`),
 * `store.py` (`publish_job_part`), and `src-tauri/src/upscale_picker.rs`.
 */

import { isValidLocalAbsolutePath } from '../../lib/upscaleApiV2.ts';
import { isTauri } from '@tauri-apps/api/core';
import { inspectUpscaleSourcePath } from '../../lib/upscalePicker.ts';
import type { JobPartView, PartialOutputView } from './types.ts';

const SHA256_RE = /^[0-9a-f]{64}$/i;
const WINDOWS_RESERVED_NAME_RE = /^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?$/i;
const CONTROL_CHAR_RE = /[\x00-\x1f]/;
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
  '.mpg',
  '.mpeg',
  '.vob',
  '.flv',
  '.png',
  '.jpg',
  '.jpeg',
  '.webp',
  '.bmp',
  '.tif',
  '.tiff',
]);

export type OutputPathValidationResult =
  | { valid: true; normalizedPath: string; note: string }
  | { valid: false; reason: string };

export type OutputPathValidationOptions = {
  sourceInputPath?: string | null;
  allowedRoot?: string | null;
  /** When true, missing/null `allowedRoot` fails closed instead of skipping containment. */
  requireAllowedRoot?: boolean;
};

function hasUriScheme(value: string): boolean {
  return /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(value);
}

function isWindowsDrivePath(value: string): boolean {
  return /^[a-zA-Z]:[\\/]/.test(value);
}

function hasIllegalColon(value: string, allowDriveColon: boolean): boolean {
  if (!allowDriveColon) return value.includes(':');
  return value.slice(2).includes(':');
}

function hasAllowedMediaExtension(path: string): boolean {
  const lower = path.toLowerCase();
  const dotIndex = lower.lastIndexOf('.');
  const slashIndex = Math.max(lower.lastIndexOf('/'), lower.lastIndexOf('\\'));
  if (dotIndex <= slashIndex) return false;
  return ALLOWED_MEDIA_EXTENSIONS.has(lower.slice(dotIndex));
}

function validateSegment(segment: string): string | null {
  if (segment === '') return 'contains an empty path segment.';
  if (segment === '.' || segment === '..') return 'contains a dot or traversal segment.';
  if (segment.endsWith('.') || segment.endsWith(' ')) {
    return 'contains a segment ending in a dot or space.';
  }
  if (WINDOWS_RESERVED_NAME_RE.test(segment)) {
    return `contains reserved Windows device name "${segment}".`;
  }
  return null;
}

function splitAbsolutePath(value: string): { isWindows: boolean; prefix: string; rest: string } | null {
  if (isWindowsDrivePath(value)) {
    return {
      isWindows: true,
      prefix: `${value.slice(0, 2)}\\`,
      rest: value.slice(3),
    };
  }
  if (value.startsWith('/')) {
    return {
      isWindows: false,
      prefix: '/',
      rest: value.slice(1),
    };
  }
  return null;
}

/** Validate and normalize an absolute local root directory while preserving `C:\` and `/`. */
function validateAndNormalizeRoot(root: string): { valid: true; normalizedRoot: string } | { valid: false; reason: string } {
  if (typeof root !== 'string' || root.length === 0 || root.trim().length === 0) {
    return { valid: false, reason: 'Output root is missing.' };
  }
  if (root !== root.trim()) {
    return { valid: false, reason: 'Output root must not have leading or trailing whitespace.' };
  }
  if (CONTROL_CHAR_RE.test(root)) {
    return { valid: false, reason: 'Output root contains invalid control characters.' };
  }
  if (hasUriScheme(root)) {
    return { valid: false, reason: 'URI schemes are not allowed for output roots.' };
  }
  if (root.startsWith('\\\\') || root.startsWith('//')) {
    return { valid: false, reason: 'UNC and network output roots are not allowed.' };
  }
  if (!isValidLocalAbsolutePath(root)) {
    return { valid: false, reason: 'Output root must be a valid absolute local path.' };
  }
  const split = splitAbsolutePath(root);
  if (!split) {
    return { valid: false, reason: 'Output root must be a valid absolute local path.' };
  }
  if (hasIllegalColon(root, split.isWindows)) {
    return { valid: false, reason: 'Output root contains an invalid colon character.' };
  }
  // Allow a single trailing separator on a directory root, while rejecting repeated separators.
  const sep = split.isWindows ? '\\' : '/';
  let rest = split.rest;
  if (rest.startsWith('\\') || rest.startsWith('/')) {
    return { valid: false, reason: 'Output root contains a repeated separator.' };
  }
  if (rest.length > 0 && (rest.endsWith('\\') || rest.endsWith('/'))) {
    rest = rest.slice(0, -1);
  }
  if (rest.length === 0) {
    return { valid: true, normalizedRoot: split.prefix };
  }
  const segments = rest.split(/[\\/]/);
  for (const segment of segments) {
    const issue = validateSegment(segment);
    if (issue) return { valid: false, reason: `Output root ${issue}` };
  }
  return { valid: true, normalizedRoot: `${split.prefix}${segments.join(sep)}` };
}

/** Normalize `.` and repeated separators before comparing paths while preserving `C:\` and `/`. */
function comparablePathKey(path: string): string {
  const split = splitAbsolutePath(path);
  if (!split) {
    return path.replace(/\\/g, '/').replace(/\/+/g, '/').replace(/\/+$/, '');
  }
  const sep = split.isWindows ? '\\' : '/';
  const normalizedSegments = split.rest
    .split(/[\\/]/)
    .filter((segment) => segment !== '' && segment !== '.');
  const joined = normalizedSegments.length === 0
    ? split.prefix
    : `${split.prefix}${normalizedSegments.join(sep)}`;
  return split.isWindows ? joined.toLowerCase() : joined;
}

function isWithinRoot(candidate: string, root: string): boolean {
  const cKey = comparablePathKey(candidate);
  const rKey = comparablePathKey(root);
  if (cKey === rKey) return false;
  const separator = isWindowsDrivePath(rKey) ? '\\' : '/';
  const normalizedRoot = rKey.endsWith(separator) ? rKey : `${rKey}${separator}`;
  return cKey.startsWith(normalizedRoot);
}

/** Validate an absolute local output file path lexically (no filesystem access). */
export function validateLocalOutputFilePath(
  path: string | null | undefined,
  options: OutputPathValidationOptions = {},
): OutputPathValidationResult {
  if (typeof path !== 'string' || path.length === 0 || path.trim().length === 0) {
    return { valid: false, reason: 'Output path is missing.' };
  }
  if (path !== path.trim()) {
    return { valid: false, reason: 'Output path must not have leading or trailing whitespace.' };
  }
  if (CONTROL_CHAR_RE.test(path)) {
    return { valid: false, reason: 'Output path contains a null byte or control character.' };
  }
  if (hasUriScheme(path)) {
    return { valid: false, reason: 'URI schemes are not allowed for local output files.' };
  }
  if (path.startsWith('\\\\') || path.startsWith('//')) {
    return { valid: false, reason: 'UNC and network paths are not allowed.' };
  }
  if (!isValidLocalAbsolutePath(path)) {
    return { valid: false, reason: 'Output path must be an absolute local path without traversal segments.' };
  }
  const split = splitAbsolutePath(path);
  if (!split) {
    return { valid: false, reason: 'Output path must be an absolute local path without traversal segments.' };
  }
  if (hasIllegalColon(path, split.isWindows)) {
    return { valid: false, reason: 'Output path contains an invalid colon or alternate data stream specifier.' };
  }
  if (split.rest.length === 0) {
    return { valid: false, reason: 'Output path must point to a file, not a root directory.' };
  }
  const segments = split.rest.split(/[\\/]/);
  for (const segment of segments) {
    const issue = validateSegment(segment);
    if (issue) return { valid: false, reason: `Output path ${issue}` };
  }
  if (!hasAllowedMediaExtension(path)) {
    return { valid: false, reason: 'Output path does not have a supported media file extension.' };
  }
  if (options.sourceInputPath && comparablePathKey(path) === comparablePathKey(options.sourceInputPath)) {
    return { valid: false, reason: 'Output path matches the source input path and cannot be opened as an output.' };
  }
  if (options.allowedRoot !== undefined && options.allowedRoot !== null) {
    const rootCheck = validateAndNormalizeRoot(options.allowedRoot);
    if (!rootCheck.valid) {
      return { valid: false, reason: `Configured job output root is invalid: ${rootCheck.reason}` };
    }
    if (!isWithinRoot(path, rootCheck.normalizedRoot)) {
      return { valid: false, reason: 'Output path is outside the configured job output root.' };
    }
  } else if (options.requireAllowedRoot) {
    return { valid: false, reason: 'Job output root is not yet confirmed; containment cannot be verified.' };
  }
  return { valid: true, normalizedPath: path, note: 'Lexical local path check passed.' };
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
  if (typeof relpath !== 'string' || relpath.length === 0 || relpath.trim().length === 0) {
    return { valid: false, reason: 'Part relative path is missing.' };
  }
  if (relpath !== relpath.trim()) {
    return { valid: false, reason: 'Part path must not have leading or trailing whitespace.' };
  }
  if (CONTROL_CHAR_RE.test(relpath)) {
    return { valid: false, reason: 'Part path contains a null byte or control character.' };
  }
  if (hasUriScheme(relpath)) {
    return { valid: false, reason: 'URI schemes are not allowed in part paths.' };
  }
  if (relpath.includes(':')) {
    return { valid: false, reason: 'Part path contains an invalid colon or alternate data stream specifier.' };
  }
  if (relpath.startsWith('\\') || relpath.startsWith('/')) {
    return { valid: false, reason: 'Part output_relpath must be relative to the configured job root.' };
  }
  const segments = relpath.split(/[\\/]/);
  for (const segment of segments) {
    const issue = validateSegment(segment);
    if (issue) return { valid: false, reason: `Part path ${issue}` };
  }
  if (typeof root !== 'string') {
    return { valid: false, reason: 'Job output root is missing or invalid; part path cannot be resolved safely.' };
  }
  const rootCheck = validateAndNormalizeRoot(root);
  if (!rootCheck.valid) {
    return { valid: false, reason: `Job output root is invalid; part path cannot be resolved safely. ${rootCheck.reason}` };
  }
  const separator = isWindowsDrivePath(rootCheck.normalizedRoot) ? '\\' : '/';
  const cleanRel = segments.join(separator);
  const combined = rootCheck.normalizedRoot.endsWith(separator)
    ? `${rootCheck.normalizedRoot}${cleanRel}`
    : `${rootCheck.normalizedRoot}${separator}${cleanRel}`;
  return validateLocalOutputFilePath(combined, {
    sourceInputPath,
    allowedRoot: rootCheck.normalizedRoot,
    requireAllowedRoot: true,
  });
}

/** Validate that a partial output is both media-verified and path-safe. */
export function validateVerifiedPartialOutput(
  partial: PartialOutputView | null | undefined,
  options: OutputPathValidationOptions = {},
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
  options: OutputPathValidationOptions = {},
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
