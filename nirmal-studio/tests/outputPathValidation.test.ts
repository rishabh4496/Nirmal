import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  resolveAndValidatePartPath,
  validateLocalOutputFilePath,
  validateVerifiedPartialOutput,
  validateVerifiedPartOutput,
} from '../src/components/upscale/outputPathValidation.ts'
import type { JobPartView, PartialOutputView } from '../src/components/upscale/types.ts'

const VALID_SHA = 'a'.repeat(64)

describe('outputPathValidation', () => {
  it('accepts valid Windows and POSIX output paths inside allowedRoot', () => {
    const win = validateLocalOutputFilePath('C:\\out\\result.mp4', {
      allowedRoot: 'C:\\out',
      sourceInputPath: 'C:\\in\\source.mp4',
      requireAllowedRoot: true,
    })
    assert.equal(win.valid, true)

    const posix = validateLocalOutputFilePath('/var/out/result.mkv', {
      allowedRoot: '/var/out/',
      sourceInputPath: '/var/in/source.mkv',
      requireAllowedRoot: true,
    })
    assert.equal(posix.valid, true)
  })

  it('preserves C:\\ and / root separators for containment and part resolution', () => {
    const winRoot = resolveAndValidatePartPath('parts/p0.mkv', 'C:\\', 'C:\\in\\src.mkv')
    assert.equal(winRoot.valid, true)
    if (winRoot.valid) assert.equal(winRoot.normalizedPath, 'C:\\parts\\p0.mkv')

    const posixRoot = resolveAndValidatePartPath('parts/p0.mkv', '/', '/in/src.mkv')
    assert.equal(posixRoot.valid, true)
    if (posixRoot.valid) assert.equal(posixRoot.normalizedPath, '/parts/p0.mkv')

    assert.equal(validateLocalOutputFilePath('C:\\result.mp4', { allowedRoot: 'C:\\' }).valid, true)
    assert.equal(validateLocalOutputFilePath('/result.mp4', { allowedRoot: '/' }).valid, true)
  })

  it('fails closed on missing or invalid allowedRoot', () => {
    for (const badRoot of ['', '   ', 'relative/out', 'C:relative', '\\\\server\\share', '//server/share', 'C:\\\\', 'C:\\out\\..\\evil', 'C:\\CON\\out', 'file:///C:/out']) {
      const res = validateLocalOutputFilePath('C:\\out\\file.mp4', { allowedRoot: badRoot })
      assert.equal(res.valid, false, `Expected allowedRoot ${JSON.stringify(badRoot)} to fail closed`)
    }

    assert.equal(validateLocalOutputFilePath('C:\\out\\file.mp4', { allowedRoot: null, requireAllowedRoot: true }).valid, false)
    assert.equal(validateLocalOutputFilePath('C:\\out\\file.mp4', { requireAllowedRoot: true }).valid, false)
  })

  it('rejects traversal, UNC, URI schemes, control chars, ADS, and illegal colons', () => {
    const badPaths = [
      'C:\\out\\..\\escape.mp4',
      'C:\\out\\.\\file.mp4',
      '/out/../escape.mp4',
      '/out/./file.mp4',
      '\\\\server\\share\\file.mp4',
      '//server/share/file.mp4',
      'file:///C:/out/file.mp4',
      'http://example.com/file.mp4',
      'file:file.mp4',
      'C:\\out\\file.mp4:Zone.Identifier',
      'C:\\out:bad\\file.mp4',
      '/out/file:stream.mp4',
      'C:\\out\\file\0.mp4',
      'C:\\out\\file\n.mp4',
    ]
    for (const bad of badPaths) {
      assert.equal(validateLocalOutputFilePath(bad).valid, false, `Expected ${JSON.stringify(bad)} to be rejected`)
    }
  })

  it('rejects whitespace padding, trailing dots/spaces, empty segments, and Windows reserved device names', () => {
    const badPaths = [
      ' C:\\out\\file.mp4',
      'C:\\out\\file.mp4 ',
      'C:\\out\\\\file.mp4',
      '/out//file.mp4',
      'C:\\out\\dir.\\file.mp4',
      'C:\\out\\dir \\file.mp4',
      'C:\\out\\file.mp4.',
      'C:\\out\\file.mp4 ',
      'C:\\',
      '/',
      'C:\\out\\CON.mp4',
      'C:\\out\\prn.mkv',
      'C:\\out\\AUX.webm',
      'C:\\out\\NUL.mp4',
      'C:\\out\\COM1.mp4',
      'C:\\out\\com9.tar.mp4',
      'C:\\out\\LPT1.mkv',
      'C:\\out\\lpt9.mp4',
      'C:\\CON\\file.mp4',
    ]
    for (const bad of badPaths) {
      assert.equal(validateLocalOutputFilePath(bad).valid, false, `Expected ${JSON.stringify(bad)} to be rejected`)
    }
  })

  it('blocks source input collisions across mixed separators, case, dot, and repeated separators', () => {
    assert.equal(validateLocalOutputFilePath('C:\\out\\clip.mp4', {
      sourceInputPath: 'c:/out//./clip.mp4',
      allowedRoot: 'C:\\out',
    }).valid, false)

    assert.equal(validateLocalOutputFilePath('/out/clip.mkv', {
      sourceInputPath: '/out//./clip.mkv',
      allowedRoot: '/out',
    }).valid, false)
  })

  it('rejects unsafe partial and part outputs and allows valid snapshot-only partial outputs', () => {
    const snapshotPartial: PartialOutputView = {
      output_path: 'C:\\out\\partial.mp4',
      included_part_ids: ['p0'],
      start_frame: 0,
      end_frame: 23,
      first_pts: 0,
      last_pts: 23,
      time_base_num: 1,
      time_base_den: 24,
      frame_count: 24,
      verified: true,
      verification_verdict: null,
      playable: null,
      source: 'snapshot',
    }
    assert.equal(validateVerifiedPartialOutput(snapshotPartial, {
      allowedRoot: 'C:\\out',
      requireAllowedRoot: true,
    }).valid, true)
    assert.equal(validateVerifiedPartialOutput(snapshotPartial, {
      allowedRoot: null,
      requireAllowedRoot: true,
    }).valid, false)
    assert.equal(validateVerifiedPartialOutput({ ...snapshotPartial, verified: false }, { allowedRoot: 'C:\\out' }).valid, false)
    assert.equal(validateVerifiedPartialOutput({ ...snapshotPartial, verification_verdict: 'fail' }, { allowedRoot: 'C:\\out' }).valid, false)
    assert.equal(validateVerifiedPartialOutput({ ...snapshotPartial, playable: false }, { allowedRoot: 'C:\\out' }).valid, false)

    const validPart: JobPartView = {
      part_id: 'p0',
      job_id: 'j0',
      part_index: 0,
      start_frame: 0,
      end_frame: 23,
      first_pts: 0,
      last_pts: 23,
      time_base_num: 1,
      time_base_den: 24,
      state: 'ready',
      output_relpath: 'parts/p0.mkv',
      sha256: VALID_SHA,
      frame_count: 24,
      verification_result: { verdict: 'pass', playable: true },
      failure_details: null,
    }
    assert.equal(validateVerifiedPartOutput(validPart, { root: 'C:\\tmp' }).valid, true)
    assert.equal(validateVerifiedPartOutput({ ...validPart, output_relpath: '../escape.mkv' }, { root: 'C:\\tmp' }).valid, false)
    assert.equal(validateVerifiedPartOutput({ ...validPart, output_relpath: 'parts/CON.mkv' }, { root: 'C:\\tmp' }).valid, false)
    assert.equal(validateVerifiedPartOutput({ ...validPart, sha256: 'short' }, { root: 'C:\\tmp' }).valid, false)
    assert.equal(validateVerifiedPartOutput({ ...validPart, verification_result: { verdict: 'pass', playable: false } }, { root: 'C:\\tmp' }).valid, false)
  })
})
