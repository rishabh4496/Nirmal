import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, it } from 'node:test'
import { createServer } from 'vite'

async function withStudioServer<T>(
  fn: (server: Awaited<ReturnType<typeof createServer>>) => Promise<T>,
): Promise<T> {
  const server = await createServer({
    root: new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
    logLevel: 'silent',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false },
  })
  try {
    return await fn(server)
  } finally {
    await server.close()
  }
}

function createMemoryStorage(initial: Record<string, string> = {}) {
  const data = new Map<string, string>(Object.entries(initial))
  return {
    data,
    getItem(key: string) {
      return data.has(key) ? (data.get(key) ?? null) : null
    },
    setItem(key: string, value: string) {
      data.set(key, value)
    },
  }
}

describe('Updater client, banner, preferences UI, and readiness wiring', () => {
  it('returns appVersion 2.0.4 from shell.ts outside Tauri', async () => {
    await withStudioServer(async (server) => {
      const shellMod = await server.ssrLoadModule('/src/lib/shell.ts')
      const status = await shellMod.loadShellStatus()
      assert.equal(status.appVersion, '2.0.4')
      assert.equal(status.appName, 'Nirmal Studio')
      assert.equal(status.coreProcessConnected, false)
    })
  })

  it('gracefully falls back to unsupported state in updaterClient outside Tauri', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/updaterClient.ts')

      const check = await mod.checkForUpdates({ manual: true })
      assert.equal(check.status, 'unsupported')
      assert.equal(check.current_version, '2.0.4')
      assert.equal(check.target_version, null)
      assert.equal(check.should_notify, false)

      const state = await mod.getUpdateState()
      assert.equal(state.current_version, '2.0.4')
      assert.equal(state.supported, false)
      assert.equal(state.auto_check_enabled, true)

      const toggled = await mod.setAutoUpdateCheck(false)
      assert.equal(toggled.auto_check_enabled, false)
      assert.equal(toggled.supported, false)

      const snoozed = await mod.snoozeUpdate('1.4.0', 24)
      assert.equal(snoozed.snoozed_version, '1.4.0')
      assert.ok(snoozed.snoozed_until)

      const staged = await mod.downloadAndStageUpdate()
      assert.equal(staged.ok, false)
      assert.equal(staged.error, 'unsupported')

      const applied = await mod.applyStagedUpdate('stage-1', true)
      assert.equal(applied.ok, false)
      assert.equal(applied.applied, false)
      assert.equal(applied.error, 'unsupported')

      const unlisten = await mod.listenUpdateProgress(() => {})
      assert.equal(typeof unlisten, 'function')
      unlisten()
    })
  })

  it('evaluates snooze and notification visibility rules accurately', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/updaterClient.ts')
      const now = Date.parse('2026-07-01T12:00:00Z')
      const futureIso = '2026-07-02T12:00:00Z'
      const pastIso = '2026-06-30T12:00:00Z'

      const available = {
        status: 'update_available' as const,
        current_version: '1.3.1',
        target_version: '1.4.0',
        release_notes: 'GPU pipeline improvements',
        published_at: '2026-07-01T00:00:00Z',
        download_url: 'https://example.com/nirmal-1.4.0.exe',
        sha256: 'abc123',
        size_bytes: 52_428_800,
        should_notify: true,
        snoozed_until: null,
        checked_at: '2026-07-01T11:55:00Z',
        message: null,
        error: null,
      }

      assert.equal(mod.shouldShowUpdateNotification(available, null, now), true)
      assert.equal(
        mod.shouldShowUpdateNotification({ ...available, should_notify: false }, null, now),
        false,
      )
      assert.equal(
        mod.shouldShowUpdateNotification({ ...available, status: 'up_to_date' }, null, now),
        false,
      )
      assert.equal(
        mod.shouldShowUpdateNotification({ ...available, snoozed_until: futureIso }, null, now),
        false,
      )
      assert.equal(
        mod.shouldShowUpdateNotification(
          available,
          { snoozed_version: '1.4.0', snoozed_until: futureIso },
          now,
        ),
        false,
      )
      // Expired snooze allows notification again
      assert.equal(
        mod.shouldShowUpdateNotification(
          available,
          { snoozed_version: '1.4.0', snoozed_until: pastIso },
          now,
        ),
        true,
      )
      // Snoozing an older version does not suppress a newer target version
      assert.equal(
        mod.shouldShowUpdateNotification(
          available,
          { snoozed_version: '1.3.2', snoozed_until: futureIso },
          now,
        ),
        true,
      )
    })
  })

  it('validates and persists optional custom manifest feed URLs safely', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/updaterClient.ts')

      assert.equal(mod.validateManifestUrl('').valid, true)
      assert.equal(mod.validateManifestUrl('https://releases.nirmal.local/manifest.json').valid, true)
      assert.equal(mod.validateManifestUrl('http://127.0.0.1:8080/manifest.json').valid, true)
      assert.equal(mod.validateManifestUrl('file:///C:/manifest.json').valid, false)
      assert.equal(mod.validateManifestUrl('javascript:alert(1)').valid, false)
      assert.equal(mod.validateManifestUrl('not a url').valid, false)
      // Reject embedded user:pass@ credentials (Defect #8)
      const userPass = mod.validateManifestUrl('https://user:pass@releases.nirmal.local/manifest.json')
      assert.equal(userPass.valid, false)
      assert.match(userPass.error ?? '', /credentials/i)
      assert.equal(mod.validateManifestUrl('https://user@releases.nirmal.local/manifest.json').valid, false)
      assert.equal(mod.validateManifestUrl('http://:secret@127.0.0.1:8080/manifest.json').valid, false)

      const storage = createMemoryStorage()
      assert.equal(mod.saveCustomManifestUrl('https://updates.example.com/feed.json', storage), true)
      assert.equal(mod.loadCustomManifestUrl(storage), 'https://updates.example.com/feed.json')
      assert.equal(mod.saveCustomManifestUrl('javascript:bad()', storage), false)
      assert.equal(mod.saveCustomManifestUrl('https://user:pass@updates.example.com/feed.json', storage), false)
      assert.equal(mod.loadCustomManifestUrl(storage), 'https://updates.example.com/feed.json')
    })
  })

  it('preserves explicit empty manifestUrl for clear-feed propagation and rethrows Tauri invoke errors', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/updaterClient.ts')

      // Explicit empty string must survive payload construction so Rust clears custom_manifest_url
      assert.deepEqual(mod.buildCheckForUpdatesPayload({ manual: true, manifestUrl: '' }), {
        manual: true,
        manifestUrl: '',
      })
      assert.deepEqual(mod.buildCheckForUpdatesPayload({ manual: true, manifestUrl: '   ' }), {
        manual: true,
        manifestUrl: '',
      })
      assert.deepEqual(mod.buildCheckForUpdatesPayload({ manual: false }), {
        manual: false,
        manifestUrl: undefined,
      })
      assert.throws(
        () => mod.buildCheckForUpdatesPayload({ manual: true, manifestUrl: 'https://user:pass@example.com/m.json' }),
        /credentials/i,
      )

      // Exercise Tauri IPC runtime path directly
      const prevWindow = (globalThis as { window?: unknown }).window
      const prevIsTauri = (globalThis as { isTauri?: unknown }).isTauri
      const calls: Array<{ cmd: string; args: unknown }> = []
      ;(globalThis as { isTauri?: unknown }).isTauri = true
      ;(globalThis as { window?: unknown }).window = {
        isTauri: true,
        __TAURI_INTERNALS__: {
          invoke: async (cmd: string, args?: unknown) => {
            calls.push({ cmd, args })
            if (cmd === 'check_for_updates') {
              return {
                status: 'up_to_date',
                currentVersion: '1.3.1',
                latestVersion: '1.3.1',
                shouldNotify: false,
                releaseNotes: null,
                error: null,
              }
            }
            if (cmd === 'set_auto_update_check') {
              throw { code: 'io_error', message: 'Could not write update_state.json' }
            }
            if (cmd === 'snooze_update') {
              throw { code: 'io_error', message: 'Permission denied saving snooze' }
            }
            throw new Error(`Unexpected command: ${cmd}`)
          },
        },
      }
      try {
        const cleared = await mod.checkForUpdates({ manual: true, manifestUrl: '' })
        assert.equal(cleared.status, 'up_to_date')
        assert.deepEqual(calls[0], {
          cmd: 'check_for_updates',
          args: { manual: true, manifestUrl: '' },
        })

        // Invalid credential URL must be rejected before invoking Rust
        const credCheck = await mod.checkForUpdates({
          manual: true,
          manifestUrl: 'https://alice:secret@example.com/manifest.json',
        })
        assert.equal(credCheck.status, 'error')
        assert.match(credCheck.error ?? '', /credentials/i)
        assert.equal(calls.length, 1)

        // Defect #5: inside Tauri, errors must propagate instead of fabricating success
        await assert.rejects(
          () => mod.setAutoUpdateCheck(false),
          /Could not write update_state\.json/,
        )
        await assert.rejects(
          () => mod.snoozeUpdate('1.4.0', 24),
          /Permission denied saving snooze/,
        )
      } finally {
        if (prevIsTauri === undefined) {
          delete (globalThis as { isTauri?: unknown }).isTauri
        } else {
          ;(globalThis as { isTauri?: unknown }).isTauri = prevIsTauri
        }
        if (prevWindow === undefined) {
          delete (globalThis as { window?: unknown }).window
        } else {
          ;(globalThis as { window?: unknown }).window = prevWindow
        }
      }
    })
  })

  it('maps both Rust progress stages (download/extract/verify/apply/restart) and -ing variants cleanly', async () => {
    await withStudioServer(async (server) => {
      const { describeProgressPhase } = await server.ssrLoadModule(
        '/src/components/UpdateNotificationBanner.tsx',
      )

      const makeProgress = (phase: string, message = '') => ({
        phase,
        version: '1.4.0',
        percent: 42,
        downloaded_bytes: 1024,
        total_bytes: 2048,
        message,
        error: null,
      })

      assert.equal(describeProgressPhase('staging', makeProgress('download')), 'Downloading update package…')
      assert.equal(describeProgressPhase('staging', makeProgress('downloading')), 'Downloading update package…')
      assert.equal(describeProgressPhase('staging', makeProgress('verify')), 'Verifying SHA-256 signature…')
      assert.equal(describeProgressPhase('staging', makeProgress('verifying')), 'Verifying SHA-256 signature…')
      assert.equal(describeProgressPhase('staging', makeProgress('extract')), 'Extracting update archive…')
      assert.equal(describeProgressPhase('staging', makeProgress('extracting')), 'Extracting update archive…')
      assert.equal(describeProgressPhase('staging', makeProgress('staging')), 'Staging verified installer…')
      assert.equal(describeProgressPhase('applying', makeProgress('apply')), 'Applying staged update…')
      assert.equal(describeProgressPhase('applying', makeProgress('applying')), 'Applying staged update…')
      assert.equal(describeProgressPhase('applying', makeProgress('restart')), 'Restarting Nirmal Studio…')
      assert.equal(describeProgressPhase('applying', makeProgress('restarting')), 'Restarting Nirmal Studio…')
      assert.equal(
        describeProgressPhase('staging', makeProgress('download', 'Custom status')),
        'Custom status',
      )
    })
  })

  it('omits afterSeq on initial core log tail hydration and offers Clear for a custom feed in Preferences', async () => {
    const logClientSource = readFileSync(new URL('../src/lib/logClient.ts', import.meta.url), 'utf8')
    assert.match(
      logClientSource,
      /invoke<CoreLogTailResponse>\('get_core_log_tail',\s*\{\s*limit:\s*500,?\s*\}\)/,
      'logClient.ts must omit afterSeq on initial hydration so Rust returns the newest 500 lines',
    )
    assert.doesNotMatch(
      logClientSource,
      /get_core_log_tail',\s*\{[^}]*afterSeq:\s*0/,
      'logClient.ts must not pass afterSeq: 0 to get_core_log_tail',
    )

    await withStudioServer(async (server) => {
      const { StudioPreferencesPanel } = await server.ssrLoadModule(
        '/src/components/StudioPreferencesPanel.tsx',
      )
      const htmlWithBackendFeed = renderToStaticMarkup(
        createElement(StudioPreferencesPanel, {
          variant: 'embedded',
          appVersion: '1.3.1',
          customManifestUrl: '',
          updateState: {
            current_version: '1.3.1',
            auto_check_enabled: true,
            last_checked_at: null,
            last_applied_version: null,
            last_applied_at: null,
            snoozed_version: null,
            snoozed_until: null,
            staged_update_id: null,
            staged_version: null,
            feed_url: 'https://custom.example.com/manifest.json',
            supported: true,
          },
        }),
      )
      assert.match(htmlWithBackendFeed, />Clear</)
    })
  })

  it('normalizes both snake_case and camelCase Rust IPC payloads cleanly', async () => {
    await withStudioServer(async (server) => {
      const mod = await server.ssrLoadModule('/src/lib/updaterClient.ts')

      const check = mod.normalizeUpdateCheckResult({
        status: 'update_available',
        currentVersion: '1.3.1',
        targetVersion: '1.4.2',
        releaseNotes: ['Fixed NVENC muxing', 'Improved Kiyo v4 speed'],
        shouldNotify: true,
        sizeBytes: 10_485_760,
      })
      assert.equal(check.status, 'update_available')
      assert.equal(check.current_version, '1.3.1')
      assert.equal(check.target_version, '1.4.2')
      assert.equal(check.release_notes, 'Fixed NVENC muxing\nImproved Kiyo v4 speed')
      assert.equal(check.should_notify, true)
      assert.equal(check.size_bytes, 10_485_760)

      const progress = mod.normalizeUpdateProgressEvent({
        stage: 'downloading',
        version: '1.4.2',
        downloadedBytes: 5_000_000,
        totalBytes: 10_000_000,
        percent: 50,
      })
      assert.equal(progress.phase, 'downloading')
      assert.equal(progress.version, '1.4.2')
      assert.equal(progress.percent, 50)
      assert.equal(progress.downloaded_bytes, 5_000_000)
      assert.equal(progress.total_bytes, 10_000_000)

      // Exact Rust UpdateState camelCase payload with epoch-ms timestamps
      const rustState = mod.normalizeUpdateState({
        autoCheckEnabled: false,
        snoozedVersion: '1.4.2',
        snoozeUntilMs: 1782993600000,
        lastCheckedAtMs: 1782907200000,
        lastAppliedVersion: '1.3.1',
        customManifestUrl: 'https://updates.example.com/manifest.json',
      })
      assert.equal(rustState.auto_check_enabled, false)
      assert.equal(rustState.snoozed_version, '1.4.2')
      assert.equal(rustState.snoozed_until, new Date(1782993600000).toISOString())
      assert.equal(rustState.last_checked_at, new Date(1782907200000).toISOString())
      assert.equal(rustState.last_applied_version, '1.3.1')
      assert.equal(rustState.feed_url, 'https://updates.example.com/manifest.json')

      // Exact Rust UpdateCheckResult with structured UpdateError
      const rustErrCheck = mod.normalizeUpdateCheckResult({
        status: 'offline',
        currentVersion: '1.3.1',
        latestVersion: null,
        shouldNotify: false,
        releaseNotes: null,
        error: { code: 'offline', message: 'Network unreachable' },
      })
      assert.equal(rustErrCheck.status, 'offline')
      assert.equal(rustErrCheck.error, 'Network unreachable')

      // Exact Rust StagedUpdate & ApplyUpdateResult payloads
      const rustStaged = mod.normalizeStagedUpdateResult({
        stagedId: '1.4.2',
        version: '1.4.2',
        kind: 'nsis_exe',
        payloadPath: 'C:\\Users\\test\\AppData\\Local\\app.nirmal.studio\\updates\\1.4.2\\payload.exe',
        extractedDir: null,
        payloadSha256: 'abcd1234',
        files: [],
      })
      assert.equal(rustStaged.ok, true)
      assert.equal(rustStaged.staged_id, '1.4.2')
      assert.equal(rustStaged.sha256_verified, true)
      assert.match(rustStaged.installer_path ?? '', /payload\.exe/)

      const rustApplied = mod.normalizeApplyUpdateResult({
        applied: true,
        previousVersion: '1.3.1',
        newVersion: '1.4.2',
        requiresRestart: true,
        launchedInstaller: true,
      }, '1.4.2')
      assert.equal(rustApplied.ok, true)
      assert.equal(rustApplied.applied, true)
      assert.equal(rustApplied.target_version, '1.4.2')
      assert.equal(rustApplied.previous_version, '1.3.1')
      assert.equal(rustApplied.requires_restart, true)
      assert.equal(rustApplied.launched_installer, true)
    })
  })

  it('renders UpdateNotificationBanner only when notification should be shown', async () => {
    await withStudioServer(async (server) => {
      const { UpdateNotificationBanner } = await server.ssrLoadModule(
        '/src/components/UpdateNotificationBanner.tsx',
      )

      const hiddenHtml = renderToStaticMarkup(
        createElement(UpdateNotificationBanner, {
          checkResult: {
            status: 'up_to_date',
            current_version: '1.3.1',
            target_version: null,
            release_notes: null,
            published_at: null,
            download_url: null,
            sha256: null,
            size_bytes: null,
            should_notify: false,
            snoozed_until: null,
            checked_at: null,
            message: null,
            error: null,
          },
        }),
      )
      assert.equal(hiddenHtml, '')

      const visibleHtml = renderToStaticMarkup(
        createElement(UpdateNotificationBanner, {
          checkResult: {
            status: 'update_available',
            current_version: '1.3.1',
            target_version: '1.4.0',
            release_notes: '- Faster CUDA restoration\n- Updated updater pipeline',
            published_at: '2026-07-01T00:00:00Z',
            download_url: 'https://example.com/nirmal.exe',
            sha256: 'deadbeef',
            size_bytes: 67_108_864,
            should_notify: true,
            snoozed_until: null,
            checked_at: '2026-07-01T00:00:00Z',
            message: null,
            error: null,
          },
        }),
      )
      assert.match(visibleHtml, /Nirmal v1\.4\.0 is available \(installed: v1\.3\.1\)/)
      assert.match(visibleHtml, /Update Now/)
      assert.match(visibleHtml, /Later/)
      assert.match(visibleHtml, /Release notes/)
      assert.match(visibleHtml, /64\.0 MiB/)
    })
  })

  it('renders Software Updates card and update indicator in StudioPreferencesPanel', async () => {
    await withStudioServer(async (server) => {
      const { StudioPreferencesPanel } = await server.ssrLoadModule(
        '/src/components/StudioPreferencesPanel.tsx',
      )

      const availableCheck = {
        status: 'update_available' as const,
        current_version: '1.3.1',
        target_version: '1.4.0',
        release_notes: 'Bug fixes',
        published_at: null,
        download_url: null,
        sha256: null,
        size_bytes: null,
        should_notify: true,
        snoozed_until: null,
        checked_at: '2026-07-01T10:00:00Z',
        message: null,
        error: null,
      }
      const updateState = {
        current_version: '1.3.1',
        auto_check_enabled: true,
        last_checked_at: '2026-07-01T10:00:00Z',
        last_applied_version: '1.3.0',
        last_applied_at: '2026-06-01T09:00:00Z',
        snoozed_version: null,
        snoozed_until: null,
        staged_update_id: null,
        staged_version: null,
        feed_url: null,
        supported: true,
      }

      const floatingHtml = renderToStaticMarkup(
        createElement(StudioPreferencesPanel, {
          defaultOpen: true,
          appVersion: '1.3.1',
          updateState,
          updateCheckResult: availableCheck,
        }),
      )
      assert.match(floatingHtml, /nirmal-prefs-update-dot/)
      assert.match(floatingHtml, /Software Updates/)
      assert.match(floatingHtml, /v1\.3\.1/)
      assert.match(floatingHtml, /v1\.3\.0/)
      assert.match(floatingHtml, /Automatically check for updates on launch/)
      assert.match(floatingHtml, /Check for Updates Now/)
      assert.match(floatingHtml, /Advanced Update Feed URL/)
      assert.match(floatingHtml, /v1\.4\.0 available/)

      const embeddedHtml = renderToStaticMarkup(
        createElement(StudioPreferencesPanel, {
          variant: 'embedded',
          appVersion: '1.3.1',
          updateState,
          updateCheckResult: availableCheck,
        }),
      )
      assert.match(embeddedHtml, /Software Updates/)
      assert.match(embeddedHtml, /Check for Updates Now/)
      assert.doesNotMatch(embeddedHtml, /nirmal-prefs-trigger/)
    })
  })

  it('documents every shipped release from v2.0.4 down to v1.0.0 with point-wise improvements and bug fixes', async () => {
    await withStudioServer(async (server) => {
      const historyMod = await server.ssrLoadModule('/src/lib/releaseHistory.ts')
      const { RELEASE_HISTORY, compareVersions, mergeReleaseHistoryWithRemote, parseReleaseNotesPoints } = historyMod

      assert.ok(RELEASE_HISTORY.length >= 15)
      assert.equal(RELEASE_HISTORY[0].version, '2.0.4')
      assert.equal(RELEASE_HISTORY[RELEASE_HISTORY.length - 1].version, '1.0.0')
      for (let i = 1; i < RELEASE_HISTORY.length; i += 1) {
        assert.ok(compareVersions(RELEASE_HISTORY[i - 1].version, RELEASE_HISTORY[i].version) > 0)
        assert.ok(RELEASE_HISTORY[i].improvements.length > 0)
      }

      const points = parseReleaseNotesPoints('- Fast scrub\n- Fixed seek overshoot\n- Auto relaunch')
      assert.deepEqual(points, ['Fast scrub', 'Fixed seek overshoot', 'Auto relaunch'])

      const merged = mergeReleaseHistoryWithRemote({
        currentVersion: '2.0.0',
        targetVersion: '2.1.0',
        remoteNotes: 'Nirmal Studio v2.1.0: New feature A; Fixed bug B.',
        remotePublishedAt: '2027-02-01T00:00:00Z',
      })
      assert.equal(merged[0].version, '2.1.0')
      assert.equal(merged[0].relation, 'latest_update')
      assert.deepEqual(merged[0].improvements, ['New feature A', 'Fixed bug B.'])
      assert.equal(merged.find((e: { version: string }) => e.version === '2.0.0')?.relation, 'installed')
      assert.equal(merged.find((e: { version: string }) => e.version === '1.7.1')?.relation, 'earlier')
    })
  })

  it('renders VersionHistoryPanel and UpdateNotificationBanner with point-wise latest and older releases', async () => {
    await withStudioServer(async (server) => {
      const { VersionHistoryPanel } = await server.ssrLoadModule('/src/components/VersionHistoryPanel.tsx')
      const html = renderToStaticMarkup(
        createElement(VersionHistoryPanel, {
          currentVersion: '2.0.0',
          targetVersion: '2.0.4',
        }),
      )
      assert.match(html, /Installed:.*v2\.0\.0/)
      assert.match(html, /New update:.*v2\.0\.3/)
      assert.match(html, /Improvements &amp; New Features/)
      assert.match(html, /Bugs Found &amp; Fixed/)
      assert.match(html, /All Previous Versions/)
      assert.match(html, /v2\.0\.1/)
      assert.match(html, /v1\.7\.0/)
      assert.match(html, /v1\.0\.0/)
    })
  })

})
