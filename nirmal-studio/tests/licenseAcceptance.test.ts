import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  LICENSE_STORAGE_KEY,
  licenseAccepted,
  pushLicenseChoice,
  storeLicenseChoice,
} from '../src/lib/licenseAcceptance.ts'

function memoryStorage(initial: Record<string, string> = {}) {
  const values = new Map(Object.entries(initial))
  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => void values.set(key, value),
  }
}

describe('model license acceptance given at installation', () => {
  it('starts accepted on a new PC and stays declined only after an explicit untick', () => {
    const storage = memoryStorage()
    assert.equal(licenseAccepted(storage), true)
    storeLicenseChoice(false, storage)
    assert.equal(storage.getItem(LICENSE_STORAGE_KEY), 'declined')
    assert.equal(licenseAccepted(storage), false)
    storeLicenseChoice(true, storage)
    assert.equal(licenseAccepted(storage), true)
    assert.equal(licenseAccepted(null), true)
  })

  it('records the choice with Nirmal Core without anyone opening the Model Hub', async () => {
    const calls: Array<{ url: string; method?: string; body?: unknown }> = []
    const fakeFetch = (async (url: string, init?: RequestInit) => {
      calls.push({ url, method: init?.method, body: JSON.parse(String(init?.body)) })
      return new Response('{}', { status: 200 })
    }) as typeof fetch

    assert.equal(await pushLicenseChoice('http://127.0.0.1:1', {}, fakeFetch, memoryStorage()), true)

    assert.deepEqual(calls, [
      {
        url: 'http://127.0.0.1:1/api/v1/models/license-acceptance',
        method: 'PUT',
        body: { non_commercial_accepted: true },
      },
    ])
  })

  it('reports a failed write instead of pretending it was recorded', async () => {
    const offline = (async () => {
      throw new Error('connection refused')
    }) as typeof fetch

    assert.equal(await pushLicenseChoice('http://127.0.0.1:1', {}, offline, memoryStorage()), false)
  })
})
