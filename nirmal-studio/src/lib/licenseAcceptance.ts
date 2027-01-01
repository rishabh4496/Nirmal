/**
 * Model licenses are shown on the installer's license page and accepted by installing.
 * The app therefore starts accepted; only an explicit untick declines.
 */
export const LICENSE_STORAGE_KEY = 'nirmal.modelHub.licenseAcceptance.kiyo-ltx-v1.2'

type ChoiceStorage = Pick<Storage, 'getItem' | 'setItem'>

function browserStorage(): ChoiceStorage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage
  } catch {
    return null
  }
}

export function licenseAccepted(storage: ChoiceStorage | null = browserStorage()): boolean {
  try {
    return storage?.getItem(LICENSE_STORAGE_KEY) !== 'declined'
  } catch {
    return true
  }
}

export function storeLicenseChoice(accepted: boolean, storage: ChoiceStorage | null = browserStorage()): void {
  try {
    storage?.setItem(LICENSE_STORAGE_KEY, accepted ? 'accepted' : 'declined')
  } catch {
    // The checkbox still works for this session when local storage is unavailable.
  }
}

/** Record the current choice with Nirmal Core. Resolves to false when it was not recorded. */
export async function pushLicenseChoice(
  coreBaseUrl: string,
  headers: Record<string, string>,
  fetchImpl: typeof fetch = fetch,
  storage: ChoiceStorage | null = browserStorage(),
): Promise<boolean> {
  try {
    const response = await fetchImpl(`${coreBaseUrl}/api/v1/models/license-acceptance`, {
      method: 'PUT',
      headers: { ...headers, 'Content-Type': 'application/json' },
      body: JSON.stringify({ non_commercial_accepted: licenseAccepted(storage) }),
    })
    return response.ok
  } catch {
    return false
  }
}
