/**
 * Plain-language guidance behind every (i) InfoTip in Nirmal Studio. One dictionary, split by area:
 * stage and workspace (`studioGuidanceShell`), the inspector, models and Model Hub (`studioGuidanceDeck`),
 * and Convert & Subtitles (`studioGuidanceConvert`). Keys are stable, so a control names its entry by key.
 */
import { CONVERT_GUIDANCE } from './studioGuidanceConvert.ts'
import { DECK_GUIDANCE } from './studioGuidanceDeck.ts'
import { SHELL_GUIDANCE } from './studioGuidanceShell.ts'

export interface StudioGuidance {
  /** Heading of the popover, and the word after "Info:" on the trigger. */
  title: string
  /** Optional badge, such as "Recommended" or "Best for faces". */
  badge?: string
  /** What the control or model does. */
  whatItDoes: string
  /** What it will do to the clip or the output. */
  clipEffect: string
  /** When to use it, and what to try first. */
  recommendation: string
  /** Short speed and memory note, shown as the chip at the foot of the popover. */
  speedVram?: string
}

export const STUDIO_GUIDANCE = {
  ...SHELL_GUIDANCE,
  ...DECK_GUIDANCE,
  ...CONVERT_GUIDANCE,
}

export type StudioGuideKey = keyof typeof STUDIO_GUIDANCE

export function getStudioGuidance(key: StudioGuideKey): StudioGuidance {
  return STUDIO_GUIDANCE[key]
}

/** Guidance key for a model by its hub id, or undefined when the dictionary has no entry for it. */
export function modelGuideKey(hubId: string): StudioGuideKey | undefined {
  const key = `model.${hubId}`
  return Object.prototype.hasOwnProperty.call(STUDIO_GUIDANCE, key) ? (key as StudioGuideKey) : undefined
}

/**
 * Display chip for the engine the core reports in a frame header. Known ids get their product name;
 * an unknown id is shown as sent, so a new engine still appears rather than going silent.
 */
export function engineChipLabel(engineId: string): string {
  const known: Record<string, string> = {
    'kiyo-v4': 'Kiyo v4',
    'kiyo-ltx-v1.2': 'Kiyo LTX v1.2',
    'restormer-defocus': 'Restormer Defocus',
    'restormer-motion': 'Restormer Motion',
    'fast.span': 'SPAN 4×',
    'fast.realplksr': 'RealPLKSR 4×',
    'fast.realesrgan-x4plus': 'Real-ESRGAN 4×',
  }
  return known[engineId] ?? engineId
}
