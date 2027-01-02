/**
 * Pure placement for the InfoTip popover. Every value is in viewport pixels for a `position: fixed` box,
 * so the popover can be portaled out of clipped or blurred ancestors and still stay on screen.
 */

export interface PlacementRect {
  left: number
  top: number
  width: number
  height: number
}

export interface PlacementSize {
  width: number
  height: number
}

export type PlacementSide = 'top' | 'bottom'

export interface InfoTipPlacement {
  left: number
  top: number
  side: PlacementSide
  /** Where the little arrow sits along the popover's edge, kept clear of the corners. */
  arrowLeft: number
}

export interface InfoTipPlacementInput {
  anchor: PlacementRect
  popover: PlacementSize
  viewport: PlacementSize
  gap?: number
  margin?: number
}

export const INFOTIP_GAP = 8
/** Keeps the popover this far from every viewport edge. */
export const INFOTIP_MARGIN = 12
/** Leaves room for the arrow so it never sits on a rounded corner. */
export const INFOTIP_ARROW_INSET = 14
/** How long a hovered popover stays open after the pointer leaves, so it can be reached. */
export const INFOTIP_HOVER_CLOSE_MS = 180

/** Clamps a value into [min, max]. When the range is empty (a box wider than the space), the minimum wins. */
export function clampToRange(value: number, min: number, max: number): number {
  if (max < min) return min
  return Math.min(max, Math.max(min, value))
}

/**
 * Places the popover beside its trigger. It opens below unless that side lacks room and the other side has
 * more. Horizontally it centres on the trigger and is clamped inside the viewport margins.
 */
export function computeInfoTipPlacement({
  anchor,
  popover,
  viewport,
  gap = INFOTIP_GAP,
  margin = INFOTIP_MARGIN,
}: InfoTipPlacementInput): InfoTipPlacement {
  const anchorBottom = anchor.top + anchor.height
  const spaceBelow = viewport.height - anchorBottom - gap - margin
  const spaceAbove = anchor.top - gap - margin
  const fitsBelow = spaceBelow >= popover.height
  const fitsAbove = spaceAbove >= popover.height
  const side: PlacementSide = fitsBelow || (!fitsAbove && spaceBelow >= spaceAbove) ? 'bottom' : 'top'

  const rawTop = side === 'bottom' ? anchorBottom + gap : anchor.top - gap - popover.height
  const top = clampToRange(rawTop, margin, viewport.height - popover.height - margin)

  const anchorCenter = anchor.left + anchor.width / 2
  const left = clampToRange(anchorCenter - popover.width / 2, margin, viewport.width - popover.width - margin)
  const arrowLeft = clampToRange(anchorCenter - left, INFOTIP_ARROW_INSET, popover.width - INFOTIP_ARROW_INSET)

  return { left, top, side, arrowLeft }
}
