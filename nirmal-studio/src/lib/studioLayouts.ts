/**
 * Persistent 10-layout visual workspace system for Nirmal Studio.
 * Default layout: 'spatial-glass' (02 — Spatial Glass 2027).
 */

export const STUDIO_LAYOUT_STORAGE_KEY = 'nirmal.studio-layout.v1'

export const STUDIO_LAYOUT_IDS = [
  'obsidian-nle',
  'spatial-glass',
  'dual-bay',
  'swiss-hardware',
  'daylight-atelier',
  'wide-deck',
  'kinetic-3d',
  'oled-focus',
  'batch-filmstrip',
  'optics-hud',
] as const

export type StudioLayoutId = (typeof STUDIO_LAYOUT_IDS)[number]

export const DEFAULT_STUDIO_LAYOUT: StudioLayoutId = 'spatial-glass'

export interface StudioLayoutDescriptor {
  id: StudioLayoutId
  number: string
  name: string
  shortName: string
  tagline: string
  motionSignature: string
  colorScheme: 'dark' | 'light'
  recommendedViewMode?: 'player' | 'split' | 'side'
  swatches: readonly [string, string, string, string]
}

export const STUDIO_LAYOUTS: readonly StudioLayoutDescriptor[] = [
  {
    id: 'obsidian-nle',
    number: '01',
    name: 'Obsidian NLE Cinema',
    shortName: 'Obsidian NLE',
    tagline: 'Locked 3-zone DaVinci shell: slim tool rail, centered monitor, docked inspector & span track.',
    motionSignature: '3D Z-Drawers + Orbit',
    colorScheme: 'dark',
    swatches: ['#0B0D10', '#151921', '#F59E0B', '#10B981'],
  },
  {
    id: 'spatial-glass',
    number: '02',
    name: 'Spatial Glass 2027',
    shortName: 'Spatial Glass',
    tagline: 'Floating refractive acrylic islands over a borderless twilight canvas with 3D depth parallax.',
    motionSignature: '3D Parallax + Spring Pills',
    colorScheme: 'dark',
    swatches: ['#090F20', '#162344', '#38BDF8', '#818CF8'],
  },
  {
    id: 'dual-bay',
    number: '03',
    name: 'Dual-View Grading Bay',
    shortName: 'Dual Bay',
    tagline: '50/50 side-by-side Source Video & Instant GPU Render reference bay with stage ribbon.',
    motionSignature: '3D Card-Flip + Stage Pulse',
    colorScheme: 'dark',
    recommendedViewMode: 'side',
    swatches: ['#111215', '#1A1C21', '#10B981', '#F43F5E'],
  },
  {
    id: 'swiss-hardware',
    number: '04',
    name: 'Swiss Precision Hardware',
    shortName: 'Swiss Rack',
    tagline: 'Braun / Teenage Engineering tactile studio rack with rotary GPU dial & signal-orange triggers.',
    motionSignature: 'Mechanical Detent + Dial',
    colorScheme: 'dark',
    swatches: ['#141413', '#222220', '#FF5500', '#F4F3EE'],
  },
  {
    id: 'daylight-atelier',
    number: '05',
    name: 'Daylight Ceramic Atelier',
    shortName: 'Daylight Atelier',
    tagline: 'Crisp ceramic white aluminum studio framing an isolated pure-black reference monitor.',
    motionSignature: 'Fluid Spring Sheets + Loupe',
    colorScheme: 'light',
    swatches: ['#ECEEF2', '#FFFFFF', '#09090B', '#2563EB'],
  },
  {
    id: 'wide-deck',
    number: '06',
    name: 'Wide Cinema + Lower Deck',
    shortName: 'Wide Deck',
    tagline: 'Full-width top cinema monitor with zero side pinch above a unified 3-bay control console.',
    motionSignature: 'Rising 3D Deck + GPU Mesh',
    colorScheme: 'dark',
    swatches: ['#0D1015', '#151A22', '#14B8A6', '#3B82F6'],
  },
  {
    id: 'kinetic-3d',
    number: '07',
    name: 'Kinetic 3D Stage-Flow',
    shortName: 'Kinetic 3D',
    tagline: 'Interactive 3D perspective stage cards (Scout -> Demosaic -> Verify -> Mux) driving the canvas.',
    motionSignature: '3D Stage Carousel + Beams',
    colorScheme: 'dark',
    swatches: ['#090B12', '#131827', '#06B6D4', '#EC4899'],
  },
  {
    id: 'oled-focus',
    number: '08',
    name: 'OLED Focus Canvas',
    shortName: 'OLED Focus',
    tagline: 'Edge-to-edge pitch-black cinema stage with compact collapsible inspector & instant capsule.',
    motionSignature: 'Magnetic 3D Drawers',
    colorScheme: 'dark',
    swatches: ['#050507', '#121217', '#EAB308', '#FAFAFA'],
  },
  {
    id: 'batch-filmstrip',
    number: '09',
    name: 'Batch Filmstrip Studio',
    shortName: 'Batch Studio',
    tagline: 'Production clip queue layout with per-clip span ribbons, locked monitor & single inspector.',
    motionSignature: '3D Filmstrip Tilt + Stagger',
    colorScheme: 'dark',
    swatches: ['#0F131A', '#181E29', '#6366F1', '#22C55E'],
  },
  {
    id: 'optics-hud',
    number: '10',
    name: 'Optics Colorist HUD',
    shortName: 'Optics HUD',
    tagline: 'Broadcast sharpness scope & 3D GPU telemetry HUD flanking a locked Rec.709 reference monitor.',
    motionSignature: '3D Optics Cube + Live Scope',
    colorScheme: 'dark',
    swatches: ['#080A0D', '#12171E', '#00E5A0', '#FFB020'],
  },
] as const

export function isStudioLayoutId(value: unknown): value is StudioLayoutId {
  return typeof value === 'string' && (STUDIO_LAYOUT_IDS as readonly string[]).includes(value)
}

export function getStudioLayoutDescriptor(id: StudioLayoutId): StudioLayoutDescriptor {
  return STUDIO_LAYOUTS.find((item) => item.id === id) ?? STUDIO_LAYOUTS[1]!
}

export interface LayoutStorageLike {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
}

function defaultLayoutStorage(): LayoutStorageLike | null {
  try {
    return typeof window !== 'undefined' && window.localStorage ? window.localStorage : null
  } catch {
    return null
  }
}

export function loadStudioLayout(storage: LayoutStorageLike | null = defaultLayoutStorage()): StudioLayoutId {
  if (!storage) return DEFAULT_STUDIO_LAYOUT
  try {
    const raw = storage.getItem(STUDIO_LAYOUT_STORAGE_KEY)
    return isStudioLayoutId(raw) ? raw : DEFAULT_STUDIO_LAYOUT
  } catch {
    return DEFAULT_STUDIO_LAYOUT
  }
}

export function saveStudioLayout(
  layoutId: StudioLayoutId,
  storage: LayoutStorageLike | null = defaultLayoutStorage(),
): boolean {
  if (!isStudioLayoutId(layoutId) || !storage) return false
  try {
    storage.setItem(STUDIO_LAYOUT_STORAGE_KEY, layoutId)
    return true
  } catch {
    return false
  }
}

export function applyStudioLayoutToRoot(
  layoutId: StudioLayoutId,
  root: { setAttribute(name: string, value: string): void; removeAttribute?: (name: string) => void } | null = typeof document !== 'undefined' ? document.documentElement : null,
  options: { animate?: boolean } = {},
): StudioLayoutDescriptor {
  const desc = getStudioLayoutDescriptor(layoutId)
  if (!root) return desc
  if (options.animate && typeof window !== 'undefined') {
    root.setAttribute('data-nirmal-layout-morph', 'true')
    window.setTimeout(() => {
      try {
        root.removeAttribute?.('data-nirmal-layout-morph')
      } catch {
        // Ignore cleanup errors on unmount.
      }
    }, 340)
  }
  root.setAttribute('data-nirmal-layout', desc.id)
  root.setAttribute('data-nirmal-layout-scheme', desc.colorScheme)
  return desc
}

export function notifyStudioLayoutChange(layoutId: StudioLayoutId): void {
  if (typeof window === 'undefined' || typeof window.dispatchEvent !== 'function') return
  window.dispatchEvent(new CustomEvent('nirmal:layout-changed', { detail: { layoutId } }))
}
