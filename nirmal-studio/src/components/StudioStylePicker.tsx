import { useCallback, useEffect, useState } from 'react'
import {
  DEFAULT_STUDIO_LAYOUT,
  STUDIO_LAYOUTS,
  applyStudioLayoutToRoot,
  loadStudioLayout,
  notifyStudioLayoutChange,
  saveStudioLayout,
  type StudioLayoutDescriptor,
  type StudioLayoutId,
} from '../lib/studioLayouts'

export interface StudioStylePickerProps {
  layoutId?: StudioLayoutId
  onSelectLayout?: (layoutId: StudioLayoutId) => void
  compact?: boolean
}

const LEFT_RAIL_LAYOUTS = new Set<StudioLayoutId>([
  'obsidian-nle',
  'swiss-hardware',
  'kinetic-3d',
  'batch-filmstrip',
  'optics-hud',
])

const AUX_COLUMN_LAYOUTS = new Set<StudioLayoutId>([
  'swiss-hardware',
  'batch-filmstrip',
  'optics-hud',
])

function LayoutMiniBlueprint({ layout }: { layout: StudioLayoutDescriptor }) {
  const [bg, panel, accent, secondary] = layout.swatches
  const isLight = layout.colorScheme === 'light'
  const line = isLight ? 'rgba(15,23,42,0.16)' : 'rgba(255,255,255,0.12)'
  const screenBg = '#090D16'
  const hasLeftRail = LEFT_RAIL_LAYOUTS.has(layout.id)
  const hasAuxColumn = AUX_COLUMN_LAYOUTS.has(layout.id)

  return (
    <div
      className={`nrm-style-mini${hasLeftRail ? ' nrm-style-mini-has-rail' : ' nrm-style-mini-top-dock'}`}
      style={{
        background: bg,
        borderColor: line,
      }}
      aria-hidden="true"
    >
      <div className="nrm-style-mini-top" style={{ background: panel, borderColor: line }}>
        <span className="nrm-style-mini-dot" style={{ background: accent }} />
        {!hasLeftRail ? (
          <span className="nrm-style-mini-tabs">
            <i style={{ background: accent }} />
            <i style={{ background: line }} />
            <i style={{ background: line }} />
          </span>
        ) : (
          <span className="nrm-style-mini-bar" style={{ background: isLight ? '#334155' : '#cbd5e1' }} />
        )}
        <span className="nrm-style-mini-cta" style={{ background: accent }} />
      </div>

      {layout.id === 'wide-deck' ? (
        <div className="nrm-style-mini-wide">
          <div className="nrm-style-mini-screen" style={{ background: screenBg, borderColor: line }}>
            <span className="nrm-style-mini-wipe" style={{ background: '#ffffff' }} />
            <span className="nrm-style-mini-roi" style={{ borderColor: accent }} />
          </div>
          <div className="nrm-style-mini-deck-row">
            <span style={{ background: panel, borderColor: line }} />
            <span style={{ background: panel, borderColor: accent }} />
            <span style={{ background: panel, borderColor: secondary }} />
          </div>
        </div>
      ) : layout.id === 'dual-bay' ? (
        <div className="nrm-style-mini-wide">
          <div className="nrm-style-mini-dual">
            <div className="nrm-style-mini-screen" style={{ background: screenBg, borderColor: line }}>
              <span className="nrm-style-mini-roi" style={{ borderColor: secondary }} />
            </div>
            <div className="nrm-style-mini-screen" style={{ background: screenBg, borderColor: accent }}>
              <span className="nrm-style-mini-roi" style={{ borderColor: accent }} />
            </div>
          </div>
          <div className="nrm-style-mini-deck-row">
            <span style={{ background: panel, borderColor: line }} />
            <span style={{ background: panel, borderColor: accent }} />
            <span style={{ background: panel, borderColor: secondary }} />
          </div>
        </div>
      ) : layout.id === 'oled-focus' ? (
        <div className="nrm-style-mini-zen">
          <div className="nrm-style-mini-screen" style={{ background: screenBg, borderColor: line }}>
            <span className="nrm-style-mini-wipe" style={{ background: '#ffffff' }} />
            <span className="nrm-style-mini-roi" style={{ borderColor: accent }} />
          </div>
          <div className="nrm-style-mini-capsule" style={{ background: panel, borderColor: line }}>
            <span style={{ background: secondary, flex: 2 }} />
            <span style={{ background: accent, flex: 1 }} />
          </div>
        </div>
      ) : (
        <div className={`nrm-style-mini-body nrm-style-mini-${layout.id}`}>
          {hasLeftRail && (
            <div className="nrm-style-mini-rail" style={{ background: panel, borderColor: line }}>
              <span style={{ background: accent }} />
              <span style={{ background: line }} />
              <span style={{ background: line }} />
            </div>
          )}
          {hasAuxColumn && (
            <div className="nrm-style-mini-left" style={{ background: panel, borderColor: line }}>
              <span style={{ background: accent }} />
              <span style={{ background: line }} />
              <span style={{ background: line }} />
            </div>
          )}
          <div className="nrm-style-mini-center">
            {layout.id === 'kinetic-3d' && (
              <div className="nrm-style-mini-flow">
                <span style={{ background: panel, borderColor: line }} />
                <span style={{ background: accent, borderColor: accent }} />
                <span style={{ background: panel, borderColor: secondary }} />
              </div>
            )}
            <div className="nrm-style-mini-screen" style={{ background: screenBg, borderColor: line }}>
              <span className="nrm-style-mini-wipe" style={{ background: '#ffffff' }} />
              <span className="nrm-style-mini-roi" style={{ borderColor: accent }} />
            </div>
            <div className="nrm-style-mini-spans">
              <span style={{ background: '#10b981', flex: 3 }} />
              <span style={{ background: accent, flex: 2 }} />
              <span style={{ background: secondary, flex: 1.5 }} />
            </div>
          </div>
          <div className="nrm-style-mini-right" style={{ background: panel, borderColor: line }}>
            <span style={{ background: accent, width: '75%' }} />
            <span style={{ background: line, width: '92%' }} />
            <span style={{ background: accent, height: 8, marginTop: 'auto' }} />
          </div>
        </div>
      )}
    </div>
  )
}

export function StudioStylePicker({
  layoutId: controlledLayoutId,
  onSelectLayout,
  compact = false,
}: StudioStylePickerProps) {
  const [internalLayoutId, setInternalLayoutId] = useState<StudioLayoutId>(() => loadStudioLayout())
  const activeLayout = controlledLayoutId ?? internalLayoutId

  useEffect(() => {
    if (controlledLayoutId !== undefined) return
    const onExternalChange = (event: Event) => {
      const next = (event as CustomEvent<{ layoutId?: StudioLayoutId }>).detail?.layoutId
      if (next) setInternalLayoutId(next)
    }
    window.addEventListener('nirmal:layout-changed', onExternalChange)
    return () => window.removeEventListener('nirmal:layout-changed', onExternalChange)
  }, [controlledLayoutId])

  const handleSelect = useCallback(
    (nextId: StudioLayoutId) => {
      if (onSelectLayout) {
        onSelectLayout(nextId)
        return
      }
      setInternalLayoutId(nextId)
      saveStudioLayout(nextId)
      applyStudioLayoutToRoot(nextId, undefined, { animate: true })
      notifyStudioLayoutChange(nextId)
    },
    [onSelectLayout],
  )

  return (
    <section
      className={`nrm-style-picker${compact ? ' nrm-style-picker-compact' : ''}`}
      aria-label="Workspace Style Layouts"
    >
      <div className="nrm-style-picker-head">
        <div>
          <h3>Workspace Style &amp; 3D Layout</h3>
          <p>
            Choose any of the 10 workstation layouts. Switching applies live with a 3D transition and saves automatically.
          </p>
        </div>
        {activeLayout !== DEFAULT_STUDIO_LAYOUT && (
          <button
            type="button"
            className="nirmal-prefs-secondary-button"
            onClick={() => handleSelect(DEFAULT_STUDIO_LAYOUT)}
          >
            Reset to Spatial Glass (Default)
          </button>
        )}
      </div>

      <div className="nrm-style-grid" role="radiogroup" aria-label="Nirmal Studio UI Layout">
        {STUDIO_LAYOUTS.map((layout) => {
          const isSelected = activeLayout === layout.id
          const isDefault = layout.id === DEFAULT_STUDIO_LAYOUT
          return (
            <button
              key={layout.id}
              type="button"
              role="radio"
              aria-checked={isSelected}
              data-layout-option={layout.id}
              className={`nrm-style-card${isSelected ? ' nrm-style-card-active' : ''}`}
              onClick={() => handleSelect(layout.id)}
            >
              <LayoutMiniBlueprint layout={layout} />
              <div className="nrm-style-card-meta">
                <div className="nrm-style-card-title-row">
                  <span className="nrm-style-card-num">{layout.number}</span>
                  <strong>{layout.name}</strong>
                  {isDefault && <span className="nrm-style-default-badge">Default</span>}
                </div>
                <p className="nrm-style-card-tagline">{layout.tagline}</p>
                <div className="nrm-style-card-footer">
                  <span className="nrm-style-motion-chip">{layout.motionSignature}</span>
                  <span className="nrm-style-swatches" aria-hidden="true">
                    {layout.swatches.map((hex, index) => (
                      <i key={`${layout.id}-sw-${index}`} style={{ background: hex }} />
                    ))}
                  </span>
                </div>
              </div>
            </button>
          )
        })}
      </div>
    </section>
  )
}
