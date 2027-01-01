import { useId, type ReactNode } from 'react'

export function Section({ id, title, summary, defaultOpen = true, children }: {
  id: string
  title: string
  summary?: string
  defaultOpen?: boolean
  children: ReactNode
}) {
  return (
    <details className="op-deck-section" data-section={id} open={defaultOpen}>
      <summary className="op-deck-section-summary">
        <span className="op-deck-section-title">{title}</span>
        {summary ? <span className="op-deck-section-note">{summary}</span> : null}
      </summary>
      <div className="op-deck-section-body">{children}</div>
    </details>
  )
}

export interface SegmentOption<T extends string> {
  value: T
  label: string
  disabled?: boolean
  hint?: string
}

export function Segmented<T extends string>({ label, value, options, onChange }: {
  label: string
  value: T | null
  options: readonly SegmentOption<T>[]
  onChange: (value: T) => void
}) {
  return (
    <div className="op-segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          className="op-segment"
          data-value={option.value}
          aria-pressed={option.value === value}
          disabled={option.disabled}
          title={option.hint}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  )
}

export function Toggle({ label, checked, onChange, disabled }: {
  label: string
  checked: boolean
  onChange: (checked: boolean) => void
  disabled?: boolean
}) {
  return (
    <label className="op-toggle">
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.currentTarget.checked)}
      />
      <span>{label}</span>
    </label>
  )
}

export function SliderField({ label, value, min, max, step, onChange, format }: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  format?: (value: number) => string
}) {
  const id = useId()
  return (
    <div className="op-slider-field">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.currentTarget.value))}
      />
      <output htmlFor={id} className="op-tabular">{format ? format(value) : value.toFixed(2)}</output>
    </div>
  )
}

export function Note({ tone = 'info', children }: { tone?: 'info' | 'warning' | 'error'; children: ReactNode }) {
  return (
    <p className="op-note" data-tone={tone} role={tone === 'error' ? 'alert' : undefined}>
      {children}
    </p>
  )
}
