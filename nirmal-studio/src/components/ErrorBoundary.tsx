import { Component, type CSSProperties, type ErrorInfo, type ReactNode } from 'react'
import { sanitizeRuntimeErrorMessage } from '../lib/globalErrorHandlers'

export interface ErrorBoundaryProps {
  children?: ReactNode
  /** Names the failed region in the fallback title, for example "Preview Monitor". */
  scope?: string
  /** Inline panel fallback. Omits the full-window reload action. */
  compact?: boolean
  /** When this value changes, the boundary clears its error state (for example a new clip or tab). */
  resetKey?: string | number
  onError?: (error: Error, info: ErrorInfo) => void
}

interface ErrorBoundaryState {
  error: Error | null
  resetKey: string | number | undefined
}

const DEFAULT_SCOPE = 'Nirmal Studio'

// Token-aware styling: every color and radius resolves through the studio CSS variables,
// so the fallback follows the active dark or light theme.
const containerBase: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 'var(--nrm-space-3, 12px)',
  padding: 'var(--nrm-space-4, 16px)',
  borderRadius: 'var(--nrm-radius-md, 8px)',
  border: '1px solid var(--nrm-danger, #d64545)',
  background: 'var(--nrm-bg-panel, transparent)',
  color: 'var(--nrm-text-primary, inherit)',
  fontFamily: 'var(--nrm-font-sans, system-ui, sans-serif)',
  boxSizing: 'border-box',
}

const fullWindowStyle: CSSProperties = {
  ...containerBase,
  minHeight: '100%',
  width: '100%',
  justifyContent: 'center',
  alignItems: 'flex-start',
  padding: 'var(--nrm-space-6, 24px)',
}

const compactStyle: CSSProperties = {
  ...containerBase,
  width: '100%',
}

const titleStyle: CSSProperties = {
  margin: 0,
  fontSize: 'var(--nrm-font-scale, 1rem)',
  fontWeight: 600,
  color: 'var(--nrm-danger, #d64545)',
}

const messageStyle: CSSProperties = {
  margin: 0,
  color: 'var(--nrm-text-muted, inherit)',
  fontFamily: 'var(--nrm-font-mono, ui-monospace, monospace)',
  fontSize: '0.875rem',
  overflowWrap: 'anywhere',
}

const actionsStyle: CSSProperties = {
  display: 'flex',
  gap: 'var(--nrm-space-2, 8px)',
  flexWrap: 'wrap',
}

const buttonStyle: CSSProperties = {
  height: 'var(--nrm-control-height-compact, 28px)',
  padding: '0 var(--nrm-space-3, 12px)',
  borderRadius: 'var(--nrm-radius-sm, 6px)',
  border: '1px solid var(--nrm-control-border, var(--nrm-border, currentColor))',
  background: 'var(--nrm-control-bg, transparent)',
  color: 'var(--nrm-text-primary, inherit)',
  cursor: 'pointer',
  font: 'inherit',
}

/**
 * Catches render-time errors below it and shows a recovery banner instead of unmounting
 * the whole window. Use `compact` for inline panels and omit it for a full-window fallback.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props)
    this.state = { error: null, resetKey: props.resetKey }
  }

  static getDerivedStateFromError(error: unknown): Partial<ErrorBoundaryState> {
    return { error: error instanceof Error ? error : new Error(sanitizeRuntimeErrorMessage(error)) }
  }

  static getDerivedStateFromProps(
    props: ErrorBoundaryProps,
    state: ErrorBoundaryState,
  ): Partial<ErrorBoundaryState> | null {
    if (props.resetKey !== state.resetKey) {
      return { error: null, resetKey: props.resetKey }
    }
    return null
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    this.props.onError?.(error, info)
  }

  private handleTryAgain = (): void => {
    this.setState({ error: null })
  }

  private handleReloadWindow = (): void => {
    if (typeof window !== 'undefined') window.location.reload()
  }

  render(): ReactNode {
    const { error } = this.state
    if (error === null) return this.props.children ?? null

    const scope = this.props.scope ?? DEFAULT_SCOPE
    const compact = this.props.compact === true
    return (
      <div role="alert" style={compact ? compactStyle : fullWindowStyle} data-scope={scope}>
        <p style={titleStyle}>{`${scope} hit an unexpected error`}</p>
        <p style={messageStyle}>{sanitizeRuntimeErrorMessage(error)}</p>
        <div style={actionsStyle}>
          <button type="button" style={buttonStyle} onClick={this.handleTryAgain}>
            Try Again
          </button>
          {compact ? null : (
            <button type="button" style={buttonStyle} onClick={this.handleReloadWindow}>
              Reload Window
            </button>
          )}
        </div>
      </div>
    )
  }
}

export default ErrorBoundary
