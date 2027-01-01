// Stage 3 base stub — owned exclusively by SA-03-CLAUDE2A
import type { LiveTerminalDrawerProps } from '../contracts/opticalStudioContract'

export function LiveTerminalDrawer(props: LiveTerminalDrawerProps) {
  if (!props.open) return null
  return <section className="op-drawer op-terminal-drawer" data-testid="live-terminal-drawer" />
}
export default LiveTerminalDrawer
