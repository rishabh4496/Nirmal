// Stage 3 base stub — owned exclusively by SA-03-CLAUDE2A
import type { ProblemFinderDrawerProps } from '../contracts/opticalStudioContract'

export function ProblemFinderDrawer(props: ProblemFinderDrawerProps) {
  if (!props.open) return null
  return <section className="op-drawer op-problem-finder" data-testid="problem-finder-drawer" />
}
export default ProblemFinderDrawer
