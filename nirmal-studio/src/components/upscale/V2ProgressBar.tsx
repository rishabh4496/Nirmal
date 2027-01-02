import { motion, useReducedMotion } from 'framer-motion';
import type {
  BatchItemState,
  JobStageView,
  ProgressMeasurement,
  StageKey,
} from './types';
import { STAGE_ORDER } from './types';
import { ACTIVE_ITEM_STATES } from './v2QueueState';

export const STAGE_DISPLAY: Record<StageKey, { label: string; icon: string }> = {
  scan: { label: 'Scan', icon: '🔎' },
  restore: { label: 'Restore', icon: '✨' },
  verify: { label: 'Verify', icon: '🧪' },
  upscale: { label: 'Upscale', icon: '💎' },
  assemble: { label: 'Assemble', icon: '🎞️' },
  output_verify: { label: 'Output verify', icon: '🛡️' },
};

export const ITEM_STATE_DISPLAY: Record<BatchItemState, { label: string; icon: string }> = {
  queued: { label: 'Queued', icon: '⏳' },
  rejected: { label: 'Rejected', icon: '⛔' },
  probing: { label: 'Probing', icon: '🩺' },
  scanning: { label: 'Scanning', icon: '🔎' },
  restoring: { label: 'Restoring', icon: '✨' },
  verifying: { label: 'Verifying', icon: '🧪' },
  upscaling: { label: 'Upscaling', icon: '💎' },
  output_verifying: { label: 'Verifying output', icon: '🛡️' },
  assembling: { label: 'Assembling', icon: '🎞️' },
  paused: { label: 'Paused', icon: '⏸️' },
  stopping: { label: 'Stopping', icon: '⏹️' },
  stopped: { label: 'Stopped', icon: '🛑' },
  cancelling: { label: 'Cancelling', icon: '⏹️' },
  completed: { label: 'Completed', icon: '✅' },
  failed: { label: 'Failed', icon: '❌' },
  cancelled: { label: 'Cancelled', icon: '🚫' },
  skipped: { label: 'Skipped', icon: '⏭️' },
};

export type V2ProgressBarProps = {
  itemLabel: string;
  itemState: BatchItemState;
  currentStage?: StageKey | null;
  stages?: JobStageView[];
  measurement: ProgressMeasurement;
  showStageRail?: boolean;
};

function toneForState(state: BatchItemState): string {
  if (state === 'completed') return 'complete';
  if (state === 'failed' || state === 'rejected' || state === 'cancelled') return 'error';
  if (state === 'paused') return 'paused';
  if (state === 'stopping' || state === 'cancelling') return 'stopping';
  if (state === 'stopped') return 'stopped';
  if (ACTIVE_ITEM_STATES.has(state)) return 'active';
  return 'idle';
}

export function V2ProgressBar({
  itemLabel,
  itemState,
  currentStage,
  stages,
  measurement,
  showStageRail = true,
}: V2ProgressBarProps) {
  const prefersReducedMotion = useReducedMotion();
  const isActive = ACTIVE_ITEM_STATES.has(itemState);
  const isDeterminate = measurement.ratio !== null;
  const tone = toneForState(itemState);
  const stageMeta = currentStage ? STAGE_DISPLAY[currentStage] : null;
  const stageByKey = new Map<StageKey, JobStageView>();
  for (const entry of stages ?? []) {
    stageByKey.set(entry.stage, entry);
  }

  const ariaLabel = stageMeta
    ? `${itemLabel} — ${stageMeta.label} progress`
    : `${itemLabel} progress`;

  return (
    <div className={`nirmal-v2-progress nirmal-v2-progress-${tone}`} data-progress-mode={isDeterminate ? 'determinate' : 'indeterminate'}>
      <div className="nirmal-v2-progress-head">
        <span className="nirmal-v2-stage-current">
          {stageMeta ? (
            <>
              <motion.span
                className="nirmal-v2-stage-emoji"
                aria-hidden="true"
                animate={isActive && !prefersReducedMotion ? { y: [0, -2, 0] } : { y: 0 }}
                transition={{ duration: 2.0, repeat: isActive && !prefersReducedMotion ? Infinity : 0, ease: 'easeInOut' }}
              >
                {stageMeta.icon}
              </motion.span>
              <span>{stageMeta.label}</span>
            </>
          ) : (
            <span className="nirmal-upscale-muted">Stage not reported</span>
          )}
        </span>
        <span className="nirmal-v2-progress-label">{measurement.label}</span>
      </div>

      <div
        className="nirmal-v2-track"
        role="progressbar"
        aria-label={ariaLabel}
        aria-valuemin={0}
        aria-valuemax={isDeterminate ? measurement.ariaValueMax : undefined}
        aria-valuenow={isDeterminate ? measurement.ariaValueNow : undefined}
        aria-valuetext={measurement.ariaValueText}
      >
        {isDeterminate ? (
          <>
            <motion.span
              className="nirmal-v2-track-fill"
              initial={false}
              animate={{ scaleX: measurement.ratio ?? 0 }}
              transition={{ duration: prefersReducedMotion ? 0 : 0.35, ease: 'easeOut' }}
              style={{ transformOrigin: 'left center' }}
            />
            {isActive && !prefersReducedMotion && (
              <span className="nirmal-v2-track-shimmer" aria-hidden="true" />
            )}
          </>
        ) : isActive ? (
          <span
            className={`nirmal-v2-track-indeterminate${prefersReducedMotion ? ' nirmal-v2-track-indeterminate-static' : ''}`}
            aria-hidden="true"
          />
        ) : null}
      </div>

      {showStageRail && (
        <ol className="nirmal-v2-stage-rail" aria-label={`Pipeline stages for ${itemLabel}`}>
          {STAGE_ORDER.map((stageKey) => {
            const info = STAGE_DISPLAY[stageKey];
            const run = stageByKey.get(stageKey);
            const runState = run?.state ?? (currentStage === stageKey && isActive ? 'running' : 'queued');
            const isCurrent = currentStage === stageKey && runState !== 'skipped' && runState !== 'completed';
            const srState = runState === 'skipped'
              ? `Skipped${run?.reason ? `: ${run.reason}` : ''}`
              : runState === 'completed'
                ? 'Complete'
                : runState === 'failed'
                  ? 'Failed'
                  : runState === 'paused'
                    ? 'Paused'
                    : runState === 'running'
                      ? 'Running'
                      : isCurrent
                        ? 'Current stage'
                        : 'Waiting';
            return (
              <li
                key={stageKey}
                className={`nirmal-v2-stage-chip nirmal-v2-stage-chip-${runState}${isCurrent ? ' nirmal-v2-stage-chip-current' : ''}`}
                aria-current={isCurrent ? 'step' : undefined}
                title={`${info.label}: ${srState}`}
              >
                <span className="nirmal-v2-stage-chip-icon" aria-hidden="true">{info.icon}</span>
                <span className="nirmal-v2-stage-chip-text">{info.label}</span>
                <span className="nirmal-v2-sr-only"> ({srState})</span>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
