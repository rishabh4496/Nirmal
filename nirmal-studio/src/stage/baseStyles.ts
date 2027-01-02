/**
 * Default styles for the Stage 3 stage/timeline/drawer components.
 * Everything sits in `@layer base`, so the `@layer components` rules in `src/styles` always win. Unlayered
 * rules would beat them: that is why `.op-paint-surface` and `.op-crop-handle` lost their own styling.
 * Class rules are structural (geometry the components depend on); `:where()` rules are visual defaults.
 * Motion is limited to transform, opacity and clip-path.
 */
const CSS = `
@layer base {
.op-optical-stage{position:relative;width:100%;height:100%;min-width:0;min-height:0;overflow:hidden}
.op-viewport{position:absolute;inset:0;overflow:hidden;touch-action:none;user-select:none}
.op-viewport[data-panning]{cursor:grabbing}
.op-world{position:absolute;left:0;top:0;transform-origin:0 0;transform:translate3d(var(--op-pan-x,0px),var(--op-pan-y,0px),0) scale(var(--op-scale,1))}
.op-world .op-layer{position:absolute;inset:0;width:100%;height:100%;max-width:none;display:block;object-fit:fill}
.op-viewport[data-pixelated] .op-layer{image-rendering:pixelated}
.op-compare-overlay{position:absolute;inset:0;pointer-events:none;--op-split-x:50%}
.op-compare-side{position:absolute;inset:0;overflow:hidden}
.op-compare-side[data-side=left]{clip-path:inset(0 calc(100% - var(--op-split-x)) 0 0)}
.op-compare-side[data-side=right]{clip-path:inset(0 0 0 var(--op-split-x))}
.op-divider-track{position:absolute;inset:0;z-index:2;transform:translate3d(var(--op-split-x),0,0)}
.op-divider{position:absolute;top:0;bottom:0;left:-14px;width:28px;pointer-events:auto;cursor:ew-resize;touch-action:none}
.op-loupe{position:absolute;z-index:3;left:0;top:0;display:flex;pointer-events:none;will-change:transform}
.op-crop-box{position:absolute;touch-action:none}
.op-crop-handle{position:absolute;width:14px;height:14px;margin:-7px 0 0 -7px;transform:scale(var(--op-inv-scale,1));pointer-events:auto;touch-action:none}
.op-brush-cursor{position:absolute;left:0;top:0;border-radius:50%;pointer-events:none}
.op-track{position:relative;height:28px;touch-action:none;cursor:pointer;overflow:clip;overflow-clip-margin:8px}
.op-track-marker{position:absolute;inset:0;pointer-events:none}
.op-span{position:absolute;top:4px;bottom:4px;min-width:3px}
.op-trim-handle{position:absolute;top:0;bottom:0;width:10px;margin-left:-5px;cursor:ew-resize;touch-action:none}

:where(.op-optical-stage,.op-timeline-strip,.op-drawer){color:var(--op-ink,#e8ecf4);font-size:12px;font-variant-numeric:tabular-nums}
:where(.op-optical-stage){background:transparent}
:where(.op-glass){background:var(--op-glass,rgba(14,17,24,.84));border:1px solid var(--op-rim,rgba(255,255,255,.1));border-radius:10px;box-shadow:inset 0 1px 0 rgba(255,255,255,.06),0 8px 24px rgba(0,0,0,.35)}
:where(.op-float){position:absolute;display:flex;flex-wrap:wrap;align-items:center;gap:4px;padding:6px;max-width:calc(100% - 16px);z-index:5}
:where(.op-hud){top:8px;right:8px;justify-content:flex-end}
:where(.op-toolbar){left:8px;bottom:8px}
:where(.op-paint-bar){left:50%;bottom:56px;transform:translateX(-50%);width:max-content}
:where(.op-btn){display:inline-flex;align-items:center;gap:4px;padding:3px 9px;border-radius:999px;border:1px solid transparent;background:transparent;color:inherit;cursor:pointer;white-space:nowrap;transition:opacity .16s cubic-bezier(.22,1,.36,1),transform .16s cubic-bezier(.22,1,.36,1)}
:where(.op-btn:hover){background:rgba(255,255,255,.08)}
:where(.op-btn:active){transform:scale(.96)}
:where(.op-btn:disabled){opacity:.4;cursor:default}
:where(.op-btn[aria-pressed=true],.op-btn[aria-current=step]){border-color:var(--op-accent,var(--op-mode-accent,#22d3ee));background:rgba(255,255,255,.1)}
:where(.op-sep){width:1px;align-self:stretch;background:rgba(255,255,255,.12)}
:where(.op-muted){opacity:.65}
:where(.op-warn){color:#fbbf24}
:where(.op-error){color:#f87171}
:where(.op-field){background:var(--op-well,rgba(0,0,0,.35));color:inherit;border:1px solid var(--op-border-strong,rgba(255,255,255,.14));border-radius:6px;padding:2px 6px}
:where(.op-stage-empty){position:absolute;inset:0;display:grid;place-items:center;text-align:center;padding:24px;pointer-events:none}
:where(.op-fade-in){animation:op-fade .22s cubic-bezier(.22,1,.36,1) both}
:where(.op-paint-surface){opacity:.45}
:where(.op-brush-cursor){border:calc(1.5px * var(--op-inv-scale,1)) solid #fff;mix-blend-mode:difference}
:where(.op-crop-box){border:calc(1.5px * var(--op-inv-scale,1)) solid #fff;box-shadow:0 0 0 100000px rgba(0,0,0,.45)}
:where(.op-crop-handle){background:#fff;border:1px solid #000;border-radius:3px}
:where(.op-divider)::after{content:'';position:absolute;top:0;bottom:0;left:13px;width:2px;background:#fff;box-shadow:0 0 6px rgba(0,0,0,.6)}
:where(.op-side-label){position:absolute;bottom:108px;padding:2px 8px;max-width:40%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
:where(.op-loupe){gap:2px;padding:4px}
:where(.op-loupe figure){margin:0;text-align:center}
:where(.op-timeline-strip){display:flex;flex-direction:column;gap:6px;padding:8px 10px;min-width:0}
:where(.op-row){display:flex;flex-wrap:wrap;align-items:center;gap:8px;min-width:0}
:where(.op-grow){flex:1 1 auto;min-width:0}
:where(.op-track){background:var(--op-well,rgba(255,255,255,.06));border-radius:6px}
:where(.op-span){background:#22d3ee;border:0;padding:0;border-radius:3px;cursor:pointer}
:where(.op-span[data-kind=blur]){background:#f59e0b}
:where(.op-span[data-kind=face_mosaic]){background:#a78bfa}
:where(.op-span[data-kind=manual]){background:#10b981}
:where(.op-span[data-excluded]){opacity:.28}
:where(.op-span[data-selected]){outline:2px solid #fff}
:where(.op-span[data-badge])::after{content:'⚑';position:absolute;top:-7px;right:-2px;color:#fbbf24;font-size:11px}
:where(.op-playhead){position:absolute;top:-2px;bottom:-2px;left:-1px;width:2px;background:var(--op-ink,#fff)}
:where(.op-trim-shade){position:absolute;inset:0;background:rgba(15,23,42,.18);transform-origin:0 0;pointer-events:none}
:where(.op-trim-handle)::after{content:'';position:absolute;top:0;bottom:0;left:4px;width:2px;background:var(--op-accent,var(--op-mode-accent,#22d3ee))}
:where(.op-stage-steps){display:flex;flex-wrap:wrap;gap:4px;align-items:center;list-style:none;margin:0;padding:0}
:where(.op-step){position:relative;overflow:hidden;padding:2px 9px;border-radius:999px;border:1px solid var(--op-border-subtle,rgba(255,255,255,.12));color:var(--op-ink-muted,inherit);opacity:.78}
:where(.op-step[data-status=done]){opacity:.85}
:where(.op-step[data-status=active]){opacity:1;border-color:var(--op-accent,var(--op-mode-accent,#22d3ee))}
:where(.op-step-fill){position:absolute;inset:auto 0 0 0;height:2px;transform-origin:0 0;background:var(--op-accent,var(--op-mode-accent,#22d3ee))}
:where(.op-drawer){display:flex;flex-direction:column;gap:6px;padding:10px;min-height:0;height:100%;overflow:hidden;animation:op-rise .24s cubic-bezier(.22,1,.36,1) both}
:where(.op-drawer-body){flex:1 1 auto;min-height:0;overflow:auto;margin:0;padding:0;list-style:none}
:where(.op-problem){display:flex;gap:10px;align-items:flex-start;padding:8px;border-bottom:1px solid rgba(255,255,255,.08)}
:where(.op-log-line){display:flex;gap:8px;font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-word;content-visibility:auto;contain-intrinsic-size:auto 18px}
@keyframes op-fade{from{opacity:0}to{opacity:1}}
@keyframes op-rise{from{opacity:0;transform:translate3d(0,12px,0)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){.op-optical-stage *,.op-timeline-strip *,.op-drawer,.op-drawer *{animation:none!important;transition:none!important}}
}
`

const STYLE_ID = 'op-stage-base-styles'

export function ensureStageStyles(): void {
  if (typeof document === 'undefined' || document.getElementById(STYLE_ID)) return
  const style = document.createElement('style')
  style.id = STYLE_ID
  style.textContent = CSS
  document.head.appendChild(style)
}
