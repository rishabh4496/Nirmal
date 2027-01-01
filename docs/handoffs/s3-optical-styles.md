# Handoff: `s3-optical-styles` (SA-02-CLAUDE1B)

- **Branch:** `t3/sa-02-claude1b-stage-3-optical-prism-css` (base `8d79d2d`)
- **Stage:** 3
- **Status:** Complete, with one expected legacy test failure (see below). `vite build` passes.

## Changed files

- `nirmal-studio/src/styles/{tokens,app,stage,compare,paint,strip,deck,drawers}.css`: filled the Stage 3 stubs.
- `nirmal-studio/src/index.css`: 4,874-line monolith replaced by a 12-line import barrel.
- Deleted `nirmal-studio/src/studio-tokens.css` and `nirmal-studio/src/styles/studio-layouts.css`.
- `docs/handoffs/s3-optical-styles.md` (this file).
- Untouched: `components/upscale/upscale.css`, contracts, stores, all `.ts`/`.tsx`, `package.json`, tests.

## Before merging

1. **Merge together with the SA-01 / SA-03 / SA-04 shells.** The legacy `App.tsx` UI relied on the removed
   stylesheets, so on this branch alone most of it renders unstyled. The build does not detect this.
2. **`npm test` is 337/338.** `tests/restorationSpecialistsPanel.test.ts` ("contains zero emojis, raw hex
   colors, ...") reads `src/index.css` and requires a `/* P2-E2: RestorationSpecialistsPanel */` block.
   The barrel does not contain it. Empty marker comments would pass vacuously, so none were added.
   Owner: SA-04 (test migration). The legacy `.nrm-restoration-*` styles are gone with that block.
3. **`tests/studioLayouts.test.ts` and `src/lib/studioLayouts.ts` still pass but are now inert visually:**
   no stylesheet targets `data-nirmal-layout` any more.

## Compatibility kept in `tokens.css`

- `upscale.css` takes its `--nrm-*` variables from the deleted `studio-tokens.css`, so they are now aliases
  of `--op-*`. The few `--pro-*` names still read by TSX are aliased too. Remove once those panels retire.
- `@theme inline` keeps `--spacing: 4px`, `--font-sans`, `--font-mono` for Tailwind utilities.
- `data-nirmal-theme="paper"` maps to Frosted Silica and `high-contrast` keeps an override.
  `slate` now renders as the default dark theme.
- `data-nirmal-motion`, `data-nirmal-lite`, `data-nirmal-gpu-saver` zero the transition duration tokens.
  Keyframe animations only honour the OS `prefers-reduced-motion` setting.

## Integration contract for sibling worktrees

Component rules are in `@layer components`, so Tailwind utilities can override them.

**Root:** put `.op-studio-root`, `data-optical-theme` and `data-workflow-mode` on the shell element.
`<Scene/>` stays behind it (z-index 0).

**Grid:** `.op-studio-grid` areas are `bin | lsplit | stage | rsplit | deck`, with `dock` and `drawer` rows
under `stage`. `.op-media-bin`, `.op-splitter--left/--right`, `.op-optical-stage`, `.op-specialist-deck`,
`.op-timeline-strip` and `.op-drawer` place themselves. `.op-studio-center` is an optional wrapper for
stage + strip + drawer. Set `data-left-bin="closed"` on the grid to collapse the bin.

**CSS variables the components/stores write:**

| Variable | Value | Set on |
|---|---|---|
| `--op-left-bin-w`, `--op-right-deck-w`, `--op-bottom-drawer-h` | px | root |
| `--op-split-x`, `--op-loupe-x`, `--op-loupe-y` | **percent** (`splitCurtainX * 100 + '%'`) | compare overlay or ancestor |
| `--op-playhead-x` | percent | `.op-playhead` |
| `--op-pan-x`, `--op-pan-y` / `--op-zoom` | px / unitless | `.op-stage-canvas-wrap` or ancestor |
| `--op-brush-x`, `--op-brush-y`, `--op-brush-d` | px | `.op-brush-anchor` |
| `--op-progress` | 0..1 | `.op-progress__fill` |
| `--op-span-confidence` | 0..1 | `.op-span-pill` |

**Structure that matters:**

- `.op-split-divider` and `.op-loupe-anchor` are full-size layers; `.op-split-handle` and `.op-loupe` go
  inside them. Apply `.op-compare-layer--a` to a viewport-sized layer, not inside the zoomed wrapper,
  or the clip edge will not line up with the divider.
- `.op-playhead` is a full-track layer inside `.op-scrubber-track`.
- `.op-slide-drawer` opens with `data-open="true"` (or `data-state="open"`).
- Span pills: `.op-span-pill--mosaic|blur|face|manual`, plus `--excluded`.
- Selected state uses `aria-pressed` / `aria-selected` / `aria-checked` / `data-active="true"`.

## Verification

Run from `nirmal-studio/` through a temporary `node_modules` junction to `F:\Nirmal\nirmal-studio\node_modules`,
removed before commit.

| Command | Exit | Result |
|---|---|---|
| `npm run build` (before changes) | 0 | built |
| `npm test` (before changes) | 0 | 338 pass, 0 fail |
| `npm run build` (after) | 0 | `main-*.css` 79.03 kB (gzip 14.23 kB) |
| `npm test` (after) | 1 | 337 pass, 1 fail (item 2 above) |
| `grep -rnE "transition\s*:\s*all" src/styles/*.css` | 1 | no matches |
| Scripted audit of `src/styles/*.css` | 0 | 30 transition entries, 13 keyframe declarations, 0 violations |

The audit allows only `transform`, `opacity`, `clip-path`. The one extra item is `visibility` on
`.op-slide-drawer` (`0s`, delayed on close), a discrete flip that removes the closed drawer from tab order.

**Render check:** the built CSS was loaded into a static HTML fixture in headless Edge (1440x860), in
Obsidian/Deblur and Silica/Upscale. Grid rects, theme ink, mode accent, `clip-path` at 50%, playhead at 33%
and the hidden closed drawer matched expectations. This is not a test of the real React components,
which are still stubs, and 120 Hz frame timing was not measured.
