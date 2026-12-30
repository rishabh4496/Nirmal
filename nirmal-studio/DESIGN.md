# Nirmal Studio — Design System & UI Architecture Specification (`v1.3.0`)

**Approved Direction:** Option 1 — **Pro Reference Monitor**  
**Approved Shell:** Option A — **Compact Left Rail + Consolidated 3-Layer Token CSS**  
**Skill Pipeline:** `ui-ux-pro-max` + `design-system` + `impeccable` + `ui-styling` + `unslop` + `taste-copywriting` + `liquid-glass-design` (HUD-only restraint) + `react-performance` + `frontend-a11y` + `loop-design-check`

---

## 1. Visual Philosophy & Guardrails

- **Monitor-first neutrality:** Obsidian charcoal chrome (`#171A1D` / `#202428` / `#292E33`) surrounds an opaque near-black preview matte (`#101214`) in **both** dark and light themes so video color judgment never shifts.
- **Restrained color semantics:** Accent blue (`#79BFFF` dark / `#005FAE` light) is reserved strictly for active navigation, primary CTA, wipe divider, focus rings, and progress fills. Semantic green/amber/red are reserved for live readiness, warnings, and errors.
- **Flat hierarchy:** Panels use crisp 1px borders (`--nrm-border`) and surface stepping — zero panel drop shadows, zero aurora orbs, zero neon gradient glows, zero decorative ambient animation. Shadows appear only on floating menus, popovers, and dialogs.
- **HUD-only glass restraint:** Subtle translucent frosted chrome (`backdrop-filter: blur(12px)`) is allowed ONLY on the floating preview HUD pill over the matte and floating popovers — NEVER stacked over video content or inspector cards, and **strictly stripped** (`backdrop-filter: none`, opaque surface, zero shadows/transforms) when `data-nirmal-lite="on"`, `data-nirmal-gpu-saver="active"`, or `data-nirmal-motion="off"`.
- **Single icon language:** All UI icons use consistent `1.75px` stroke monochrome SVGs (`aria-hidden="true"`). Zero decorative emojis (`✦`, `⚡`, `●`, `○`, `▶`, `❚❚`, `🌙`, `☀`) in buttons, labels, or badges.
- **Plain workstation copy:** Clear, factual desktop terminology — no marketing hype (`M3 Expressive`, `2027 Pro NLE`, `Zero-GPU`), no shouting uppercase badges where normal labels work, and strict honesty separating `http_ready` from `processing_workers_ready` and graceful **Stop** from **Cancel**.

---

## 2. Three-Layer Design Token Architecture

All styles consolidate into a single CSS entrypoint (`src/index.css`) importing Tailwind v4 (`@import "tailwindcss";`) and a clean three-layer token file (`src/studio-tokens.css`), organized strictly into `@layer base`, `@layer components`, and `@layer utilities` with **zero `!important` override soup** (keeping `!important` exclusively for explicit Lite / GPU-Saver / Reduced-Motion kill switches if strictly required).

### Layer 1 — Primitives (`@theme` + `:root`)

- **Spacing (strict 4px grid):** `4px`, `8px`, `12px`, `16px`, `20px`, `24px`, `32px`. Standard control heights: `28px` (compact) / `32px` (comfortable).
- **Radii:** `--nrm-radius-xs: 2px`, `--nrm-radius-sm: 4px`, `--nrm-radius-md: 6px`, `--nrm-radius-lg: 8px`, `--nrm-radius-pill: 9999px` (only for small status dots/switches, never oversized buttons or cards).
- **Typography:**
  - UI sans: `'Segoe UI Variable', 'Segoe UI', system-ui, -apple-system, sans-serif`
  - Numeric / timecode / path mono: `'Cascadia Code', 'Cascadia Mono', ui-monospace, Consolas, monospace` with `font-variant-numeric: tabular-nums`
  - Minimum readable floor: `0.75rem` (`12px`) for micro-labels/badges, `0.8125rem` (`13px`) for controls/meta, `0.875rem` (`14px`) for body, `1.125rem` (`18px`) for view headings (`<h1>`).
- **Motion:** Hover `100ms ease-out`, selection `140ms ease-out`, panel/popover `180ms ease-out`. Disabled under `prefers-reduced-motion: reduce`, `data-nirmal-motion="off"`, `data-nirmal-lite="on"`, or `data-nirmal-gpu-saver="active"`.

### Layer 2 — Semantic Tokens (`html[data-nirmal-theme="..."]`)

| Semantic Token | `mineral` (Default Dark) | `slate` (Cool Dark) | `paper` (Light) | `high-contrast` |
|---|---|---|---|---|
| `--nrm-bg-app` | `#171A1D` | `#141920` | `#F3F5F6` | `#000000` |
| `--nrm-bg-panel` | `#202428` | `#1C232C` | `#FFFFFF` | `#0B0D10` |
| `--nrm-bg-raised` | `#292E33` | `#252E3A` | `#E9ECEF` | `#161A20` |
| `--nrm-bg-matte` | `#101214` | `#0C1015` | `#101214` | `#000000` |
| `--nrm-text-primary` | `#F2F4F6` | `#EEF2F7` | `#1C2329` | `#FFFFFF` |
| `--nrm-text-muted` | `#A8B0B8` | `#9CA8B7` | `#56616A` | `#D8E0E8` |
| `--nrm-border` | `#3B4249` | `#364252` | `#CBD2D8` | `#8CA0B5` |
| `--nrm-border-strong` | `#515B64` | `#4A5A6E` | `#9AA6B2` | `#FFFFFF` |
| `--nrm-accent` | `#79BFFF` | `#82C4FF` | `#005FAE` | `#7CC4FF` |
| `--nrm-on-accent` | `#101214` | `#0C1015` | `#FFFFFF` | `#000000` |
| `--nrm-success` | `#56C596` | `#56C596` | `#167346` | `#6EE7B7` |
| `--nrm-warning` | `#E6B45E` | `#E6B45E` | `#835000` | `#FCD34D` |
| `--nrm-danger` | `#F47D7D` | `#F47D7D` | `#B42318` | `#FCA5A5` |
| `--nrm-shadow-popover` | `0 10px 28px rgba(0,0,0,0.32)` | `0 10px 28px rgba(0,0,0,0.36)` | `0 6px 18px rgba(15,23,42,0.10)` | `none` |

### Layer 3 — Component Tokens

- `--nrm-rail-bg: var(--nrm-bg-panel)`
- `--nrm-topbar-bg: var(--nrm-bg-panel)`
- `--nrm-inspector-bg: var(--nrm-bg-raised)`
- `--nrm-viewer-matte: var(--nrm-bg-matte)`
- `--nrm-control-bg: var(--nrm-bg-panel)`
- `--nrm-control-hover: var(--nrm-bg-raised)`
- `--nrm-focus-ring: 0 0 0 2px var(--nrm-bg-app), 0 0 0 4px var(--nrm-accent)`
- `--nrm-hud-bg: rgba(23, 26, 29, 0.88)` (solid `var(--nrm-bg-panel)` under Lite / GPU Saver)

---

## 3. Shell Layout & Contract Preservation (Option A)

- **Compact Left Rail (`64px`):** Owns workspace routing. Preserves exact tab IDs `['overview', 'scan', 'workflow', 'queue', 'adapters', 'system']` and ARIA `role="tablist"` / `role="tab"` / `aria-controls` contracts required by `studioWorkspace.test.ts`.
  - Visible label for `adapters` updates cleanly to **`Models`** (keeping `id: 'adapters'`).
  - Remove duplicate `Scan` / `Models` / `Queue` navigation links inside `ProStudioWorkspace` right inspector.
  - Keep a proper single `<h1>` per active view (including when `ProStudioWorkspace` renders on `overview`).
- **Slim Single-Row Top Command Bar (`48px`):**
  1. Workspace title / active source filename
  2. Primary `Add Video` button
  3. **Approved Feature 2:** Compact **GPU VRAM, Readiness & Manual Unload Pill** (`GET /api/v2/health`, `GET /api/v2/capabilities` >=5s poll, `POST /api/v1/preview/unload`)
  4. **Approved Feature 3:** Compact **1-Click Model Status, Quick Download & Kukkiri Adoption Popover** (`GET /api/v1/models/hub`, download/cancel, `import-kukkiri`, `PUT /api/v1/models/huggingface-token`)
  5. Quiet Theme (`Dark`/`Light`) + `Lite Mode` toggle + `Display` preferences trigger (removing the awkward floating corner button overlap)
- **Main Studio Stage (`overview` — `ProStudioWorkspace`):**
  - Neutral `#101214` before/after split comparison monitor + HUD bar + **Approved Feature 1: Real Mosaic Span Markers, Click-to-Seek & Revision-Safe Toggle** (`GET /api/v1/jobs/{id}/spans`, `PATCH /api/v1/jobs/{id}/spans/{span_id}`, optimistic `expected_revision`, honest empty state when no scan exists).
  - Right Inspector (`320px`): Saved Profiles bar, Mix-and-Match stages (Demosaic, 4× Upscale, Subtitles), primary `Render Frame` & `Start Job` actions.

---

## 4. Accessibility & Honesty Rules

- Every theme (`mineral`, `slate`, `paper`, `high-contrast`) MUST meet WCAG 2.1 AA (`>= 4.5:1` body text, `>= 3:1` controls/borders) across ALL tabs including `RuntimeSetupCard.tsx` and `ModelHubPanel.tsx`.
- Every animated element MUST respect `@media (prefers-reduced-motion: reduce)` and `data-nirmal-lite="on"` / `data-nirmal-gpu-saver="active"`.
- Zero fake metrics: never invent GPU temperature/fan/percentage or synthetic spans; show honest empty states when core or scan data is absent.
- Preserve `PREFERENCES_STORAGE_KEY` (`nirmal.studio-preferences.v1`), `PROFILES_STORAGE_KEY` (`nirmal.studio.profiles.v2`), `data-nirmal-*` root attributes, and all existing test contracts.
