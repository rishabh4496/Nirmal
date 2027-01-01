# Handoff: `s4-installer-art` (SA-02-CLAUDE1B)

- **Branch:** `t3/sa-02-claude1b-stage-4-optical-prism` (worktree branch; the task name was `revamp/s4-installer-art`)
- **Base:** `e72885e` (Stage 3 Optical Prism UI gate)
- **Stage:** 4 (Pillar E installer art and splash polish)
- **Status:** Deliverables complete and verified by command. Not verified on a Windows machine: a live Tauri splash timing run, and Inno Setup compilation (`ISCC.exe` is not available on this host; see Open items).

## Changed files

| File | Change |
|---|---|
| `packaging/windows/art/wizard-banner.bmp` | NEW. 164 x 314, 24-bit BI_RGB BMP (Inno standard wizard banner) |
| `packaging/windows/art/wizard-banner@2x.bmp` | NEW. 328 x 628, 24-bit BI_RGB BMP (200% banner) |
| `packaging/windows/art/wizard-small.bmp` | NEW. 55 x 58, 24-bit BI_RGB BMP (header emblem) |
| `packaging/windows/art/wizard-small@2x.bmp` | NEW. 110 x 116, 24-bit BI_RGB BMP (200% emblem) |
| `packaging/windows/art/bootstrapper-theme.json` | NEW. Shared token manifest for the bootstrapper, Inno, splash and Studio |
| `nirmal-studio/splash/index.html` | Inline `<style>` moved out to `splash.css`. Emblem redrawn from `icon.svg`. `#milestone` and `#status-meta` kept |
| `nirmal-studio/splash/splash.css` | NEW. Tokens mirrored from `tokens.css`, static grain, 1px rim, `scaleX` prism beam |
| `nirmal-studio/tests/installerArtAndSplash.test.ts` | NEW. 59 tests (BMP headers and corners, manifest alignment, CSP, DOM contract, motion rules) |
| `docs/handoffs/s4-installer-art.md` | NEW. This file |

Untouched (as required): `packaging/windows/nirmal.iss`, `packaging/bootstrapper/*`, `packaging/*.ps1`, `nirmal-studio/splash/splash.ts`, `nirmal-studio/package.json`, `nirmal-studio/src/*`, `nirmal-studio/src-tauri/*`, and all contracts.

The BMP generator was a scratch script at `C:/Users/rishr/AppData/Local/Temp/nirmal-s4-art/gen_art.py`. It is not committed. The generated BMPs are the artifacts. The script is outside the repo and can be re-run with `F:\Nirmal\.venv\Scripts\python.exe -I gen_art.py <art dir>`.

## Design decisions

- **Art.** The prism geometry is copied from `icon.svg` (512-unit space), so the wizard art matches the app icon. Rendering is 4x supersampled and box-downsampled. Corners stay exactly `#090A0D`, which the test checks. Banner: icon scaled 0.40x (0.8x at 2x) to run the incoming white beam off the left edge and the four spectral rays off the right. Emblem: the full squircle icon, clipped and rimmed, fit to the canvas.
- **Tokens.** `bootstrapper-theme.json` uses the values from `tokens.css` (dark default) and `themes.ts`. The accents are `demosaic` `#22D3EE`, `deblur` `#F59E0B`, `upscale` `#A78BFA`, `convertSubtitles` `#10B981`. `springCurve` is `cubic-bezier(0.22, 1, 0.36, 1)`. `startupMilestones` uses the same phases and labels as `splash.ts`.
- **Splash tokens are mirrored, not imported.** The splash is a separate Tauri window, so `splash.css` redeclares the `--op-*` custom properties by name and value rather than importing `tokens.css`. The test fails on any drift.
- **Splash motion.** Compositor-only. The beam animates `transform: scaleX(...)` from `transform-origin: left`, with `opacity`. There are no transitions and no `transition: all`. Nothing animates width, height, top, left, margin or padding. `prefers-reduced-motion` freezes the beam at `scaleX(0.6)`.
- **CSP.** `index.html` has no inline script, no `<style>` block, no inline handlers and no `style=` attributes. It loads `./splash.css` and `./splash.ts` (both external). Tauri CSP `script-src 'self'` is unchanged.
- **DOM contract.** The test extracts every `querySelector('#...')` from `splash.ts` and checks the ID exists in `index.html`. Only `#milestone` and `#status-meta` are queried.

## Exact commands and results

All commands were run from `F:\T3-worktrees\Nirmal\t3-9b84dc4b-f88280106d20590b` (and `nirmal-studio/` where noted). Exit codes are the shell's.

1. BMP generation (scratch script, outside repo):
   `F:\Nirmal\.venv\Scripts\python.exe -I gen_art.py "F:/T3-worktrees/.../packaging/windows/art"` → **exit 0**. Corners `(9, 10, 13)` for all four files.
2. Header and pixel measurement (Pillow and `struct`, read-only):
   - `wizard-banner.bmp`: `BM`, 164x314, 24 bpp, compression 0, offset 54, file 154,542 B, spectral px 1,485 / 51,496 (2.9%)
   - `wizard-banner@2x.bmp`: `BM`, 328x628, 24 bpp, compression 0, offset 54, file 618,006 B, spectral px 6,019 / 205,984 (2.9%)
   - `wizard-small.bmp`: `BM`, 55x58, 24 bpp, compression 0, offset 54, file 9,798 B, spectral px 212 / 3,190 (6.6%)
   - `wizard-small@2x.bmp`: `BM`, 110x116, 24 bpp, compression 0, offset 54, file 38,566 B, spectral px 815 / 12,760 (6.4%)
3. Visual check: rendered PNG previews (scratch dir) reviewed. Defect found and fixed: the emblem rim was a sharp rectangle clipped by the squircle, producing stray edge lines. Now a rounded outline (corner radius 107.5).
4. Test suite:
   `cd nirmal-studio && node --test tests/installerArtAndSplash.test.ts` → **exit 0**, `tests 59 / pass 59 / fail 0`.
5. Mutation check (proves the suite can fail): injected `transition: all`, a `width` keyframe and an inline `<script>` into the splash files. Result: **exit 1**, `fail 3` (no inline script, no `transition: all`, keyframes non-compositor). Files restored from backup, `cmp` identical, rerun **exit 0**, `pass 59`.
6. Vite build through a temporary junction:
   - `New-Item -ItemType Junction -Path nirmal-studio\node_modules -Target F:\Nirmal\nirmal-studio\node_modules` → junction created.
   - `./node_modules/.bin/vite build --outDir C:/Users/rishr/AppData/Local/Temp/nirmal-s4-art/dist --emptyOutDir` → **exit 0**, `562 modules transformed`, `built in 495ms`. `dist/splash/index.html` links `assets/splash-*.css` (3.39 kB) and `assets/splash-*.js` (1.01 kB).
   - The only warning is the chunk-size notice for the main bundle (778 kB), which predates this change (Stage 3 baseline).
   - The junction is removed before the commit (see cleanup below).
7. Typecheck of the test project: `./node_modules/.bin/tsc -p tsconfig.tests.json --noEmit` → exit 2. Total 176 errors across the repo, of which 5 are in the new file. All 5 are TS2591 (`Cannot find name 'node:...'` / `Buffer`) because `@types/node` is not in `devDependencies`. This is the same gap that affects every existing `node:test` file (for example `convertClient.test.ts`). The new file has no other type errors.

## Cleanup pass (before proposing merge)

- Junction `nirmal-studio/node_modules` removed with `cmd /c rmdir` (removes the link only, not the target). Target `F:\Nirmal\nirmal-studio\node_modules` verified still present.
- `dist/` and scratch outputs are outside the repo (`C:/Users/rishr/AppData/Local/Temp/nirmal-s4-art/`).
- No temporary `.py`, `.bak` or build output in the worktree. `git status` shows only the owned paths.

## Open items for the lead

1. **`npm test` script not updated.** `nirmal-studio/package.json` is owned by the lead. Add `tests/installerArtAndSplash.test.ts` to the `test` script. Until then, the suite runs only by direct `node --test` invocation.
2. **`@types/node` missing.** Needed for typecheck of every `node:test` file. Pre-existing. Not added here because `package.json` is out of scope.
3. **Inno wiring (SA-08, `nirmal.iss`).** Reference `packaging/windows/art/wizard-banner.bmp` as the wizard image and `wizard-small.bmp` as the small image. The `@2x` files are provided for HiDPI consumers. `nirmal.iss` is not touched here. `ISCC.exe` is not installed on this host (`iscc_available: false` in `REVAMP_STATE.json`), so the script has not been compiled.
4. **Windows runtime verification not performed.** The `<150 ms` splash time-to-first-paint and the smoothness of the beam have not been measured in a live Tauri/WebView2 run. Static checks and the Vite build pass; live Windows behavior still needs a run.
5. **Branch name.** The task named `revamp/s4-installer-art`, but the worktree is on `t3/sa-02-claude1b-stage-4-optical-prism`. The commit is on the worktree branch.
