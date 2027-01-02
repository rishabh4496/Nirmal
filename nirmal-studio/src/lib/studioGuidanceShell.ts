/** Guidance for the Optical Stage (tiers, tools, HUD), the workspace layout, scene effects and the five themes. */
import type { StudioGuidance } from './studioGuidance.ts'

export const SHELL_GUIDANCE = {
  // ---- Stage tiers and tools -------------------------------------------------------------
  'stage.source': {
    title: 'Source',
    whatItDoes: 'Shows the untouched frame from your file, with no restoration applied.',
    clipEffect: 'Your clip looks exactly as captured. Restored layers are hidden, but the cached Tier 1 and Tier 2 results are kept, so switching back is instant.',
    recommendation: 'Use it to compare against the restored result, or to see what the original footage really looks like at this frame.',
    speedVram: 'Instant · no GPU work',
  },
  'stage.tier1': {
    title: 'Tier 1 Fast',
    badge: 'Scrubbing',
    whatItDoes: 'A quick single-frame restoration, usually under 100 ms, rendered while you scrub or pause.',
    clipEffect: 'Restores the frame you are on with the current model and settings, without looking at neighbouring frames. Flicker over time may differ from the final render.',
    recommendation: 'Use it to dial in strength, coverage and the model as you move through the clip.',
    speedVram: 'Fastest · single-frame pass',
  },
  'stage.tier2': {
    title: 'Tier 2 Temporal',
    badge: 'Best quality',
    whatItDoes: 'A slower pass that uses a short window of neighbouring frames, so the restoration stays steady over time. It replaces Tier 1 when ready, usually within about 900 ms.',
    clipEffect: 'Removes the one-frame flicker Tier 1 can show, and follows the temporal window setting. The frame is close to what the full run will produce.',
    recommendation: 'Use it when judging the final look, or when a pause lands on a frame you want to approve.',
    speedVram: 'Slower · uses the temporal window (9–17 frames), so more VRAM',
  },
  'stage.pin': {
    title: 'Pin Snapshot',
    whatItDoes: 'Freezes the result on screen, whichever tier the view shows, into slot A or B so you can compare it later.',
    clipEffect: 'Nothing changes in your clip. A pinned snapshot is kept in memory for this session only.',
    recommendation: 'Pin a Tier 1 result before changing a setting, change it, pin again, then compare A vs B.',
    speedVram: 'Instant · keeps one image per slot in memory',
  },
  'stage.compare': {
    title: 'Compare',
    whatItDoes: 'Splits the viewer so two images sit side by side with a draggable divider. The dropdown chooses the pair.',
    clipEffect: 'The clip is unchanged. Only the view is split.',
    recommendation: 'Use Source vs Live for a quick before and after, or Snapshot A vs B after pinning two results.',
    speedVram: 'Instant · view only',
  },
  'stage.loupe': {
    title: 'Loupe',
    whatItDoes: 'A magnifier that follows the pointer and shows a zoomed patch of the live result beside the source.',
    clipEffect: 'No effect on the clip. The 2× and 4× buttons set the magnification.',
    recommendation: 'Inspect edges, mosaic seams and texture at pixel level without zooming the whole view.',
    speedVram: 'Instant · view only',
  },
  'stage.brush': {
    title: 'Brush',
    whatItDoes: 'Paints the areas to restore by hand. Turning it on switches Coverage to Manual Brush.',
    clipEffect: 'Only painted areas are restored; everything else passes through from the source. Box tracking can carry strokes across the span.',
    recommendation: 'Use it when the detector misses a region, or flags one you want left alone.',
    speedVram: 'Instant to paint · cost scales with the painted area',
  },
  'stage.region': {
    title: 'Region',
    whatItDoes: 'Draws a crop box over the frame. Only the boxed area is processed in the preview and in runs submitted from this session.',
    clipEffect: 'Pixels outside the box are not restored.',
    recommendation: 'Use it to test a small problem area quickly, or to leave an area alone.',
    speedVram: 'Smaller area = faster, and lighter on VRAM',
  },
  'stage.zoom': {
    title: 'Zoom',
    whatItDoes: 'Sets the view scale. Fit shows the whole frame; 100%, 200% and 400% show source pixels at that size.',
    clipEffect: 'No effect on the clip. Zoom only changes what you see.',
    recommendation: '100% or more to judge fine detail; Fit for composition.',
    speedVram: 'Instant · compositor only',
  },
  'stage.gpuRung': {
    title: 'GPU Rung',
    whatItDoes: 'Shows which acceleration path rendered the frame: R1 TensorRT-RTX, R2 compiled CUDA, R3 PyTorch CUDA FP16, and R4 the diagnostic CPU path.',
    clipEffect: 'Nothing changes in the clip. The CPU rung is far slower and is for troubleshooting only.',
    recommendation: 'If R4 appears unexpectedly, check the GPU driver and the Diagnostic CPU Fallback preference.',
    speedVram: 'R1 fastest · R4 slowest',
  },

  // ---- Workspace layout and panels ----------------------------------------------------------
  'layout.menu': {
    title: 'Layout',
    whatItDoes: 'Arranges the workspace: which panels are open and how wide they are. Double-click a floating bar to reset its width.',
    clipEffect: 'No effect on the clip.',
    recommendation: 'Pure Stage for full-screen grading; Fine Tuning when adjusting many settings.',
    speedVram: 'Instant',
  },
  'layout.balanced': {
    title: 'Balanced',
    whatItDoes: 'Opens the media bin, stage, inspector and timeline at standard widths.',
    clipEffect: 'No effect on the clip.',
    recommendation: 'The default for most work.',
  },
  'layout.focus': {
    title: 'Big Preview',
    whatItDoes: 'Hides the media bin and inspector, leaving the stage and timeline.',
    clipEffect: 'No effect on the clip.',
    recommendation: 'Judging the picture without panels in the way.',
  },
  'layout.cinema': {
    title: 'Pure Stage',
    whatItDoes: 'Hides every panel except the stage, for an unobstructed view.',
    clipEffect: 'No effect on the clip.',
    recommendation: 'Full-screen viewing and grading.',
  },
  'layout.tuning': {
    title: 'Fine Tuning',
    whatItDoes: 'Widens the specialist deck and narrows the media bin, for long lists of settings.',
    clipEffect: 'No effect on the clip.',
    recommendation: 'Working through model and tuning controls.',
  },
  'panel.bin': {
    title: 'Media Bin shelf',
    whatItDoes: 'Shows or hides the left shelf of media files.',
    clipEffect: 'No effect on the clip.',
    recommendation: 'Hide it to give the stage more room.',
  },
  'panel.deck': {
    title: 'Specialist Deck inspector',
    whatItDoes: 'Shows or hides the right-hand inspector with models, tuning and Run controls.',
    clipEffect: 'Hiding it does not change any setting.',
    recommendation: 'Keep it open while setting up a run.',
  },
  'panel.timeline': {
    title: 'Timeline and span strip',
    whatItDoes: 'Shows or hides the timeline, with detected spans and the trim range.',
    clipEffect: 'Hiding it does not change span or trim settings.',
    recommendation: 'Keep it open when you need to include or exclude spans.',
  },

  // ---- Scene effects, sliders and lite mode --------------------------------------------------
  'scene.effects': {
    title: 'Scene effects',
    whatItDoes: 'Chooses the animated 3D backdrop behind the glass panels: Prism Crystals, Spectral Aurora, Optical Tunnel, Mosaic Plaza, Temporal Helix, or Aperture Nebula.',
    clipEffect: 'Decoration only. The backdrop never touches your clip or the output.',
    recommendation: 'Pick a calm one for long sessions, or turn on Lite mode while a run needs the GPU.',
    speedVram: 'Uses GPU time for the 3D scene; Lite mode stops it',
  },
  'scene.motion': {
    title: 'Motion speed',
    whatItDoes: 'How fast the 3D backdrop animates. 1× is the normal pace; lower is calmer.',
    clipEffect: 'Animation only.',
    recommendation: 'Lower it when the motion distracts from judging colour.',
    speedVram: 'Animation only · no effect on processing',
  },
  'scene.intensity': {
    title: 'Prism intensity',
    whatItDoes: 'How strong the prism light and refraction look on the backdrop.',
    clipEffect: 'Decoration only.',
    recommendation: 'Reduce it for a quieter background.',
    speedVram: 'Animation only · no effect on processing',
  },
  'scene.lite': {
    title: 'Lite mode',
    whatItDoes: 'Turns off the 3D scene and the glass blur, leaving flat panels.',
    clipEffect: 'No effect on the clip.',
    recommendation: 'Turn it on during long runs or on a busy GPU.',
    speedVram: 'Frees the GPU time the backdrop uses',
  },

  // ---- Optical Prism themes ------------------------------------------------------------------
  'theme.menu': {
    title: 'Optical Prism theme',
    whatItDoes: 'Picks the colour look of the whole studio. The five themes below differ in surface, glass and default backdrop.',
    clipEffect: 'The theme changes how the interface looks. Your clip is not altered, but colour judgement depends on the surround.',
    recommendation: 'Reference Obsidian for colour work; Frosted Silica in bright rooms.',
    speedVram: 'Reference Obsidian uses the least GPU',
  },
  'theme.reference-obsidian': {
    title: 'Reference Obsidian',
    badge: 'Grading',
    whatItDoes: 'A static, near-black darkroom with neutral grading. No animation; the 3D backdrop is off.',
    clipEffect: 'Your clip is judged against a neutral dark surround, so colour reads true.',
    recommendation: 'Best for colour and detail work. Picking a 3D backdrop switches to Prism Caustics.',
    speedVram: 'Lowest GPU use · no animation',
  },
  'theme.prism-caustics': {
    title: 'Prism Caustics',
    whatItDoes: 'Dark glass with animated light caustics. Defaults to the Spectral Aurora backdrop.',
    clipEffect: 'Decoration only; the surround is darker than a light theme.',
    recommendation: 'A general-purpose dark theme with motion.',
    speedVram: 'Animated 3D · moderate GPU use',
  },
  'theme.anamorphic-bokeh': {
    title: 'Anamorphic Bokeh',
    whatItDoes: 'Dark glass with soft, wide lens highlights. Defaults to the Aperture Nebula backdrop.',
    clipEffect: 'Decoration only.',
    recommendation: 'Evening sessions and cinematic mood.',
    speedVram: 'Animated 3D · moderate GPU use',
  },
  'theme.pixel-dissolve-lattice': {
    title: 'Pixel-Dissolve Lattice',
    whatItDoes: 'Dark glass with a voxel lattice, a nod to mosaic pixels. Defaults to the Mosaic Plaza backdrop.',
    clipEffect: 'Decoration only.',
    recommendation: 'Working on mosaic footage, for a theme that matches the subject.',
    speedVram: 'Animated 3D · moderate GPU use',
  },
  'theme.frosted-silica': {
    title: 'Frosted Silica',
    badge: 'Light',
    whatItDoes: 'A light, frosted-glass theme for bright rooms. Defaults to the Prism Crystals backdrop.',
    clipEffect: 'Your clip is judged against a light surround, so very dark areas can look different than in a dark room.',
    recommendation: 'Bright rooms and daytime review; switch to a dark theme for final colour checks.',
    speedVram: 'Animated 3D · moderate GPU use',
  },

  // ---- Multi-stage pipeline ---------------------------------------------------------------
  'deck.pipeline': {
    title: 'Multi-stage pipeline',
    whatItDoes: 'Runs De-Mosaic, Deblur, Upscale and Subtitles in one job. The focused stage sets the inspector tab; chips, the + buttons and Shift or Ctrl+click add other stages to the same run.',
    clipEffect: 'Restoration runs first, with De-Mosaic and Deblur together when both are on, then the upscale, then subtitles. Each added stage adds time and output. Convert runs alone, because a chained restoration or upscale replaces it.',
    recommendation: 'Pair De-Mosaic with Deblur to clear mosaic and blur in one pass. The last active stage cannot be switched off, so one stage always runs.',
  },
} satisfies Record<string, StudioGuidance>
