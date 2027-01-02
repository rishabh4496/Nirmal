# Wave 4 Scanner Regressions, Muxer Verification, models.path Fallback & uv.lock Resolution

## Summary
- Fixed W4-MED-01 (12px coarse mosaic candidate recovery via local projection evidence in scanner/multi_pattern.py & scanner/artifact_sampler.py) and W4-MED-02 (20x8 fine mosaic lattice-edge box expansion).
- Fixed W4-MED-03 (normalized MP4 subtitle stream-order verification in muxer/subtitles.py), W4-MED-04 & W4-MED-07 (VFR part boundary PTS interval validation & best-effort post-publication temp cleanup in upscale/media_plumbing.py), and W4-MED-05 & W4-MED-06 (audio timeline timestamp drift and color-tag alias verification in muxer/frame_mux.py).
- Fixed W4-INS-03 & W4-INS-05: aligned 	ensorrt-rtx-cu13-libs==1.6.1.120 with 	orch-tensorrt-rtx==2.14.0 in 
irmal-core/pyproject.toml, bumped 
irmal-core version to 1.7.1, regenerated 
irmal-core/uv.lock (uv lock --check exit 0), added %LOCALAPPDATA%\Nirmal\models.path fallback discovery in 
irmal/model_paths.py, and guarded 	est_yunet_* ONNX Runtime provider tests when onnxruntime is absent.

## Verification
- uv --directory nirmal-core lock --check: exit 0 (Resolved 108 packages in 17ms).
- pytest across all scanner, multi-pattern, artifact-sampler, frame_mux, media_plumbing, subtitle mux, GPU scanner parity, and 	est_wave4_media_scanner_mux.py suites: **302 passed, 7 skipped, 0 failed** in owned scope.
