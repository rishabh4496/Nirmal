# Wave 5 subtitles, convert, LoRA, and adapter fixes

## Gate evidence

- Phase 0: started on the isolated branch t3/wave-5-fix-subtitles-srt-junction with a clean worktree.
- Phase 1: completed a read-only audit of the affected handlers, their integration points, and existing subtitle, convert, LoRA, and adapter tests.
- Phase 1 baseline: all 14 existing relevant test files passed: 323 passed, 5 skipped, exit code 0, in 34.12 seconds.
- Phase 1.5: verified this worktree is separate from the main checkout and that the frozen IPC, pipeline, telemetry, and job state contract files were unchanged.

## Changes

- SRT cue text now collapses repeated internal blank lines. Sidecar paths are checked before source probing for .srt suffix, an existing parent, and symlink or junction traversal.
- Subtitle checkpoint downloads resolve the default model root at call time. Checkpoint validation rejects symlink and junction entries. HTTPS transport rejects malformed URLs, credentials, fragments, and ports other than the default or explicit 443.
- Subtitle status listing hashes files by default. use_cache=True remains an explicit opt in, documented with its normalized path, size, mtime_ns, device, and inode key and the Windows metadata-preserving rewrite limitation.
- Convert probing handles ffprobe N/A audio bitrates. HDR HLG tags are retained. Quality measurement pads odd reference dimensions to match subsampled encodes and uses the XPSNR dB target when XPSNR is the measured fallback. MP4 audio copy is limited to AAC, MP3, AC-3, E-AC-3, and ALAC; other or unknown codecs transcode to AAC.
- Preview PNG extraction uses Popen, preserves binary stdout, and terminates and reaps the process tree on timeout.
- NemoRunManager accepts and receives an injected prerequisite probe. A failed executor submission removes the pending run record while holding the manager lock.
- Video adapter path checks reject symlinks and NTFS junctions in the path and existing ancestors.

## Changed files

- nirmal-core/nirmal/subtitles/engine.py
- nirmal-core/nirmal/subtitles/download.py
- nirmal-core/nirmal/subtitles/README.md
- nirmal-core/nirmal/convert/encoder.py
- nirmal-core/nirmal/api/lora.py
- nirmal-core/nirmal/adapters/video.py
- nirmal-core/tests/test_wave5_subtitles_convert_lora.py
- docs/handoffs/s6-wave5-subtitles-convert-lora-fixes.md

## Verification

Commands below ran from nirmal-core unless stated otherwise.

Baseline existing suite:

    & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q tests/test_api_v2_convert.py tests/test_api_v2_subtitle_batch.py tests/test_converter_cr_fixes.py tests/test_converter_engine.py tests/test_lora_api.py tests/test_m2_upscale_subtitles.py tests/test_muxer_subtitles.py tests/test_nemo_lora.py tests/test_subtitles_download.py tests/test_subtitles_engine.py tests/test_upscale_spandrel_adapter.py tests/test_v2_subtitle_dispatch.py tests/test_video_adapters.py tests/test_wave3_engines_verifier_lora_fixes.py

Result: exit code 0; 323 passed, 5 skipped, 1 warning; 34.12 seconds.

Focused Wave 5 regression suite:

    & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q tests/test_wave5_subtitles_convert_lora.py

Result: exit code 0; 41 passed; 0.82 seconds. The suite includes an actual Windows FFmpeg encode and XPSNR comparison for a 65x47 source.

Final combined suite:

    & 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q tests/test_wave5_subtitles_convert_lora.py tests/test_api_v2_convert.py tests/test_api_v2_subtitle_batch.py tests/test_converter_cr_fixes.py tests/test_converter_engine.py tests/test_lora_api.py tests/test_m2_upscale_subtitles.py tests/test_muxer_subtitles.py tests/test_nemo_lora.py tests/test_subtitles_download.py tests/test_subtitles_engine.py tests/test_upscale_spandrel_adapter.py tests/test_v2_subtitle_dispatch.py tests/test_video_adapters.py tests/test_wave3_engines_verifier_lora_fixes.py

Result: exit code 0; 364 passed, 5 skipped, 1 warning; 28.08 seconds.

From the repository root, git diff --check exited 0 with no output.
