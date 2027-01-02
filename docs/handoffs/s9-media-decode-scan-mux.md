# Wave 9 media decode, scan, and mux handoff

## Phase gates

- Phase 0 passed on the isolated branch `t3/wave-9-fix-4-video-decode-seek-preroll`, based at `0bd03966acb48f64975fe5b57ab03771d5550848`. The worktree was clean at pickup.
- Phase 1 passed after a read-only audit of the ONNX detector input, coarse/fine scan loops, frame mux encoder and pixel-format selection, GPU video metadata and decode paths, upscale part encoding, and restore span decoding.
- Phase 1.5 passed. The four frozen contracts matched the base checkout and `F:\Nirmal` by SHA-256:
  - `contracts/ipc_schema.json`: `2D05E607E2D66EEF2577DB9D0D10E2E58286532A42F559CC724A8140E71FB177`
  - `contracts/pipeline_types.py`: `763DC4F04C900BF459C919686F01E76F2FFCA530D7E27065237B1BE24E1317E8`
  - `nirmal-studio/src/lib/telemetry_types.ts`: `7AA29BF6DB63D01AC7D4B46E64DBBD4AFE799F16EBE5DA70AE26F433B89FAA21`
  - `contracts/job_state_machine.md`: `050903B7A5EFE965554C7625EE8F5D48198A4111B94BDF2E8279BB222DC3B3AF`

No frozen contracts or files outside the assigned scope were changed. Ports 4789, 1420, and 9831 were not touched.

## Changes

- ONNX detector paths now stage tensor inputs to contiguous CPU `uint8` before NumPy preprocessing.
- FrameMux selects an available H.264 fallback when default `libx264` is missing, adapts fallback codec options, rejects 8-bit output for tagged 10-bit PQ/HLG sources, and applies the correct dimension parity rules for 4:2:0 and 4:2:2.
- GPU metadata parsing recognizes common high-bit-depth pixel formats. PyNvVideoCodec inputs above 8-bit route through the `rgb48le` PyAV backend. NVDEC surfaces are consumed in batches with synchronization at batch reuse boundaries.
- Frame timestamp probing now reads compact ffprobe rows incrementally with a bounded queue and timeout, avoiding a full JSON frame DOM.
- `iter_windows` and restore `iter_frame_range` accept or use keyframe seek preroll with exact global index mapping and sequential fallback when the seek is unavailable or cannot be indexed. `encode_part` passes its owned `start_frame`; restore stage opts into seek preroll.
- Fine scanning converts only requested frames and seeks over large indexed gaps while retaining exact global sample indices.

## Verification

- New regression file command:

  ```powershell
  $env:PYTHONPATH="$PWD\nirmal-core"
  F:\Nirmal\.venv\Scripts\python.exe -m pytest -q nirmal-core/tests/test_wave9_media_decode_scan_mux.py --tb=short
  ```

  Exit code 0; `13 passed`.
- Expanded existing media suite command:

  ```powershell
  $env:PYTHONPATH="$PWD\nirmal-core"
  $mediaTests = @(rg --files nirmal-core/tests | Where-Object { $_ -match 'test_(scanner|gpu_video|upscale|restore).*\.py$' })
  $muxTests = @('nirmal-core/tests/test_wave9_media_decode_scan_mux.py','nirmal-core/tests/test_muxer_stage.py','nirmal-core/tests/test_muxer_subtitles.py','nirmal-core/tests/test_muxer_verified_gate.py','nirmal-core/tests/test_stage2_muxer_media.py')
  $testPaths = @($muxTests + $mediaTests)
  F:\Nirmal\.venv\Scripts\python.exe -m pytest -q @testPaths --tb=short
  ```

  Exit code 0; `190 passed in 14.93s`. The suite included the new regression file, all discovered `test_scanner*.py`, `test_gpu_video*.py`, `test_upscale*.py`, and `test_restore*.py` files, plus the listed muxer coverage.
- The exact requested command exits 1 before collection because this checkout has no `nirmal-core/tests/test_frame_mux*.py`; PowerShell passes the unmatched wildcard literally. The expanded command above substitutes the existing frame-mux coverage files.
- Compile and whitespace checks:

  ```powershell
  $env:PYTHONPATH="$PWD\nirmal-core"
  F:\Nirmal\.venv\Scripts\python.exe -m py_compile nirmal-core/nirmal/scanner/detector.py nirmal-core/nirmal/scanner/scan.py nirmal-core/nirmal/muxer/frame_mux.py nirmal-core/nirmal/adapters/gpu_video.py nirmal-core/nirmal/upscale/decode.py nirmal-core/nirmal/upscale/media_plumbing.py nirmal-core/nirmal/restore/decode.py nirmal-core/nirmal/restore/stage.py nirmal-core/tests/test_wave9_media_decode_scan_mux.py
  git diff --check
  git diff --cached --check
  ```

  Compile exit code 0; both diff-check exit codes 0.
- Measured with a 180-frame indexed fixture: upscale first window at frame 80 decoded 13 frames and sought once; restore range `[80, 83]` decoded 13 frames and sought once; fine scan decoded 17 frames, converted RGB for exactly 3 selected frames, and sought once. The returned frames matched the baseline decode bit for bit.
- Real mux regressions confirmed that a 10-bit HDR source returns `hdr_bit_depth_unsupported` before creating an 8-bit output, and that a 64x33 `yuv422p` source completes a 4-frame mux.
- The NVDEC batch regression used a controlled decoder/tensor stand-in and observed one stream synchronization for a three-frame batch. Existing GPU video tests were included in the Windows suite.

## Changed files

- `nirmal-core/nirmal/scanner/detector.py`
- `nirmal-core/nirmal/scanner/scan.py`
- `nirmal-core/nirmal/muxer/frame_mux.py`
- `nirmal-core/nirmal/adapters/gpu_video.py`
- `nirmal-core/nirmal/upscale/decode.py`
- `nirmal-core/nirmal/upscale/media_plumbing.py`
- `nirmal-core/nirmal/restore/decode.py`
- `nirmal-core/nirmal/restore/stage.py`
- `nirmal-core/tests/test_wave9_media_decode_scan_mux.py`
- `docs/handoffs/s9-media-decode-scan-mux.md`
