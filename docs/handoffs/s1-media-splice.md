# Stage 1 media splice handoff

Task: `s1-media-splice` (SA-06-CODEX1B)

## Implementation

- Added `nirmal/adapters/gpu_video.py` with ffprobe metadata and packet timestamp inspection, PyNvVideoCodec NVDEC DLPack decode, FFmpeg CUDA/D3D11VA decode into pinned host buffers with async CUDA transfer, CUDA tensor to PyNvVideoCodec NVENC, stream-copy muxing for source audio/subtitles, and explicit backend reporting.
- Added opt-in GPU frame paths to restore and upscale decoding. Existing CPU APIs remain the default. Conversion reports its actual FFmpeg NVENC or software backend and only retries software on recognized NVENC availability/capability errors.
- Added bounded shared-memory frame slots and JSON-safe generation descriptors to `ltx_protocol.py`. The subprocess entry validates descriptor layout, generation, capacity, and tensor hash before reading shared frames. The existing control message and tensor-file path remain supported.
- Strengthened smart GOP verification for profile, level, pixel format, SAR, audio/subtitle packet timing, and existing packet identity checks. `FrameMuxConfig.splice_mode` already exposed `auto`, `smart_gop`, and `full_reencode`; no change to `frame_mux.py` or `planner.py` was needed.
- Added Windows spawn/cleanup, metadata/VFR, backend selection, freeze guard, real GPU decode/encode, and synthetic GOP alignment coverage in `tests/test_gpu_video_and_shm_ipc.py`.

## Validation

Commands ran from `nirmal-core` with `F:\Nirmal\.venv\Scripts\python.exe` (Python 3.12.16):

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -m py_compile nirmal/adapters/gpu_video.py nirmal/convert/encoder.py nirmal/engines/ltx_protocol.py nirmal/engines/ltx_subprocess_entry.py nirmal/restore/decode.py nirmal/upscale/decode.py tests/test_gpu_video_and_shm_ipc.py
```

Exit code: `0`.

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q tests/test_video_adapters.py tests/test_gpu_video_device_path.py tests/test_converter_engine.py tests/test_upscale_media.py tests/test_smart_splice_media.py tests/test_gop_splice_planner.py tests/test_restore_stage.py tests/test_gpu_video_and_shm_ipc.py
```

Exit code: `0`; result: `109 passed in 29.24s`. The run included real PyNvVideoCodec NVDEC/NVENC on the local RTX 4070 and Windows `spawn` shared-memory attach/cleanup.

```powershell
git diff --check
```

Exit code: `0`.

## Integration notes

- `nirmal/adapters/video.py` is the existing LTX safetensors adapter manifest validator, not a media reader. It was left unchanged to keep its validation behavior separate from the new `gpu_video.py` API.
- Shared-memory receive support is ready in the protocol and subprocess entry, but `engines/ltx_worker.py` is outside this task’s owned paths and still produces tensor-file requests. The lead must connect the host producer to `SharedFrameRing` before production LTX requests use shared memory.
- Process-tree cleanup is implemented for FFmpeg decode and mux cancellation. The scoped suite verified shared-memory cleanup and normal GPU decode/encode; it did not exercise forced FFmpeg child-tree cancellation or a complete audio/subtitle mux through the new helper.

## Changed paths

- `nirmal-core/nirmal/adapters/gpu_video.py` (new)
- `nirmal-core/nirmal/convert/encoder.py`
- `nirmal-core/nirmal/engines/ltx_protocol.py`
- `nirmal-core/nirmal/engines/ltx_subprocess_entry.py`
- `nirmal-core/nirmal/muxer/smart_splice.py`
- `nirmal-core/nirmal/restore/decode.py`
- `nirmal-core/nirmal/upscale/decode.py`
- `nirmal-core/tests/test_gpu_video_and_shm_ipc.py` (new)
- `docs/handoffs/s1-media-splice.md` (new)
