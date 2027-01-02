# S6 Wave 6 — Smart GOP Splice, Scanner, Spandrel & Core Fixes

**Worker**: `W6-FIX-HELIUM-2`
**Branch**: `t3/wave-6-fix-smart-splice-publish-spandrel`
**Scope**: `W6-SPL-01` .. `W6-SPL-16`

## Summary of Fixes

| ID | File | Fix |
| --- | --- | --- |
| `W6-SPL-01` | `nirmal-core/nirmal/muxer/smart_splice.py` | Moved `if config.consume_replacements: replacements.pop(...)` strictly after `_publish_output(partial, output, overwrite=config.overwrite)` so a publish failure never drains `ReplacementFrameStore` before `full_reencode` fallback. |
| `W6-SPL-02` | `nirmal-core/nirmal/muxer/smart_splice.py` | Wrapped `pre_publish_check()` exceptions in private `BaseException` subclass `_PrePublishCheckError` and re-raised the original exception before the outer `except Exception`, so the inner `finally` cleans up `partial` and the exception propagates instead of falling back silently. |
| `W6-SPL-03` | `nirmal-core/nirmal/muxer/smart_splice.py` | Treated both HEVC `IDR_W_RADL` (`19`) and `IDR_N_LP` (`20`) (`((nal[0] >> 1) & 0x3F) in {19, 20}`) as dirty-GOP IDRs. |
| `W6-SPL-04` | `nirmal-core/nirmal/muxer/planner.py` | Removed HEVC `BLA_W_LP` (`16`) from `safe_types` (`{17, 18, 19, 20}`). |
| `W6-SPL-05` | `nirmal-core/nirmal/muxer/planner.py` | In `_quote_concat_path`, rejected `\r` and `\n` with `ValueError` and escaped `'` as `'\''` without doubling backslashes inside single quotes, matching `ProductionV2Executor._concat_file_line`. |
| `W6-SPL-06` | `nirmal-core/nirmal/muxer/planner.py` | Requested `best_effort_timestamp,pts,pkt_pts` in `_probe_stream_timelines`, fell back cleanly when values are `None`/`"N/A"`/`""`, added `stdin=subprocess.DEVNULL`, `encoding="utf-8"`, `errors="replace"`, `creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)`, caught `UnicodeDecodeError`, and bounds-checked `segment.start_frame`/`end_frame` in `verify_stream_copy_video_content`. |
| `W6-SPL-07` | `nirmal-core/nirmal/scanner/manifest.py` | Imported `POSITIVE_SPAN_KINDS` from `.types` and allowed `{"clean_passthrough", *POSITIVE_SPAN_KINDS}` in `_span_from_dict` so `"face_mosaic"` and `"localized_blur"` spans reload cleanly in `load_manifest()` and `load_checkpoint()`. |
| `W6-SPL-08` | `nirmal-core/nirmal/scanner/probe.py` | Added `pts` and `duration` to `_FRAME_FIELDS` with fallback from `pts`/`duration` to `pkt_pts`/`pkt_duration`, resolved `ffprobe` via `resolve_media_tool("ffprobe") or shutil.which("ffprobe")`, and passed `stdin=subprocess.DEVNULL`, `encoding="utf-8"`, `errors="replace"`, `creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)`. |
| `W6-SPL-09` | `nirmal-core/nirmal/upscale/spandrel_adapter.py` | Normalized `self._device` to `descriptor_device` when `selected_device.index is None` and added `_same_device()` so `device="cuda"` and `cuda:0` tensors compare consistently in `process_window` and `restore_tensor_batch`. |
| `W6-SPL-10` | `nirmal-core/nirmal/upscale/registry.py` | In `load_verified_model`, validated `spec.family == FAST`, `spec.temporal_context == 0`, `.safetensors` suffix, and `stat().st_size == spec.expected_bytes` before creating `TemporaryDirectory` / calling `_snapshot_artifact()`. |
| `W6-SPL-11` / `W6-SPL-12` | `nirmal-core/nirmal/core/log_buffer.py` | Renamed `_TeeTextIO.buffer` to `self._log_buffer` to avoid shadowing `io.TextIOWrapper.buffer`, and guarded `self.original is not None` and `sys.__stderr__ is not None` across `_TeeTextIO.write`, `flush`, `install_process_logging`, and `_record_uncaught`. |
| `W6-SPL-13` | `nirmal-core/nirmal/core/gpu_preflight.py` | Added `stdin=subprocess.DEVNULL`, `encoding="utf-8"`, `errors="replace"`, `creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)` in `_run_nvidia_smi`, and preserved PyTorch logical GPU 0 `device_name`/`vram_total_mb`/`vram_free_mb` when `CUDA_VISIBLE_DEVICES` selects a non-default device/UUID. |
| `W6-SPL-14` | `nirmal-core/nirmal/models/downloader.py` | Attached `Authorization: Bearer <token>` only when `(urlsplit(url).hostname or "").casefold().rstrip(".") == (urlsplit(HF_ORIGIN).hostname or "").casefold().rstrip(".")`. |
| `W6-SPL-15` | `nirmal-core/nirmal/scanner/frequency.py` | Computed the true mathematical median on the CUDA branch of `assess_prior_demosaic` by sorting and averaging the two middle elements for even-length `ring_metrics`, matching `np.median`. |
| `W6-SPL-16` | `nirmal-core/nirmal/upscale/decode.py` | Invoked `cancel_check()` inside `append_next_frame()` for the CPU decode path, raising `DecodeError("Video decode cancelled.")`. |

## Changed Files

- `nirmal-core/nirmal/muxer/smart_splice.py`
- `nirmal-core/nirmal/muxer/planner.py`
- `nirmal-core/nirmal/scanner/manifest.py`
- `nirmal-core/nirmal/scanner/probe.py`
- `nirmal-core/nirmal/scanner/frequency.py`
- `nirmal-core/nirmal/upscale/spandrel_adapter.py`
- `nirmal-core/nirmal/upscale/registry.py`
- `nirmal-core/nirmal/upscale/decode.py`
- `nirmal-core/nirmal/core/log_buffer.py`
- `nirmal-core/nirmal/core/gpu_preflight.py`
- `nirmal-core/nirmal/models/downloader.py`
- `nirmal-core/tests/test_wave6_splice_spandrel_and_core.py` (new)
- `docs/handoffs/s6-wave6-splice-spandrel-fixes.md` (new)

## Verification

Command:
```powershell
F:\Nirmal\.venv\Scripts\python.exe -m pytest -q `
  nirmal-core/tests/test_wave6_splice_spandrel_and_core.py `
  nirmal-core/tests/test_gop_splice_planner.py `
  nirmal-core/tests/test_smart_splice_media.py `
  nirmal-core/tests/test_v2_smart_splice_and_direct_upscale.py `
  nirmal-core/tests/test_upscale_spandrel_adapter.py `
  nirmal-core/tests/test_upscale_registry_loader.py `
  nirmal-core/tests/test_gpu_preflight_ladder.py `
  nirmal-core/tests/test_api_v2_preflight.py `
  nirmal-core/tests/test_terminal_log_api.py `
  nirmal-core/tests/test_model_hub.py `
  nirmal-core/tests/test_standalone_model_hub.py `
  nirmal-core/tests/test_gpu_scanner_parity.py `
  nirmal-core/tests/test_stage2_scanner_media.py
```

Result: exit code `0` — `185 passed, 5 skipped, 46 warnings in 16.39s`.

No existing tests were weakened or deleted. No ports (`4789`, `1420`, `9240`) were touched.
