# Wave 7 FIX-2: all modes pipeline

## Scope and gates

Implemented the requested changes in the nine authorized source files and added `nirmal-core/tests/test_wave7_all_modes_pipeline_fixes.py`. This worktree was clean at pickup, isolated on `t3/wave-7-fix-2-deblur-restormer-v2-model`, and the read-only integration audit and shared-contract freeze completed before edits. No shared contract files were edited.

Contract SHA256 values before and after implementation:

| File | SHA256 |
| --- | --- |
| `contracts/ipc_schema.json` | `2D05E607E2D66EEF2577DB9D0D10E2E58286532A42F559CC724A8140E71FB177` |
| `contracts/pipeline_types.py` | `763DC4F04C900BF459C91968601E76F2FFCA530D7E27065237B1BE24E1317E8` |
| `nirmal-studio/src/lib/telemetry_types.ts` | `7AA29BF6DB63D01AC7D4B46E64DBBD4AFE799F16EBE5DA70AE26F433B89FAA21` |
| `contracts/job_state_machine.md` | `050903B7A5EFE965554C7625EE8F5D48198A4111B94BDF2E8279BB222DC3B3AF` |

## Implementation

- Deblur and face model lookup now searches configured environment roots, `models.path`, and adopted roots using the restoration/specialists layouts. Deblur reports fallback use and loads the installed Restormer checkpoints with the local architecture loader when `spandrel_extra_arches` is unavailable. Finite checks no longer synchronize once per tile/crop.
- V2 forwards the selected body model, verified weights root, and active local runtime. The specialist resolver preserves explicit `kiyo-ltx-v1.2` selection in balanced/turbo modes. LTX input crops, lead crops, and masks use aligned clamped dimensions.
- Runtime model discovery includes adopted LoRA/subtitle roots, restoration sibling upscale roots, and validated managed/Kukkiri LTX Python fallbacks. Capabilities report LTX readiness separately from Kiyo v4 readiness.
- Conversion probes encoders once per FFmpeg/tool binding, uses available LGPL H.264 alternatives, and previews a short GOP window with a direct quality estimate while measuring VMAF/XPSNR on that window. Full conversion jobs retain their VMAF search.
- Subtitle status searches multiple model roots and returns structured missing-checkpoint guidance.

## Verification

### Syntax and required pytest batch

Run from `nirmal-core` in PowerShell:

```powershell
$env:NIRMAL_FFMPEG='D:\ffmpeg\bin\ffmpeg.exe'
$env:NIRMAL_FFPROBE='D:\ffmpeg\bin\ffprobe.exe'
$patterns = @('test_blur*.py', 'test_face*.py', 'test_multi_specialist*.py', 'test_v2_executor*.py', 'test_model_hub*.py', 'test_capabilities*.py', 'test_convert*.py', 'test_subtitle*.py')
$wave7TestFiles = @()
foreach ($pattern in $patterns) {
  $wave7TestFiles += Get-ChildItem -Path tests -Filter $pattern -File | ForEach-Object { $_.FullName }
}
$wave7TestFiles += @('tests/test_wave7_all_modes_pipeline_fixes.py', 'tests/test_api_v2_production_executor.py', 'tests/test_m2_executor_wiring.py', 'tests/test_v2_kiyo_v4_routing.py', 'tests/test_v2_readiness_and_fixes.py')
$wave7TestFiles = $wave7TestFiles | Sort-Object -Unique
& 'F:\Nirmal\.venv\Scripts\python.exe' -m py_compile nirmal/api/capabilities.py nirmal/api/model_hub.py nirmal/api/v2_executor.py nirmal/convert/encoder.py nirmal/engines/blur_restorer.py nirmal/engines/face_identity.py nirmal/engines/face_restorer.py nirmal/restore/multi_specialist.py nirmal/subtitles/engine.py tests/test_wave7_all_modes_pipeline_fixes.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q $wave7TestFiles
```

Exit code: `0`. Pytest result: `328 passed, 16 skipped, 1 warning in 26.30s`. The warning is Starlette's deprecation notice for using `httpx` with `starlette.testclient`.

### RTX 4070 Restormer load

Command from `nirmal-core`:

```powershell
$liveCode = @'
import json, torch
from nirmal.engines.blur_restorer import BlurRestoreConfig, BlurRestorerClient
client = BlurRestorerClient(BlurRestoreConfig(backend='auto', device='cuda'))
try:
    print(json.dumps({
        'gpu': torch.cuda.get_device_name(0),
        'active_backend': client.active_backend,
        'checkpoint': str(client.model_path),
        'fallback_mode': client._fallback_mode,
        'loaded_checkpoints': {name: str(path) for name, path in client._checkpoints.items()},
    }, indent=2))
finally:
    client.close()
'@
& 'F:\Nirmal\.venv\Scripts\python.exe' -c $liveCode
```

Exit code: `0`. The process reported `NVIDIA GeForce RTX 4070`, `active_backend: restormer_defocus`, `fallback_mode: false`, and loaded both installed files:

- `F:\nirmal installed models\restoration\specialists\single_image_defocus_deblurring.pth`
- `F:\nirmal installed models\restoration\specialists\motion_deblurring.pth`

The optional `spandrel_extra_arches` package was absent; the local Restormer loader loaded the real checkpoints. The existing real-checkpoint smoke test command was:

```powershell
& 'F:\Nirmal\.venv\Scripts\python.exe' -m pytest -q tests/test_blur_restorer.py::test_real_local_restormer_checkpoint_smoke
```

It passed in `4.54s`.

### H.264 and AV1 instant preview

The exact live PowerShell command generated a temporary four-second 640x360/30fps FFV1 source with FFmpeg, then called `preview_convert_frame(source, 60, settings, workdir=root)` for H.264/8-bit and AV1/10-bit, using custom `target_vmaf=86`, CPU encoder preference, and copied audio:

```powershell
$liveCode = @'
import json, subprocess, tempfile, time
from pathlib import Path
from nirmal.core.media_tools import resolve_media_tool
from nirmal.core.models_v2 import ConvertSettings
from nirmal.convert.encoder import preview_convert_frame
ffmpeg = resolve_media_tool('ffmpeg')
if not ffmpeg: raise RuntimeError('FFmpeg unavailable')
with tempfile.TemporaryDirectory(prefix='nirmal-wave7-preview-') as name:
    root = Path(name)
    source = root / 'source.mkv'
    subprocess.run([
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
        '-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=30:duration=4',
        '-an', '-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'yuv420p', str(source),
    ], check=True, capture_output=True, text=True)
    rows = []
    for codec, bit_depth in [('h264', 8), ('av1', 10)]:
        settings = ConvertSettings(
            preset='custom', codec=codec, bit_depth=bit_depth,
            rate_mode='target_vmaf', target_vmaf=86.0,
            encoder_preference='cpu', audio_mode='copy',
        )
        start = time.perf_counter()
        outcome = preview_convert_frame(source, 60, settings, workdir=root)
        elapsed = time.perf_counter() - start
        rows.append({
            'codec': codec, 'encoder': outcome['encoder'],
            'elapsed_seconds': round(elapsed, 3),
            'png_bytes': len(outcome['png_bytes']),
            'chosen_crf_cq': outcome['chosen_crf'],
            'vmaf': outcome['estimated_vmaf'],
            'xpsnr': outcome['estimated_xpsnr'],
        })
    print(json.dumps({'ffmpeg': ffmpeg, 'previews': rows}, indent=2))
'@
& 'F:\Nirmal\.venv\Scripts\python.exe' -c $liveCode
```

The command used the installed app FFmpeg at `C:\Users\rishr\AppData\Local\Nirmal Studio\tools\ffmpeg\bin\ffmpeg.exe`. Exit code: `0`.

| Codec | Selected encoder | Elapsed | VMAF | XPSNR |
| --- | --- | ---: | ---: | ---: |
| H.264 | `libopenh264` | 1.041 s | 99.160547 | 49.4654 |
| AV1 | `libsvtav1` | 1.071 s | 98.895519 | 49.046 |

Each preview encoded a 17-frame window (about 0.566 seconds) around the requested frame and returned the PNG. Both completed below the four-second limit.

### Cleanup

`git diff --check` completed with exit code `0` and no diagnostics. The completion summary records the commit and post-commit clean worktree status.
