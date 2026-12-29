# GPU Hardware Verification Report (NIR-011)

Date: 2026-12-29 (Asia/Calcutta)
Branch: `t3/verify-gpu-scheduler-and-resource-guards`
Scope: New `nirmal-core/nirmal/scheduler/` package (`topology.py`, `resources.py`, `storage.py`, `dispatcher.py`) and read-only verification against the actual host hardware.

> [!IMPORTANT]
> Simulated/mocked unit tests in `nirmal-core/tests/test_scheduler.py` are **NOT** counted as hardware verification passes. Only measurements collected directly on physical hardware are listed under hardware-verified results.

## 1. Observed Host Hardware & Runtime Environment

All probes were executed read-only on this Windows host without modifying `F:\Nirmal\nirmal-core\.venv` or writing to `F:\NirmalTemp`.

### GPU (`nvidia-smi`)

- **Attached GPUs:** `1` (no second GPU and no RTX 3060 6 GB present)
- **Model:** `NVIDIA GeForce RTX 4070`
- **UUID:** `GPU-3f8c5410-010e-5937-bc0e-55814f7b28f4`
- **Compute Capability:** `8.9`
- **Driver / KMD Version:** `621.47`
- **CUDA UMD Version (`nvidia-smi`):** `13.5`
- **Initial CSV / `-q -d MEMORY` snapshot (14:01:12 +05:30):**
  - FB Memory Total: `12282 MiB`
  - FB Memory Reserved: `272 MiB`
  - FB Memory Used: `2104 MiB`
  - FB Memory Free: `9907 MiB`
  - BAR1 Total: `16384 MiB`, Used: `16355 MiB`, Free: `29 MiB`
  - Temperature: `50.70 °C`

### OS, CPU, and RAM

- **OS:** Microsoft Windows 11 Pro `10.0.26300` (Build `26300`)
- **CPU:** `Intel(R) Core(TM) i9-14900K` (24 cores, 32 logical processors)
- **RAM (`Get-CimInstance Win32_OperatingSystem`):**
  - `TotalVisibleMemorySize`: `33,230,612 KB` (~31.69 GiB)
  - `FreePhysicalMemory`: `15,505,404 KB` (~14.79 GiB)
  - `TotalVirtualMemorySize`: `66,785,044 KB`
  - `FreeVirtualMemory`: `34,112,936 KB`
- **RAM (`GlobalMemoryStatusEx` via `nirmal.scheduler.probe_host_memory()`):**
  - `total_bytes`: `34,028,146,688`
  - `available_bytes`: `11,197,083,648` (reflects live host activity between probes)
  - `used_bytes`: `22,831,063,040`
  - `load_percent`: `67.0%`
  - `total_pagefile_bytes`: `77,150,494,720`
  - `available_pagefile_bytes`: `21,940,056,064`

### Local Fixed Drives (`Get-PSDrive` / `select_temp_drive`)

| Drive | System? | Total Bytes | Free Bytes (at scheduler probe) | Free GiB (approx) | Eligible for 10 GiB min? | Reason |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `C:` | Yes | `837,927,563,264` | `103,634,026,496` | ~96.5 | No | System drive excluded |
| `D:` | No | `545,259,515,904` | `7,937,875,968` | ~7.4 | No | `7,937,875,968 < 10,737,418,240` |
| `E:` | No | `664,058,982,400` | `6,467,014,656` | ~6.0 | No | `6,467,014,656 < 10,737,418,240` |
| `F:` | No | `538,828,599,296` | `435,518,951,424` | ~405.6 | **Yes (selected)** | Largest eligible fixed volume |
| `G:` | No | `461,356,658,688` | `66,466,848,768` | ~61.9 | Yes | Eligible |
| `H:` | No | `837,927,563,264` | `98,452,324,352` | ~91.7 | Yes | Eligible |
| `I:` | No | `4,000,710,127,616` | `32,002,121,728` | ~29.8 | Yes | Eligible |
| `J:` | No | `4,000,750,497,792` | `137,844,944,896` | ~128.4 | Yes | Eligible |

*(Note: `C:` and `H:` free space changed between the initial PowerShell `Get-PSDrive` snapshot—114.17 GB and 108.46 GB—and the later scheduler probe due to concurrent host activity. `F:\NirmalTemp` was never created or written to.)*

### Python Environment (`F:\Nirmal\nirmal-core\.venv\Scripts\python.exe`)

- **Python:** `3.12.10` (Windows-11-10.0.26300-SP0, AMD64)
- **Installed:** `torch 2.14.0+cu130` (`cuda_available=True`, `device_count=1`, `cuda_ver=13.0`), `torchvision 0.29.0+cu130`, `numpy 2.5.5`, `pytest 9.2.0`, `PIL 13.0.0`
- **Absent:** `nvidia_ml_py`, `pynvml`, `psutil`, `onnxruntime`, `cv2`

Because `pynvml`/`nvidia_ml_py` and `psutil` are absent in this venv, `nirmal.scheduler` relies only on the Python standard library, `nvidia-smi` CLI, and OS memory APIs (`GlobalMemoryStatusEx` on Windows, `os.sysconf` on POSIX). `torch` is not imported unless a caller passes `probe_torch=True` or injects a `torch_module`.

---

## 2. Verified on REAL Hardware (Single-GPU Host)

All checks below imported `nirmal.scheduler` from this worktree (`PYTHONPATH=<worktree>\nirmal-core`) and executed on the physical RTX 4070 and Windows 11 host:

| Check | Observed Hardware Result | Status |
| --- | --- | --- |
| Live topology detection (`probe_gpu_topology(probe_torch=True)`) | `probe_source="nvidia-smi+torch"`, `device_count=1`, `mode="single"`, `torch_cuda_available=True`, `torch_device_count=1`, `torch_cuda_version="13.0"`. UUID `GPU-3f8c5410-010e-5937-bc0e-55814f7b28f4` mapped to `cuda:0` (`available_for_dispatch=True`). Temperature at probe: `46.39 °C`. No 2nd GPU fabricated. | **PASS (real hardware)** |
| Live host RAM probe (`probe_host_memory()`) | `windows_GlobalMemoryStatusEx` returned `total_bytes=34,028,146,688`, `available_bytes=11,197,083,648`, `load_percent=67.0%`. | **PASS (real hardware)** |
| Live 90% VRAM cap & streaming guard (`evaluate_streaming_guard`) | `total_bytes=12,878,610,432`, `free_bytes=10,155,458,560`, `used_bytes=2,723,151,872` (includes driver-reserved), `cap_bytes=11,590,749,388` (90%), `safety_headroom_bytes=1,287,861,044` (10%), `usable_bytes=8,867,597,516` (~8.26 GiB). `low_vram=False`, `low_ram=False`, `streaming_required=False`. | **PASS (real hardware)** |
| Read-only temp-drive guard (`select_temp_drive(min_free_bytes=10 GiB)`) | Skipped system drive `C:`, rejected `D:` (`7,937,875,968` bytes free) and `E:` (`6,467,014,656` bytes free), selected `F:\NirmalTemp` (`435,518,951,424` bytes free). Nothing created or written in `F:\NirmalTemp`. | **PASS (real hardware)** |
| Live single-GPU `GpuDispatcher` CUDA execution | `worker_count=1`, `work_stealing_enabled=False`. Dispatched `matmul-1024` (0.141 s, checksum `1024.0`) and `matmul-2048` (0.016 s, checksum `2048.0`) onto `cuda:0`. Total wall time: `0.1564 s`. `torch.cuda.mem_get_info(0)` total=`12,878,086,144`, free before=`11,645,485,056`, free after=`11,588,861,952`. Peak allocated=`58,851,328` bytes, peak reserved=`75,497,472` bytes. `all_workers_stopped=True`, `tasks_completed=2`, `tasks_failed=0`, `tasks_cancelled=0`. | **PASS (real hardware)** |
| Live VRAM over-cap rejection | Submitting `required_vram_bytes=8,867,597,517` (`usable_bytes + 1`) raised `InsufficientVramError` immediately before thread launch. | **PASS (real hardware)** |
| Live phantom 2nd-GPU rejection | Pinning `GPU-00000000-0000-0000-0000-000000000002` raised `InvalidDeviceSelectionError` immediately on this 1-GPU host. | **PASS (real hardware)** |

Also passed on real hardware from the existing suite:
- `test_gpu_dispatch.py::test_live_nvidia_capability_uuid_maps_to_real_cuda_ordinal` — **PASSED** (1 real GPU).

---

## 3. NOT Verified on Hardware

The following items **cannot** be marked hardware-verified on this host:

| Item | Reason Not Verified on Hardware |
| --- | --- |
| **Dual-GPU live execution & heterogeneous work-stealing** | Host has only 1 attached physical GPU (RTX 4070). Multi-GPU queue balancing and cross-GPU stealing were exercised only by unit tests with simulated devices. |
| **RTX 3060 6 GB low-VRAM hardware profile** | No RTX 3060 6 GB (or any `<= 6 GiB` GPU) is attached to this host. |
| **`<= 16 GiB` low-RAM hardware profile** | Host has `34,028,146,688` bytes (~31.69 GiB) physical RAM. |
| **0-GPU host live execution** | Host has 1 GPU; 0-GPU fail-closed handling was exercised only via unit tests. |
| **Full-pipeline inference / sustained VRAM & thermal backpressure** | Only lightweight PyTorch CUDA matmul tasks (`1024×1024`, `2048×2048` float32) were dispatched through `GpuDispatcher`. No LTX, RF-DETR, or Spandrel model inference, video decode/encode, or sustained thermal throttling run was executed. |
| **NVML (`pynvml`) / `psutil` probes** | Not installed in `F:\Nirmal\nirmal-core\.venv`. |
| **End-to-end API/worker integration** | `nirmal.scheduler` is a standalone core package in this PR; `nirmal/api/`, `nirmal/upscale/`, `nirmal/models/`, and `nirmal/muxer/` were outside exclusive write ownership and are not wired to it yet. |

---

## 4. Audit Findings & Implementation Summary

1. **`nirmal-core/nirmal/scheduler/` did not exist previously.** Created four focused stdlib-only modules:
   - `topology.py`: `nvidia-smi` CSV probing (`0`/`1`/`2+` GPUs), duplicate-UUID rejection, optional UUID-to-CUDA-ordinal mapping (`map_cuda_ordinals`), fail-closed handling of missing/failed probes. Never fabricates a second GPU.
   - `resources.py`: `probe_host_memory()`, `compute_vram_budget()`, `evaluate_streaming_guard()`, `assess_resource_pressure()`.
     - **Important safety invariant:** `usable_bytes` is bounded by `min(floor(total * cap_ratio), free - safety_headroom) - reserve`, rather than `min(floor(total * cap_ratio), free)`. On the observed RTX 4070 (`12,282 MiB` total, `~9,685 MiB` free at probe), a naive `min(cap, free)` would allow exhausting the entire remaining free VRAM and leave `0` bytes of driver headroom; deducting `safety_headroom` (`10%`) reserves `1,287,861,044` bytes for the driver even when desktop apps already occupy VRAM.
     - Unknown VRAM or RAM telemetry fails conservative (`streaming_required=True`).
     - Rejects `bool`, `NaN`, `Inf`, negative byte counts, and `cap_ratio` outside `(0.0, 1.0]`.
   - `storage.py`: `check_path_free_space()` and `select_temp_drive()` with an explicit `min_free_bytes` floor (default `1 GiB`) and exact per-volume byte diagnostics. Existing `nirmal/core/paths.py:resolve_temp_root()` (untouched, outside scope) accepts any volume with `free_bytes > 0` and does not enforce a minimum free-space floor or check a user-supplied `preferred_path`; `nirmal.scheduler.storage` fills that gap without mutating `paths.py`.
   - `dispatcher.py`: single-lock `GpuDispatcher` with `threading.Condition` (no lock-order deadlock risk), task handlers and pressure probes executed outside the lock, fail-closed `0`-GPU rejection, 1-worker single-GPU mode, heterogeneous VRAM-weighted work-stealing across `2+` GPUs (respecting pinned UUIDs and per-device usable VRAM caps), cooperative backpressure polling with bounded timeout, idempotent `cancel()`/`shutdown()`, and exception isolation per task (including pressure-probe exceptions). Without an explicit `pressure_probe` or `vram_free_provider`, the default backpressure probe only refreshes host RAM via `host_memory_provider` and reuses construction-time `device.vram_free_bytes`.

---

## 5. Unit Regression Test Results (Simulated Doubles Only)

Command run (worktree `nirmal-core` on `PYTHONPATH`, using existing venv interpreter):

```powershell
$env:PYTHONPATH = "$PWD\nirmal-core"
F:/Nirmal/nirmal-core/.venv/Scripts/python.exe -m pytest -v `
  nirmal-core/tests/test_scheduler.py `
  nirmal-core/tests/test_gpu_dispatch.py `
  nirmal-core/tests/test_capabilities.py
```

Result: **`48 passed in 2.73s`**:
- `nirmal-core/tests/test_scheduler.py`: **26 unit tests passed** (simulated/injected probes and doubles only; NOT hardware passes).
- `nirmal-core/tests/test_gpu_dispatch.py`: **6 passed** (5 unit tests + 1 live single-GPU UUID-to-CUDA-ordinal check).
- `nirmal-core/tests/test_capabilities.py`: **16 passed** (unit tests).
