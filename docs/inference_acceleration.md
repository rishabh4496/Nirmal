# Inference Acceleration Research and Integration Gates

This note records vendor-supported acceleration options for Nirmal's future
video restoration and upscaling engines. It does not claim that any option is
already integrated or benchmarked against Nirmal's Kiyo weights. The current
Stage 2 LTX engine is still blocked on a verified upstream runtime dependency
and checkpoint-to-runtime compatibility.

## Recommended order

1. **First, establish a runnable reference path.** Pin an official Lightricks
   source revision and validate one short, representative span with the exact
   Kiyo checkpoint, ordered LoRA stack, temporal window, crop/mask handling,
   and tail padding. Record output quality, peak VRAM, host RAM, startup time,
   steady-state time, and frame consistency on each supported GPU.
2. **Use the upstream PyTorch path as the first optimization baseline.** Test
   only quantization and caching modes documented by that pinned LTX revision.
   Preserve the highest-precision configuration that fits each GPU, with its
   documented tiling/offload settings, and reject modes that fail temporal,
   sharpness, or seam checks.
3. **Prototype TensorRT-RTX as an optional Windows backend.** Start with an
   isolated subgraph (for example, a VAE or fixed-shape component), not an
   assumption that the whole LTX pipeline can be exported. Measure cold JIT,
   warm latency, memory, and quality separately.
4. **Prototype OpenVINO as a separate backend.** Probe actual Intel CPU/GPU/NPU
   devices first. OpenVINO's current LTX listing is CPU/GPU early support; do
   not infer NPU support for LTX from general OpenVINO NPU support. Use it for
   compatible LTX-2.* video-to-video pipelines or helper models only where
   exports and device execution are verified.
5. **Evaluate RTX Video Super Resolution separately** as a finishing backend.
   It must demonstrate offline file processing, output color/timing correctness,
   and a real advantage over the existing upscaler choices before it is shown
   as a supported model.

## NVIDIA paths

### TensorRT-RTX on Windows

TensorRT-RTX is a real Windows inference library with dynamic input profiles,
shape-specialized kernels, a persistent runtime cache, and optional CUDA Graph
capture. Its dynamic-shape support is relevant to Nirmal's varying crop sizes,
but it requires profiles covering those shapes. The fixed 512-pixel Kiyo crop
path is already regular-sized; dynamic shapes mainly matter for full-frame
mode and any variable component shapes. CUDA Graph capture has constraints:
graph capture can consume VRAM, only one graph is stored per optimization
profile, the default CUDA stream cannot be captured, and weight streaming is
incompatible with capture unless weights are resident before capture. Capture
failure can fall back to non-graph execution. The first inference and new
shapes can incur compilation cost, so cold and warm timings must be reported
separately.

Separate engine portability from runtime-cache portability. TensorRT-RTX
engines have a portable AOT/JIT path across supported RTX compute capabilities
within compatible TensorRT-RTX/OS constraints. Serialized runtime caches are
stricter: NVIDIA checks the exact GPU SKU, exact TensorRT-RTX version, OS family,
driver major/version floor, and CUDA-in-Graphics state.

NVIDIA's cited LTX performance result was for Lightricks LTX-Video 2B v0.9.6
on Windows, for text-to-video and image-to-video. NVIDIA reported more than
70% over that benchmark's PyTorch FP16 path, a further 30% with FP8, and under
five seconds of on-device JIT in that setup. These are not measurements for
video-to-video, LTX-2.5, Kiyo v1.2, Nirmal's masked restoration path, or 6 GB
and 12 GB configurations. Nirmal must not publish those numbers as expected
speedups.

### Quantization and diffusion caching

The current LTX-2 optimization documentation describes distinct FP8 modes:
`fp8-cast` downcasts a BF16 transformer checkpoint while loading and upcasts
for inference; `fp8-scaled-mm` uses a pre-quantized FP8 checkpoint with
`torch._scaled_mm` and is described as best on Hopper or newer GPUs with native
FP8 support. NVFP4 cast and prequantized execution require Blackwell (SM 10 or
newer) plus `nvfp4_cpp`; this rules out native NVFP4 acceleration on the target
RTX 4070 (SM 8.9) and RTX 3060 (SM 8.6). A format fitting in memory does not
prove that its kernels accelerate the target GPU.

NVIDIA Model Optimizer includes LTX quantization examples and a Windows LTX-2
QAD example. Its public examples do not establish an end-to-end supported path
for Nirmal's Kiyo checkpoint, LTX-2.5 conditioning, ordered LoRA composition,
and temporal masks. Cache Diffusion offers generic step/block caching, but its
documentation does not validate those Nirmal semantics. Treat Kiyo-specific
quantization and caching as model-specific research. Validate calibration
data, adapter behavior, flicker, detail retention, and restore verification
before enabling it in presets. RMSNorm/RoPE fusion is likewise a backend
implementation detail to measure after the official runtime is pinned, not an
independent Nirmal feature claim.

### RTX Video Super Resolution

NVIDIA's RTX Video SDK describes Super Resolution and HDR effects for creative
and media playback applications, including offline rendering in creative apps.
Its integration surface is a native Windows C/C++ API, not a first-party Python
package. That makes Super Resolution a candidate finishing backend, not proof
that Nirmal can invoke it as a supported frame-by-frame upscaler today. Confirm
the SDK distribution/license terms, supported API path, driver requirements,
frame and color behavior, and offline throughput before adding it to the Model
Hub. HDR is outside Nirmal's current SDR BT.709-only upscaler contract. Keep
Super Resolution behind an optional backend boundary until those checks pass.

## Intel OpenVINO path

OpenVINO 2026.5 lists LTX-2.3 among early CPU/GPU model support. Optimum Intel
2.4.0 release notes add `OVLTX2ConditionPipeline` for LTX-2.* video-to-video
and mention INT8/INT4 compression configurations for LTX-2.5. Its release
notes recommend OpenVINO and OpenVINO GenAI 2026.5.1 with NNCF 3.5.0. This is a
more direct basis for a separate optional OpenVINO backend than assuming that
Intel hardware can transparently co-process arbitrary PyTorch LTX layers.
These notes do not establish that OpenVINO LTX-2.3 can run Kiyo's LTX-2.5
checkpoint or Nirmal's LoRA/mask/window contract.

NNCF scoped compression can express per-layer policies. It still needs quality
and performance validation on the exact LTX export; it does not establish that
all Intel devices support all compressed operators. An OpenVINO helper route
for RF-DETR or verification is also plausible, but Nirmal must enumerate actual
devices and prove the exported model runs there before routing jobs away from
the NVIDIA GPU. Current LTX-2.3 release notes establish CPU/GPU early support,
not LTX execution on an Intel NPU.

## Current Nirmal contract gaps

- Stage 1 currently detects the conventional `tensorrt` package. TensorRT-RTX
  is a distinct runtime and is not installed on this host.
- The locked `Quantization` values (`auto`, `fp8`, `int8`, `nf4`, `none`) do not
  distinguish FP8 cast from scaled-MM, NVFP4 cast from prequantized, or Intel's
  asymmetric INT4/INT8 configurations. `nf4` must not be presented as NVFP4.
- Nirmal's scalar `TeaCache` setting is not the same contract as Model
  Optimizer's block/step cache configuration.
- The documented LTX PyPI names remain excluded pending package provenance
  review. Integration must use an approved, pinned upstream source path before
  the reference engine is treated as runnable.
- Nirmal's current upscaler contract is SDR BT.709 only; RTX Video HDR remains
  out of scope until a color-managed path and contract are designed.
- Intel device enumeration and `device_ids` semantics currently cover NVIDIA
  GPUs only. OpenVINO cannot be used as a scheduler destination until device
  discovery, backend capability states, and model-level compatibility checks
  are implemented.

## Required benchmark matrix

For each backend and model revision, record:

- GPU/CPU/NPU model, driver, runtime/package versions, and precision;
- model and adapter hashes, input resolution, frame count, and temporal window;
- cold compilation/load time and warm steady-state frames per second;
- peak dedicated GPU memory, shared GPU memory, and system RAM;
- output dimensions, color metadata, timestamps, and dropped/duplicated frames;
- residual mosaic result, sharpness gain, temporal flicker, and boundary seams;
- pass/fail on RTX 4070 12 GB and RTX 3060 6 GB separately.

No speedup is accepted if the output bypasses Stage 3 verification or changes
the user's selected restoration semantics.

## Local development machine snapshot

Read-only probes on 2026-12-29 found one NVIDIA GeForce RTX 4070 (compute
capability 8.9, 12,282 MiB reported, driver 621.47). The isolated Python
environment has the conventional `tensorrt` package but does not have
`tensorrt_rtx`, OpenVINO, NNCF, or Optimum installed. A Plug-and-Play device
query found no present Intel Arc/Graphics/NPU device matching those names; this
is not a complete inventory of Intel CPU capabilities. Therefore neither
TensorRT-RTX execution nor Intel-device offload has been verified on this host.

## Sources

- [TensorRT-RTX dynamic shapes](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/work-with-dynamic-shapes.html)
- [TensorRT-RTX CUDA Graphs and limitations](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/work-with-cuda-graphs.html)
- [TensorRT-RTX runtime cache](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/work-with-runtime-cache.html)
- [NVIDIA's LTX-Video benchmark context](https://developer.nvidia.com/blog/nvidia-tensorrt-for-rtx-introduces-an-optimized-inference-ai-library-on-windows/)
- [Lightricks LTX-2 optimization guide](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-pipelines/docs/optimization.md)
- [NVIDIA Model Optimizer diffusion examples and support matrix](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/diffusers/README.md)
- [NVIDIA Model Optimizer Windows LTX-2 QAD example](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/windows/diffusers/qad_example/README.md)
- [NVIDIA Model Optimizer LTX quantization entry point](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/diffusers/quantization/quantize.py)
- [NVIDIA RTX Video SDK](https://developer.nvidia.com/rtx-video-sdk)
- [OpenVINO 2026.5 release notes](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino.html)
- [Optimum Intel v2.4.0 release notes](https://github.com/huggingface/optimum-intel/releases/)
