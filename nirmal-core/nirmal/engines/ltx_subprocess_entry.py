"""Isolated LTX restoration entrypoint for Nirmal's worker interpreter.

Only the standard library is needed at import time. Load the ML runtime
on demand and treat the configured weights directory as read-only.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gc
import hashlib
import json
import math
import multiprocessing
import multiprocessing.shared_memory
import os
import platform
import sys
import time
import struct
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
_SAFE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
_DTYPE_ITEMSIZE = {"uint8": 1, "float16": 2, "float32": 4}
_SUPPORTED_VERSIONS = frozenset({"ltx-v1.2", "ltx-v1.1", "ltx-v1"})


class _WorkerFailure(Exception):
    def __init__(self, code: str, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code


def _is_safe_filename(name: Any) -> bool:
    return (
        isinstance(name, str)
        and 1 <= len(name) <= 128
        and ".." not in name
        and name[0].isalnum()
        and all(ch in _SAFE_CHARS for ch in name)
    )


def _contained_path(base_dir: Path, filename: str) -> Path:
    if not _is_safe_filename(filename):
        raise _WorkerFailure("invalid_request", f"Unsafe artifact filename: {filename!r}")
    base = base_dir.resolve()
    candidate = base_dir / filename
    if candidate.is_symlink():
        raise _WorkerFailure("invalid_request", f"Refusing symlinked artifact: {filename!r}")
    resolved = candidate.resolve()
    try:
        inside = (
            os.path.commonpath([os.path.normcase(str(base)), os.path.normcase(str(resolved))])
            == os.path.normcase(str(base))
        )
    except ValueError:
        inside = False
    if not inside or resolved == base:
        raise _WorkerFailure("invalid_request", f"Artifact escapes request directory: {filename!r}")
    return resolved


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _write_error_result(
    result_path: Path | None,
    request_id: str,
    code: str,
    message: str,
    runtime: dict[str, Any] | None = None,
) -> None:
    if result_path is None:
        return
    truncated = message.strip().replace("\r", " ")[:1024]
    payload: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id,
        "ok": False,
        "error_code": code,
        "error_message": truncated or code,
        "output": None,
        "runtime": dict(runtime or {}),
    }
    try:
        _write_json_atomic(result_path, payload)
    except OSError:
        pass


def _read_request(request_path: Path) -> tuple[dict[str, Any], Path]:
    if request_path.is_symlink() or not request_path.is_file():
        raise _WorkerFailure("invalid_request", f"Request manifest not found: {request_path}")
    size = request_path.stat().st_size
    if size <= 0 or size > 256 * 1024:
        raise _WorkerFailure("invalid_request", f"Request manifest size out of bounds: {size}")
    try:
        data = json.loads(request_path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _WorkerFailure("invalid_request", f"Malformed request manifest: {exc}") from exc
    if not isinstance(data, dict):
        raise _WorkerFailure("invalid_request", "Request manifest must be a JSON object")
    if data.get("protocol_version") != PROTOCOL_VERSION:
        raise _WorkerFailure(
            "invalid_request",
            f"Unsupported protocol_version: {data.get('protocol_version')!r}",
        )
    max_manifest_bytes = data.get("max_manifest_bytes", 256 * 1024)
    if isinstance(max_manifest_bytes, int) and size > max_manifest_bytes:
        raise _WorkerFailure("invalid_request", f"Request manifest exceeds max_manifest_bytes ({size})")
    return data, request_path.resolve().parent


def _validate_descriptor(desc: Any, *, field: str, max_tensor_bytes: int) -> dict[str, Any]:
    if not isinstance(desc, dict):
        raise _WorkerFailure("invalid_request", f"{field} must be an object")
    filename = desc.get("file")
    shape = desc.get("shape")
    dtype = desc.get("dtype")
    color_order = desc.get("color_order")
    byte_length = desc.get("byte_length")
    sha256 = desc.get("sha256")
    if not _is_safe_filename(filename):
        raise _WorkerFailure("invalid_request", f"{field}.file is invalid")
    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
        or shape[3] != 3
    ):
        raise _WorkerFailure("invalid_request", f"{field}.shape must be [N, H, W, 3]")
    if dtype != "uint8":
        raise _WorkerFailure("invalid_request", f"{field}.dtype must be 'uint8'")
    if color_order not in ("RGB", "BGR"):
        raise _WorkerFailure("invalid_request", f"{field}.color_order must be 'RGB' or 'BGR'")
    expected_len = shape[0] * shape[1] * shape[2] * shape[3] * _DTYPE_ITEMSIZE[dtype]
    if isinstance(byte_length, bool) or byte_length != expected_len or byte_length > max_tensor_bytes:
        raise _WorkerFailure("invalid_request", f"{field}.byte_length is invalid or exceeds bounds")
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise _WorkerFailure("invalid_request", f"{field}.sha256 is invalid")
    return {
        "file": filename,
        "shape": tuple(shape),
        "dtype": dtype,
        "color_order": color_order,
        "byte_length": byte_length,
        "sha256": sha256.lower(),
    }


def _read_tensor_bytes(work_dir: Path, desc: dict[str, Any], max_tensor_bytes: int) -> bytes:
    path = _contained_path(work_dir, desc["file"])
    if not path.is_file():
        raise _WorkerFailure("invalid_request", f"Missing tensor file: {desc['file']}")
    size = path.stat().st_size
    if size > max_tensor_bytes or size != desc["byte_length"]:
        raise _WorkerFailure(
            "invalid_request",
            f"Tensor file {desc['file']} size mismatch ({size} != {desc['byte_length']})",
        )
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != desc["sha256"]:
        raise _WorkerFailure("invalid_request", f"Tensor file {desc['file']} sha256 mismatch")
    return raw


def _read_shared_tensor_bytes(shared_desc: Any, tensor_desc: dict[str, Any], max_tensor_bytes: int) -> bytes:
    """Copy one validated host frame slot and close this worker's SHM handle."""
    if not isinstance(shared_desc, dict):
        raise _WorkerFailure("invalid_request", "shared frame descriptor must be an object")
    name = shared_desc.get("name")
    slot_index = shared_desc.get("slot_index")
    shape = shared_desc.get("shape")
    dtype = shared_desc.get("dtype")
    generation = shared_desc.get("generation")
    byte_length = shared_desc.get("byte_length")
    slot_count = shared_desc.get("slot_count")
    slot_capacity = shared_desc.get("slot_capacity")
    if (
        not _is_safe_filename(name)
        or not isinstance(shape, list)
        or tuple(shape) != tuple(tensor_desc["shape"])
        or dtype != tensor_desc["dtype"]
        or isinstance(slot_index, bool)
        or not isinstance(slot_index, int)
        or isinstance(generation, bool)
        or not isinstance(generation, int)
        or generation <= 0
        or generation % 2
        or isinstance(slot_count, bool)
        or not isinstance(slot_count, int)
        or slot_count < 2
        or not 0 <= slot_index < slot_count
        or isinstance(slot_capacity, bool)
        or not isinstance(slot_capacity, int)
        or slot_capacity <= 0
        or isinstance(byte_length, bool)
        or not isinstance(byte_length, int)
        or byte_length != tensor_desc["byte_length"]
        or byte_length > slot_capacity
        or byte_length > max_tensor_bytes
    ):
        raise _WorkerFailure("invalid_request", "shared frame descriptor fields are invalid or mismatched")
    stride = 8 + slot_capacity
    try:
        memory = multiprocessing.shared_memory.SharedMemory(name=name, create=False)
    except (FileNotFoundError, OSError) as exc:
        raise _WorkerFailure("invalid_request", f"shared frame ring is unavailable: {exc}") from exc
    try:
        if memory.size < stride * slot_count:
            raise _WorkerFailure("invalid_request", "shared frame ring is smaller than its descriptor")
        offset = slot_index * stride
        before = struct.unpack_from("<Q", memory.buf, offset)[0]
        if before != generation or before % 2:
            raise _WorkerFailure("invalid_request", "shared frame slot generation is stale or being written")
        start = offset + 8
        raw = bytes(memory.buf[start:start + byte_length])
        after = struct.unpack_from("<Q", memory.buf, offset)[0]
        if before != after:
            raise _WorkerFailure("invalid_request", "shared frame slot changed during read")
        if hashlib.sha256(raw).hexdigest() != tensor_desc["sha256"]:
            raise _WorkerFailure("invalid_request", "shared frame slot sha256 mismatch")
        return raw
    finally:
        memory.close()


@contextlib.contextmanager
def _open_shared_tensor_array(shared_desc: Any, tensor_desc: dict[str, Any], max_tensor_bytes: int):
    """Yield a validated numpy view over a SHM frame slot without copying it."""
    if not isinstance(shared_desc, dict):
        raise _WorkerFailure("invalid_request", "shared frame descriptor must be an object")
    name = shared_desc.get("name")
    slot_index = shared_desc.get("slot_index")
    shape = shared_desc.get("shape")
    dtype = shared_desc.get("dtype")
    generation = shared_desc.get("generation")
    byte_length = shared_desc.get("byte_length")
    slot_count = shared_desc.get("slot_count")
    slot_capacity = shared_desc.get("slot_capacity")
    if (
        not _is_safe_filename(name)
        or not isinstance(shape, list)
        or tuple(shape) != tuple(tensor_desc["shape"])
        or dtype != tensor_desc["dtype"]
        or isinstance(slot_index, bool)
        or not isinstance(slot_index, int)
        or isinstance(generation, bool)
        or not isinstance(generation, int)
        or generation <= 0
        or generation % 2
        or isinstance(slot_count, bool)
        or not isinstance(slot_count, int)
        or slot_count < 2
        or not 0 <= slot_index < slot_count
        or isinstance(slot_capacity, bool)
        or not isinstance(slot_capacity, int)
        or slot_capacity <= 0
        or isinstance(byte_length, bool)
        or not isinstance(byte_length, int)
        or byte_length != tensor_desc["byte_length"]
        or byte_length > slot_capacity
        or byte_length > max_tensor_bytes
    ):
        raise _WorkerFailure("invalid_request", "shared frame descriptor fields are invalid or mismatched")
    try:
        import numpy as np
        memory = multiprocessing.shared_memory.SharedMemory(name=name, create=False)
    except (ImportError, FileNotFoundError, OSError) as exc:
        raise _WorkerFailure("invalid_request", f"shared frame ring is unavailable: {exc}") from exc
    frame = None
    payload_view = None
    try:
        stride = 8 + slot_capacity
        if memory.size < stride * slot_count:
            raise _WorkerFailure("invalid_request", "shared frame ring is smaller than its descriptor")
        offset = slot_index * stride
        before = struct.unpack_from("<Q", memory.buf, offset)[0]
        if before != generation or before % 2:
            raise _WorkerFailure("invalid_request", "shared frame slot generation is stale or being written")
        start = offset + 8
        payload_view = memoryview(memory.buf)[start:start + byte_length]
        if hashlib.sha256(payload_view).hexdigest() != tensor_desc["sha256"]:
            raise _WorkerFailure("invalid_request", "shared frame slot sha256 mismatch")
        after = struct.unpack_from("<Q", memory.buf, offset)[0]
        if before != after:
            raise _WorkerFailure("invalid_request", "shared frame slot changed during read")
        frame = np.ndarray(tuple(tensor_desc["shape"]), dtype=np.uint8, buffer=memory.buf, offset=start)
        yield frame
    finally:
        if frame is not None:
            del frame
        if payload_view is not None:
            payload_view.release()
        memory.close()


def _resolve_weights_dir(weights_root: Path, version: str) -> Path:
    if weights_root.name == version:
        return weights_root
    candidates = _restoration_artifact_candidates(weights_root, version)
    return next((candidate for candidate in candidates if candidate.is_dir()), weights_root)


def _restoration_artifact_candidates(root: Path, relative_path: str) -> tuple[Path, ...]:
    try:
        from nirmal.api.registry import restoration_artifact_candidates

        return restoration_artifact_candidates(root, relative_path)
    except (ImportError, ModuleNotFoundError):
        relative = Path(relative_path.replace("\\", "/"))
        candidates = [root / relative]
        if root.name.casefold() == "restoration":
            if relative.parts and relative.parts[0].casefold() == "restoration":
                candidates.append(root.joinpath(*relative.parts[1:]))
        else:
            candidates.append(root / "restoration" / relative)
        return tuple(dict.fromkeys(candidates))


class _StandaloneLtxWeights:
    """Read-only Kiyo LTX v1.x layout helpers for the standalone LTX packages."""

    @staticmethod
    def ltx_paths(weights_dir: Path, version: str) -> tuple[Path, Path, Path]:
        shared_rel = Path("shared") / "ltx-2.5-22b-distilled"
        roots = (weights_dir, weights_dir.parent, weights_dir.parent.parent)
        candidates = tuple(
            candidate
            for root in roots
            for candidate in _restoration_artifact_candidates(root, str(shared_rel))
        )
        shared = next((candidate for candidate in candidates if candidate.is_dir()), candidates[0])
        return (
            shared / "ltx-transformer.safetensors",
            shared / "ltx-vae.safetensors",
            shared / "ltx-prompt.safetensors",
        )

    @staticmethod
    def has_adapter(version: str) -> bool:
        return version in _SUPPORTED_VERSIONS

    @staticmethod
    def lora_path(weights_dir: Path, version: str) -> Path:
        return weights_dir / f"{version}-lora.safetensors"


def _standalone_runtime(np: Any, kukkiri_error: ImportError) -> tuple[Any, Any, Any, str | None]:
    """Resolve the pinned Lightricks runtime without importing Kukkiri."""
    try:
        import torch
        from ltx_core.components.diffusion_steps import EulerDiffusionStep
        from ltx_core.components.noisers import GaussianNoiser
        from ltx_core.components.patchifiers import VideoLatentPatchifier
        from ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
        from ltx_core.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        from ltx_core.model.transformer import LTXVideoOnlyModelConfigurator
        from ltx_core.model.transformer.model import X0Model
        from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
        from ltx_core.tools import VideoLatentTools
        from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape, VideoPixelShape
        from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder
        from ltx_pipelines.utils.blocks.diffusion_stage import _build_state
        from ltx_pipelines.utils.denoisers import SimpleDenoiser
        from ltx_pipelines.utils.helpers import create_initial_video_latent
        from ltx_pipelines.utils.samplers import _step_state
        from ltx_pipelines.utils.types import ModalitySpec
        from safetensors.torch import load_file
    except ImportError as exc:
        raise _WorkerFailure(
            "runtime_unavailable",
            "kukkiri.ltx is unavailable and the standalone ltx-core runtime could not be imported "
            f"(Kukkiri: {kukkiri_error}; standalone: {exc})",
            exit_code=3,
        ) from exc

    class StandaloneInt8Linear(torch.nn.Module):
        """LTX int8 linear layer used by the pinned distilled transformer."""

        ROWS = 16384

        def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
            super().__init__()
            self.in_features, self.out_features = in_features, out_features
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
            self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32))
            self.bias = torch.nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), False) if bias else None

        def forward(self, x: Any) -> Any:
            rows = x.reshape(-1, x.shape[-1])
            if rows.shape[0] > self.ROWS:
                y = torch.cat([self.forward(part) for part in rows.split(self.ROWS)])
                return y.reshape(*x.shape[:-1], self.out_features)
            if rows.shape[0] <= 16:
                y = rows.float() @ (self.weight.float() * self.weight_scale[:, None]).t()
            else:
                scale = rows.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127.0
                quantized = (rows.float() / scale).round().clamp(-127, 127).to(torch.int8)
                y = torch._int_mm(quantized, self.weight.t()).float() * scale * self.weight_scale
            y = y.to(x.dtype)
            if self.bias is not None:
                y = y + self.bias
            return y.reshape(*x.shape[:-1], self.out_features)

    def load_transformer(
        path: Path,
        device: Any,
        resident_blocks: int | None,
        adapter: Path | None,
        strength: float,
        lora_modules: list[tuple[Path, float]] | None = None,
        use_default_adapter: bool = True,
    ) -> Any:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        raw_config = metadata.get("config")
        if not isinstance(raw_config, str):
            raise _WorkerFailure("weights_unavailable", "The standalone LTX transformer has no model config metadata", 4)
        try:
            config = json.loads(raw_config)
        except json.JSONDecodeError as exc:
            raise _WorkerFailure("weights_unavailable", "The standalone LTX transformer config metadata is invalid", 4) from exc
        with torch.device("meta"):
            model = LTXVideoOnlyModelConfigurator.from_metadata({"config": config})
        # On Windows, even a small unmodified tensor can keep the entire
        # copy-on-write file mapping committed alongside the merged LoRA weights.
        adapters = list(lora_modules or ())
        if not adapters and adapter is not None:
            adapters.append((adapter, float(strength)))
        if not adapters and use_default_adapter:
            default_adapter = _StandaloneLtxWeights.lora_path(path.parent.parent, "ltx-v1.2")
            if default_adapter.is_file():
                adapters.append((default_adapter, float(strength)))
        backend = "pread" if os.name == "nt" and adapters else "mmap"
        state = {
            key.removeprefix("model.diffusion_model."): value
            for key, value in load_file(str(path), device="cpu", backend=backend).items()
        }
        for name, module in list(model.named_modules()):
            if not isinstance(module, torch.nn.Linear) or f"{name}.weight_scale" not in state:
                continue
            parent_name, _, child_name = name.rpartition(".")
            with torch.device("meta"):
                replacement = StandaloneInt8Linear(
                    module.in_features, module.out_features, module.bias is not None
                )
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, replacement)

        if adapters:
            deltas: dict[str, Any] = {}
            applied = 0
            effective = 0
            for adapter_path, adapter_strength in adapters:
                if not adapter_path.is_file():
                    raise _WorkerFailure("weights_unavailable", f"Configured LTX adapter file does not exist: {adapter_path}", 4)
                if adapter_strength == 0.0:
                    continue
                effective += 1
                adapter_state = load_file(str(adapter_path), device="cpu", backend="pread" if os.name == "nt" else "mmap")
                module_applied = 0
                for a_key, a in adapter_state.items():
                    if not a_key.endswith(".lora_A.weight"):
                        continue
                    layer_name = a_key.removeprefix("model.").removeprefix("diffusion_model.").removesuffix(".lora_A.weight")
                    b_key = a_key.replace("lora_A", "lora_B")
                    weight_key = f"{layer_name}.weight"
                    if b_key not in adapter_state or weight_key not in state:
                        raise _WorkerFailure("weights_unavailable", f"LTX adapter does not fit this model ({layer_name})", 4)
                    delta = adapter_state[b_key].float() @ a.float() * float(adapter_strength)
                    if layer_name in deltas:
                        deltas[layer_name].add_(delta)
                    else:
                        deltas[layer_name] = delta
                    module_applied += 1
                del adapter_state
                if not module_applied:
                    raise _WorkerFailure("weights_unavailable", f"The configured LTX adapter has no compatible LoRA tensors: {adapter_path}", 4)
                applied += module_applied

            for layer_name, delta in deltas.items():
                weight_key = f"{layer_name}.weight"
                scale_key = f"{layer_name}.weight_scale"
                if scale_key in state:
                    full = state[weight_key].float() * state[scale_key][:, None] + delta
                    row_scale = full.abs().amax(1).clamp_min(1e-12) / 127.0
                    state[weight_key] = (full / row_scale[:, None]).round().clamp(-127, 127).to(torch.int8)
                    state[scale_key] = row_scale
                else:
                    state[weight_key] = (state[weight_key].float() + delta).to(state[weight_key].dtype)
            if effective and not applied:
                raise _WorkerFailure("weights_unavailable", "The configured LTX adapters have no compatible LoRA tensors", 4)

        try:
            model.load_state_dict(state, strict=True, assign=True)
        except RuntimeError as exc:
            raise _WorkerFailure("weights_unavailable", f"Standalone LTX transformer state dict mismatch: {exc}", 4) from exc
        del state
        wrapped = X0Model(model).eval()
        for tensor in list(wrapped.parameters()) + list(wrapped.buffers()):
            if tensor.is_meta:
                raise _WorkerFailure("weights_unavailable", "Standalone LTX transformer has uninitialized meta tensors", 4)

        blocks = wrapped.velocity_model.transformer_blocks
        keep = len(blocks) if resident_blocks is None else max(0, min(len(blocks), int(resident_blocks)))
        streamed_ids: set[int] = set()
        if device.type == "cuda":
            for index, block in enumerate(blocks):
                if index < keep:
                    block.to(device)
                    continue
                parked = []
                for tensor in list(block.parameters()) + list(block.buffers()):
                    cpu_tensor = tensor.data.to("cpu")
                    tensor.data = cpu_tensor
                    parked.append((tensor, cpu_tensor))
                    streamed_ids.add(id(tensor))

                def load_block(_module: Any, _args: Any, parked_tensors: Any = parked) -> None:
                    for tensor, cpu_tensor in parked_tensors:
                        tensor.data = cpu_tensor.to(device, non_blocking=True)

                def unload_block(_module: Any, _args: Any, _result: Any, parked_tensors: Any = parked) -> None:
                    for tensor, cpu_tensor in parked_tensors:
                        tensor.data = cpu_tensor

                block.register_forward_pre_hook(load_block)
                block.register_forward_hook(unload_block)
            for tensor in list(wrapped.parameters()) + list(wrapped.buffers()):
                if id(tensor) not in streamed_ids and tensor.device.type != "cuda":
                    tensor.data = tensor.data.to(device)
        else:
            wrapped.to(device)
        return wrapped

    class StandaloneLtxRestorer:
        def __init__(
            self,
            weights_dir: Path,
            device: str = "cuda",
            compile: bool = False,
            resident_blocks: int | None = None,
            strength: float = 1.0,
            adapter: Path | None = None,
            lora_modules: list[tuple[Path, float]] | None = None,
            use_default_adapter: bool = True,
            map_blocks: bool = False,
            version: str | None = None,
            low_memory: bool = False,
        ) -> None:
            del compile, map_blocks, low_memory
            from ltx_core.model.video_vae.memory_efficient_decode import disable_memory_efficient_decode

            if version not in _SUPPORTED_VERSIONS:
                raise _WorkerFailure("invalid_request", f"Unsupported standalone LTX version: {version!r}")
            transformer_path, vae_path, prompt_path = _StandaloneLtxWeights.ltx_paths(weights_dir, version)
            self.device = torch.device(device)
            self.dtype = torch.bfloat16
            older = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] < 8
            self.vae_dtype = torch.float16 if older else self.dtype
            self.context = load_file(str(prompt_path), device="cpu")["video_encoding"].to(self.device, self.dtype)
            resolved_adapter = adapter
            resolved_modules = list(lora_modules or ())
            if not resolved_modules and resolved_adapter is None and use_default_adapter:
                default_adapter = _StandaloneLtxWeights.lora_path(weights_dir, version)
                if default_adapter.is_file():
                    resolved_modules.append((default_adapter, float(strength)))
            elif not resolved_modules and resolved_adapter is not None:
                resolved_modules.append((resolved_adapter, float(strength)))
            self.model = load_transformer(
                transformer_path,
                self.device,
                resident_blocks,
                None,
                strength,
                lora_modules=resolved_modules,
                use_default_adapter=use_default_adapter,
            )
            self.encoder = ImageConditioner(str(vae_path), self.vae_dtype, self.device)._encoder_builder.build(
                device=self.device, dtype=self.vae_dtype
            ).eval()
            decoder = VideoDecoder(str(vae_path), self.vae_dtype, self.device)._prepared_builder().build(
                device=self.device, dtype=self.vae_dtype
            )
            self.decoder = disable_memory_efficient_decode(decoder.eval())

        @torch.inference_mode()
        def restore_canvas(self, crops: Any, lead: Any = None) -> Any:
            x = torch.from_numpy(np.ascontiguousarray(crops)).to(self.device).flip(-1)
            n, height, width = x.shape[:3]
            padded_frames = 8 * -(-(n - 1) // 8) + 1
            if padded_frames > n:
                x = torch.cat([x, x[-1:].expand(padded_frames - n, -1, -1, -1)])
            video = (x.float() / 127.5 - 1.0).to(self.vae_dtype).permute(3, 0, 1, 2)[None]
            del x
            tiles = None
            if padded_frames > 41:
                tiles = TileSizeConfig(frames=DimensionSizeConfig(tile_size=40, overlap=16))
            ref = (self.encoder(video) if tiles is None else self.encoder.tiled_encode(video, tiles)).to(self.dtype)
            conditionings = [VideoConditionByReferenceLatent(ref)]
            if lead is not None:
                lead_tensor = torch.from_numpy(np.ascontiguousarray(lead)).to(self.device).flip(-1)
                lead_video = (lead_tensor.permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0).to(self.vae_dtype)
                conditionings.insert(0, VideoConditionByLatentIndex(self.encoder(lead_video).to(self.dtype), 0.85, 0))
                del lead_tensor, lead_video
            del video
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            scale_factors = SpatioTemporalScaleFactors.default()
            latent = create_initial_video_latent(
                pixel_shape=VideoPixelShape(batch=1, frames=padded_frames, height=height, width=width, fps=30.0),
                device=self.device,
                dtype=self.dtype,
                scale_factors=scale_factors,
            )
            spec = ModalitySpec(latent=latent, conditioning_fps=30.0, context=self.context, conditionings=conditionings)
            tools = VideoLatentTools(
                VideoLatentPatchifier(patch_size=1), VideoLatentShape.from_torch_shape(latent.shape),
                30.0, scale_factors=scale_factors,
            )
            generator = torch.Generator(device=self.device).manual_seed(42)
            state = _build_state(spec, tools, GaussianNoiser(generator=generator), self.dtype, self.device)
            sigmas = torch.tensor((1.0, 0.725, 0.0), device=self.device)
            for step in range(len(sigmas) - 1):
                result, _ = SimpleDenoiser()(self.model, state, None, sigmas, step, self.context, None)
                state = _step_state(state, result.denoised, EulerDiffusionStep(), sigmas, step)
            latent_out = tools.unpatchify(tools.clear_conditioning(state)).latent
            decoded = []
            for frame_batch in self.decoder.decode_video(latent_out.to(self.vae_dtype), tiles, generator):
                remaining = n - sum(len(part) for part in decoded)
                decoded.append(frame_batch[:remaining].float().clamp(0, 1))
                if sum(len(part) for part in decoded) >= n:
                    break
            out = torch.cat(decoded, dim=0)
            out = (out * 255.0 + 0.5).to(torch.uint8).flip(-1).cpu().numpy()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return out[:n]

    return np, StandaloneLtxRestorer, _StandaloneLtxWeights, None


def _import_runtime() -> tuple[Any, Any, Any, str | None]:
    try:
        import numpy as np
    except ImportError as exc:
        raise _WorkerFailure(
            "runtime_unavailable",
            f"numpy is unavailable in the configured worker interpreter: {exc}",
            exit_code=3,
        ) from exc

    try:
        import kukkiri
        from kukkiri import weights as kukkiri_weights
        from kukkiri.ltx import LtxRestorer
    except ImportError as exc:
        return _standalone_runtime(np, exc)

    if not callable(LtxRestorer) or not hasattr(LtxRestorer, "restore_canvas"):
        raise _WorkerFailure(
            "runtime_unavailable",
            "Imported kukkiri.ltx.LtxRestorer does not expose restore_canvas",
            exit_code=3,
        )
    version = getattr(kukkiri, "__version__", None)
    return np, LtxRestorer, kukkiri_weights, str(version) if version is not None else None


def _check_weights_read_only(
    kukkiri_weights: Any,
    weights_dir: Path,
    version: str,
    adapter_path: Path | None,
    lora_modules: list[tuple[Path, float]] | None = None,
) -> None:
    if not weights_dir.is_dir():
        raise _WorkerFailure(
            "weights_unavailable",
            f"Weights directory does not exist: {weights_dir}",
            exit_code=4,
        )
    required = list(kukkiri_weights.ltx_paths(weights_dir, version))
    if lora_modules:
        required.extend(path for path, _ in lora_modules)
    elif kukkiri_weights.has_adapter(version):
        required.append(adapter_path if adapter_path is not None else kukkiri_weights.lora_path(weights_dir, version))
    missing = [str(p) for p in required if not Path(p).is_file()]
    if missing:
        raise _WorkerFailure(
            "weights_unavailable",
            f"Missing required LTX weight files (read-only check): {', '.join(missing)}",
            exit_code=4,
        )


def _to_bgr(np: Any, raw: bytes, desc: dict[str, Any]) -> Any:
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(desc["shape"])
    if desc["color_order"] == "RGB":
        return np.ascontiguousarray(arr[..., ::-1]).copy()
    return arr.copy(order="C")


def _resolve_resident_blocks(
    *, total_bytes: int, free_bytes: int, explicit: int | None = None
) -> int:
    total_gb = max(0.0, float(total_bytes) / float(1024**3))
    free_gb = max(0.0, min(total_gb, float(free_bytes) / float(1024**3)))
    if total_gb <= 8.0:
        return 0
    max_safe = max(0, min(48, int((min(total_gb, free_gb) - 9.0) / 0.27)))
    if explicit is not None:
        return max(0, min(max_safe, int(explicit)))
    return max_safe


def _apply_low_vram_cap(torch: Any, device_index: int, total_gb: float) -> float | None:
    if total_gb > 8.0:
        return None
    cap_gb = round(min(5.4, 0.90 * max(total_gb, 0.1)), 4)
    setter = getattr(torch.cuda, "set_per_process_memory_fraction", None)
    if not callable(setter):
        raise _WorkerFailure(
            "runtime_unavailable",
            f"This PyTorch runtime cannot enforce the {cap_gb:.2f} GiB low-VRAM memory cap.",
            exit_code=3,
        )
    try:
        setter(min(0.90, cap_gb / max(total_gb, 0.1)), device_index)
    except Exception as exc:
        raise _WorkerFailure(
            "runtime_unavailable",
            f"Failed to enforce the {cap_gb:.2f} GiB low-VRAM memory cap: {exc}",
            exit_code=3,
        ) from exc
    return cap_gb


def _run_detect_request(
    req: dict[str, Any],
    *,
    work_dir: Path,
    result_path: Path,
    request_id: str,
    daemon_state: dict[str, Any] | None,
    runtime: dict[str, Any],
) -> int:
    try:
        import numpy as np
        from kukkiri.detector import CensorDetector, RFDETRSize
    except ImportError as exc:
        raise _WorkerFailure("runtime_unavailable", f"Kukkiri RF-DETR runtime is unavailable: {exc}", 3) from exc

    max_tensor_bytes = int(req.get("max_tensor_bytes", 512 * 1024 * 1024))
    frame_desc = _validate_descriptor(req.get("frame"), field="frame", max_tensor_bytes=max_tensor_bytes)
    threshold = req.get("threshold", 0.35)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
        raise _WorkerFailure("invalid_request", "threshold must be finite and in [0, 1]")
    weights_path = req.get("detector_weights_path")
    metadata_path = req.get("detector_metadata_path")
    if not isinstance(weights_path, str) or not Path(weights_path).is_absolute() or not Path(weights_path).is_file():
        raise _WorkerFailure("weights_unavailable", "verified RF-DETR detector weights are unavailable", 4)
    if not isinstance(metadata_path, str) or not Path(metadata_path).is_absolute() or not Path(metadata_path).is_file():
        raise _WorkerFailure("weights_unavailable", "verified RF-DETR detector metadata is unavailable", 4)
    try:
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        class_names = metadata["args"]["class_names"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise _WorkerFailure("weights_unavailable", "RF-DETR detector metadata is invalid", 4) from exc
    if not isinstance(class_names, list) or any(not isinstance(name, str) for name in class_names):
        raise _WorkerFailure("weights_unavailable", "RF-DETR detector class metadata is invalid", 4)

    key = (str(Path(weights_path).resolve()), int(Path(weights_path).stat().st_size))
    state = daemon_state if daemon_state is not None else {}
    detector = state.get("rfdetr_detector")
    if state.get("rfdetr_detector_key") != key or detector is None:
        try:
            import torch
            from safetensors.torch import load_file

            checkpoint_path = work_dir / "rfdetr-worker.pth"
            torch.save({"model": load_file(weights_path, device="cpu"), **metadata}, checkpoint_path)
            detector = CensorDetector(
                os.fspath(checkpoint_path),
                size=RFDETRSize.SEG_MEDIUM,
                threshold=float(threshold),
                device="cuda",
                grid_masks=True,
            )
        except Exception as exc:
            raise _WorkerFailure("runtime_unavailable", f"RF-DETR model could not load: {type(exc).__name__}: {exc}", 3) from exc
        state["rfdetr_detector"] = detector
        state["rfdetr_detector_key"] = key
    detector.threshold = float(threshold)

    frame_shared = req.get("frame_shared")
    def run_detector(frame_bgr: Any) -> Any:
        return detector.detect_frames_fast([frame_bgr], batch_size=1)

    inference_started = time.perf_counter()
    if frame_shared is None:
        raw = _read_tensor_bytes(work_dir, frame_desc, max_tensor_bytes)
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(frame_desc["shape"])
        results = run_detector(np.ascontiguousarray(frame[0, ..., ::-1]))
    else:
        with _open_shared_tensor_array(frame_shared, frame_desc, max_tensor_bytes) as frame:
            results = run_detector(np.ascontiguousarray(frame[0, ..., ::-1]))
    runtime["inference_ms"] = round((time.perf_counter() - inference_started) * 1000.0, 3)
    detections = []
    for item in (results[0] if results else []):
        label = int(item.label)
        class_name = class_names[label] if 0 <= label < len(class_names) else ""
        if class_name.casefold() not in {"mosaic", "face_mosaic"}:
            continue
        mask = None
        if item.mask is not None:
            mask_array = np.asarray(item.mask, dtype=np.bool_)
            mask = {
                "shape": [int(mask_array.shape[0]), int(mask_array.shape[1])],
                "data": base64.b64encode(np.packbits(mask_array.reshape(-1)).tobytes()).decode("ascii"),
            }
        detections.append(
            {
                "box": [int(value) for value in item.box],
                "score": float(item.score),
                "mask": mask,
            }
        )
    _write_json_atomic(
        result_path,
        {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": request_id,
            "operation": "detect",
            "ok": True,
            "detections": detections,
            "runtime": {**runtime, "detector_backend": "rfdetr_worker"},
        },
    )
    return 0


def _run_detect_rpc(
    req: dict[str, Any],
    *,
    work_dir: Path,
    daemon_state: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    request_id = str(req.get("request_id") or "unknown")
    result_path = work_dir / "detect-result.json"
    runtime: dict[str, Any] = {"python": platform.python_version(), "executable": sys.executable}
    try:
        exit_code = _run_detect_request(
            req,
            work_dir=work_dir,
            result_path=result_path,
            request_id=request_id,
            daemon_state=daemon_state,
            runtime=runtime,
        )
    except _WorkerFailure as exc:
        _write_error_result(result_path, request_id, exc.code, exc.message, runtime)
        exit_code = exc.exit_code
    except Exception as exc:
        _write_error_result(
            result_path,
            request_id,
            "inference_failed",
            f"{type(exc).__name__}: {exc}",
            runtime,
        )
        exit_code = 5
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        payload = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": request_id,
            "operation": "detect",
            "ok": False,
            "detections": [],
            "error_message": "RF-DETR worker did not produce a valid result",
        }
    finally:
        try:
            result_path.unlink(missing_ok=True)
        except OSError:
            pass
    if not isinstance(payload, dict):
        payload = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": request_id,
            "operation": "detect",
            "ok": False,
            "detections": [],
            "error_message": "RF-DETR worker result must be an object",
        }
        exit_code = 5
    elif payload.get("operation") != "detect":
        payload["operation"] = "detect"
        payload["ok"] = exit_code == 0
        payload["detections"] = []
    return exit_code, payload


def _run_request(request_path: Path, *, daemon_state: dict[str, Any] | None = None) -> int:
    started = time.monotonic()
    request_id = "unknown"
    result_path: Path | None = None
    runtime: dict[str, Any] = {
        "python": platform.python_version(),
        "executable": sys.executable,
    }
    try:
        req, work_dir = _read_request(request_path)
        request_id = str(req.get("request_id") or "unknown")
        result_file = req.get("result_file", "result.json")
        result_path = _contained_path(work_dir, result_file)
        output_file = req.get("output_file", "output.bin")
        output_path = _contained_path(work_dir, output_file)

        if req.get("operation") == "detect":
            return _run_detect_request(
                req,
                work_dir=work_dir,
                result_path=result_path,
                request_id=request_id,
                daemon_state=daemon_state,
                runtime=runtime,
            )

        max_tensor_bytes = int(req.get("max_tensor_bytes", 512 * 1024 * 1024))
        weights_version = req.get("weights_version")
        if weights_version not in _SUPPORTED_VERSIONS:
            raise _WorkerFailure("invalid_request", f"Unsupported weights_version: {weights_version!r}")

        weights_root_raw = req.get("weights_root")
        if not isinstance(weights_root_raw, str) or not weights_root_raw:
            raise _WorkerFailure("invalid_request", "weights_root must be a non-empty string")
        weights_dir = _resolve_weights_dir(Path(weights_root_raw), weights_version)
        runtime["weights_dir"] = str(weights_dir)

        adapter_raw = req.get("adapter_path")
        adapter_path = Path(adapter_raw) if isinstance(adapter_raw, str) and adapter_raw else None
        if adapter_path is not None and not adapter_path.is_file():
            raise _WorkerFailure(
                "weights_unavailable",
                f"Configured adapter file does not exist: {adapter_path}",
                exit_code=4,
            )

        raw_modules = req.get("lora_modules", [])
        if not isinstance(raw_modules, list) or len(raw_modules) > 32:
            raise _WorkerFailure("invalid_request", "lora_modules must be a list of at most 32 entries")
        lora_modules: list[tuple[Path, float]] = []
        seen_modules: set[str] = set()
        for index, item in enumerate(raw_modules):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise _WorkerFailure("invalid_request", f"lora_modules[{index}] must be a (path, strength) pair")
            raw_path, raw_strength = item
            if not isinstance(raw_path, str) or not raw_path:
                raise _WorkerFailure("invalid_request", f"lora_modules[{index}] path must be a non-empty string")
            if isinstance(raw_strength, bool) or not isinstance(raw_strength, (int, float)) or not math.isfinite(float(raw_strength)) or not 0.0 <= float(raw_strength) <= 2.0:
                raise _WorkerFailure("invalid_request", f"lora_modules[{index}] strength must be finite and in [0, 2]")
            module_path = Path(raw_path)
            normalized = os.path.normcase(os.path.normpath(str(module_path)))
            if not module_path.is_absolute() or normalized in seen_modules:
                raise _WorkerFailure("invalid_request", f"lora_modules[{index}] path must be absolute and unique")
            if not module_path.is_file():
                raise _WorkerFailure("weights_unavailable", f"Configured LoRA module file does not exist: {module_path}", 4)
            seen_modules.add(normalized)
            lora_modules.append((module_path, float(raw_strength)))

        # Legacy callers provide adapter_path + strength. Prefer the new global
        # lora_strength spelling when present, without changing v1 defaults.
        requested_lora_strength = req.get("lora_strength")
        if requested_lora_strength is not None and (
            isinstance(requested_lora_strength, bool)
            or not isinstance(requested_lora_strength, (int, float))
            or not math.isfinite(float(requested_lora_strength))
            or not 0.0 <= float(requested_lora_strength) <= 2.0
        ):
            raise _WorkerFailure("invalid_request", "lora_strength must be finite and in [0, 2]")
        if (lora_modules or requested_lora_strength is not None) and adapter_path is not None and not any(
            os.path.normcase(os.path.normpath(str(path))) == os.path.normcase(os.path.normpath(str(adapter_path)))
            for path, _ in lora_modules
        ):
            lora_modules.append((adapter_path, float(requested_lora_strength if requested_lora_strength is not None else req.get("strength", 1.05))))

        crops_desc = _validate_descriptor(req.get("crops"), field="crops", max_tensor_bytes=max_tensor_bytes)
        lead_raw_desc = req.get("lead")
        lead_desc = (
            _validate_descriptor(lead_raw_desc, field="lead", max_tensor_bytes=max_tensor_bytes)
            if lead_raw_desc is not None
            else None
        )
        output_color_order = req.get("output_color_order")
        if output_color_order not in ("RGB", "BGR"):
            raise _WorkerFailure("invalid_request", f"Invalid output_color_order: {output_color_order!r}")
        expected_shape_raw = req.get("expected_output_shape")
        if not isinstance(expected_shape_raw, list) or len(expected_shape_raw) != 4:
            raise _WorkerFailure("invalid_request", "expected_output_shape must be [N, H, W, 3]")
        expected_shape = tuple(expected_shape_raw)

        device = str(req.get("device", "cuda"))
        compile_enabled = bool(req.get("compile", False))
        strength = float(requested_lora_strength if requested_lora_strength is not None else req.get("strength", 1.05))
        gpu_memory_cap_percent = req.get("gpu_memory_cap_percent")
        if gpu_memory_cap_percent is not None and (
            type(gpu_memory_cap_percent) is not int or not 1 <= gpu_memory_cap_percent <= 90
        ):
            raise _WorkerFailure("invalid_request", "gpu_memory_cap_percent must be an integer in [1, 90]")
        resident_blocks = req.get("resident_blocks")
        map_blocks = bool(req.get("map_blocks", False))
        low_memory = bool(req.get("low_memory", False))
        runtime.update(
            {
                "device": device,
                "compile": compile_enabled,
                "weights_version": weights_version,
                "input_color_order": crops_desc["color_order"],
                "output_color_order": output_color_order,
            }
        )

        # Read input tensors and verify hashes before loading heavyweight runtime.
        crops_shared = req.get("crops_shared")
        crops_bytes = (
            _read_shared_tensor_bytes(crops_shared, crops_desc, max_tensor_bytes)
            if crops_shared is not None
            else _read_tensor_bytes(work_dir, crops_desc, max_tensor_bytes)
        )
        lead_shared = req.get("lead_shared")
        lead_bytes = None
        if lead_desc is not None:
            lead_bytes = (
                _read_shared_tensor_bytes(lead_shared, lead_desc, max_tensor_bytes)
                if lead_shared is not None
                else _read_tensor_bytes(work_dir, lead_desc, max_tensor_bytes)
            )

        # Resolve the worker runtime before checking its weight layout.
        np, LtxRestorer, kukkiri_weights, kukkiri_version = _import_runtime()
        runtime["kukkiri_version"] = kukkiri_version
        if LtxRestorer.__name__ == "StandaloneLtxRestorer":
            runtime["runtime_backend"] = "standalone-ltx-core"

        _check_weights_read_only(kukkiri_weights, weights_dir, weights_version, adapter_path, lora_modules)

        if (lora_modules or requested_lora_strength is not None) and LtxRestorer.__name__ != "StandaloneLtxRestorer":
            # The public KukKiri API accepts a single adapter. Use the local
            # standalone implementation when explicit per-adapter strengths
            # are requested so the host protocol can preserve every LoRA.
            np, LtxRestorer, kukkiri_weights, kukkiri_version = _standalone_runtime(
                np,
                ImportError("explicit lora_modules require the standalone multi-LoRA loader"),
            )
            runtime["runtime_backend"] = "standalone-ltx-core"

        # Explicit conversion to BGR because kukkiri.ltx.LtxRestorer.restore_canvas
        # calls .flip(-1) on crops and lead before VAE encoding and on output afterward.
        crops_bgr = _to_bgr(np, crops_bytes, crops_desc)
        lead_bgr = _to_bgr(np, lead_bytes, lead_desc) if lead_desc is not None and lead_bytes is not None else None

        # Stage transformer blocks from live free VRAM while reserving the model's base budget.
        if device.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    device_index = 0
                    if ":" in device:
                        try:
                            device_index = int(device.split(":", 1)[1])
                        except ValueError:
                            device_index = 0
                    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
                    total_vram_gb = total_bytes / float(1024**3)
                    free_vram_gb = free_bytes / float(1024**3)
                    if gpu_memory_cap_percent is not None:
                        setter = getattr(torch.cuda, "set_per_process_memory_fraction", None)
                        if not callable(setter):
                            raise _WorkerFailure(
                                "runtime_unavailable",
                                "This PyTorch runtime cannot enforce gpu_memory_cap_percent.",
                                exit_code=3,
                            )
                        try:
                            setter(float(gpu_memory_cap_percent) / 100.0, device_index)
                        except Exception as exc:
                            raise _WorkerFailure(
                                "runtime_unavailable",
                                f"Failed to enforce gpu_memory_cap_percent={gpu_memory_cap_percent}: {exc}",
                                exit_code=3,
                            ) from exc
                        runtime["vram_cap_gb"] = round(total_vram_gb * gpu_memory_cap_percent / 100.0, 2)
                    if (
                        daemon_state is not None
                        and daemon_state.get("restorer") is not None
                    ):
                        if resident_blocks is None:
                            resident_blocks = daemon_state.get("resolved_resident_blocks", resident_blocks)
                        else:
                            resident_blocks = _resolve_resident_blocks(
                                total_bytes=total_bytes,
                                free_bytes=free_bytes,
                                explicit=resident_blocks,
                            )
                        if not low_memory:
                            low_memory = bool(daemon_state.get("resolved_low_memory", False))
                    else:
                        resident_blocks = _resolve_resident_blocks(
                            total_bytes=total_bytes,
                            free_bytes=free_bytes,
                            explicit=resident_blocks,
                        )
                        if total_vram_gb <= 8.0 or free_vram_gb <= 8.0:
                            low_memory = True
                    if total_vram_gb <= 8.0 and gpu_memory_cap_percent is None:
                        if daemon_state is None or daemon_state.get("restorer") is None:
                            cap_gb = _apply_low_vram_cap(torch, device_index, total_vram_gb)
                            if cap_gb is not None:
                                runtime["vram_cap_gb"] = cap_gb
                        else:
                            runtime["vram_cap_gb"] = round(min(5.4, 0.90 * total_vram_gb), 4)
                    runtime["auto_vram_gb"] = round(total_vram_gb, 2)
                    runtime["free_vram_gb"] = round(free_vram_gb, 2)
                    runtime["resolved_resident_blocks"] = resident_blocks
                    runtime["resolved_low_memory"] = low_memory
            except _WorkerFailure:
                raise
            except Exception as exc:
                # If free VRAM cannot be measured, prefer no resident blocks.
                low_memory = True
                resident_blocks = 0
                runtime["resolved_resident_blocks"] = 0
                runtime["resolved_low_memory"] = True
                runtime["resident_blocks_resolution_error"] = type(exc).__name__

        load_signature = (
            str(weights_dir),
            weights_version,
            str(adapter_path) if adapter_path is not None else None,
            tuple((str(path), module_strength) for path, module_strength in lora_modules),
            gpu_memory_cap_percent,
            device,
            compile_enabled,
            resident_blocks,
            map_blocks,
            low_memory,
            strength,
        )
        reused_model = bool(daemon_state is not None and daemon_state.get("restorer") is not None)
        if reused_model and daemon_state.get("load_signature") != load_signature:
            raise _WorkerFailure(
                "invalid_request",
                "A job-scoped LTX daemon cannot change model settings between restore windows.",
            )

        # LTX-2.5 Video VAE uses 32x spatial downsampling; reflect-pad non-32-multiple crops
        # and trim back to the exact requested (N, H, W, 3) output geometry.
        orig_h, orig_w = int(crops_bgr.shape[1]), int(crops_bgr.shape[2])
        pad_h = (32 - (orig_h % 32)) % 32
        pad_w = (32 - (orig_w % 32)) % 32
        if pad_h or pad_w:
            pad_mode = "reflect" if (orig_h > pad_h and orig_w > pad_w) else "edge"
            crops_bgr = np.ascontiguousarray(
                np.pad(crops_bgr, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode=pad_mode)
            )
            if lead_bgr is not None:
                lead_bgr = np.ascontiguousarray(
                    np.pad(lead_bgr, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode=pad_mode)
                )

        try:
            model_load_seconds = 0.0
            if reused_model:
                restorer = daemon_state["restorer"]
            else:
                load_started = time.monotonic()
                restorer_kwargs = {
                    "weights_dir": weights_dir,
                    "device": device,
                    "compile": compile_enabled,
                    "resident_blocks": resident_blocks,
                    "strength": strength,
                    "adapter": adapter_path,
                    "map_blocks": map_blocks,
                    "version": weights_version,
                    "low_memory": low_memory,
                }
                if LtxRestorer.__name__ == "StandaloneLtxRestorer":
                    restorer_kwargs["lora_modules"] = lora_modules
                    restorer_kwargs["use_default_adapter"] = not bool(lora_modules)
                restorer = LtxRestorer(
                    **restorer_kwargs,
                )
                model_load_seconds = time.monotonic() - load_started
                if daemon_state is not None:
                    daemon_state["restorer"] = restorer
                    daemon_state["load_signature"] = load_signature
                    daemon_state["resolved_resident_blocks"] = resident_blocks
                    daemon_state["resolved_low_memory"] = low_memory
            inference_started = time.monotonic()
            output_bgr = restorer.restore_canvas(crops_bgr, lead=lead_bgr)
            inference_seconds = time.monotonic() - inference_started
        except _WorkerFailure:
            raise
        except Exception as exc:
            raise _WorkerFailure(
                "inference_failed",
                f"LtxRestorer failed ({type(exc).__name__}): {exc}",
                exit_code=5,
            ) from exc

        if isinstance(output_bgr, np.ndarray) and (pad_h or pad_w):
            output_bgr = np.ascontiguousarray(output_bgr[:, :orig_h, :orig_w, :])

        if not isinstance(output_bgr, np.ndarray):
            raise _WorkerFailure(
                "invalid_response",
                f"LtxRestorer returned {type(output_bgr).__name__}, expected numpy.ndarray",
                exit_code=6,
            )
        if np.issubdtype(output_bgr.dtype, np.floating) and not bool(np.all(np.isfinite(output_bgr))):
            raise _WorkerFailure(
                "invalid_response",
                "LtxRestorer output contains non-finite values (NaN or Inf)",
                exit_code=6,
            )
        if output_bgr.dtype != np.uint8:
            raise _WorkerFailure(
                "invalid_response",
                f"LtxRestorer output dtype {output_bgr.dtype} != uint8",
                exit_code=6,
            )
        if tuple(output_bgr.shape) != expected_shape:
            raise _WorkerFailure(
                "invalid_response",
                f"LtxRestorer output shape {tuple(output_bgr.shape)} != expected {expected_shape}",
                exit_code=6,
            )
        if not bool(np.all(np.isfinite(output_bgr))):
            raise _WorkerFailure(
                "invalid_response",
                "LtxRestorer output contains non-finite values",
                exit_code=6,
            )

        if output_color_order == "RGB":
            output_final = np.ascontiguousarray(output_bgr[..., ::-1])
        else:
            output_final = np.ascontiguousarray(output_bgr)

        out_bytes = output_final.tobytes()
        if len(out_bytes) > max_tensor_bytes:
            raise _WorkerFailure(
                "invalid_response",
                f"Serialized output exceeds max_tensor_bytes ({len(out_bytes)} > {max_tensor_bytes})",
                exit_code=6,
            )
        out_sha256 = hashlib.sha256(out_bytes).hexdigest()
        tmp_out = output_path.with_name(f"{output_path.name}.tmp")
        try:
            tmp_out.write_bytes(out_bytes)
            os.replace(tmp_out, output_path)
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

        runtime["elapsed_seconds"] = round(time.monotonic() - started, 6)
        runtime["daemon_reused"] = reused_model
        runtime["model_load_seconds"] = round(model_load_seconds, 6)
        runtime["inference_seconds"] = round(inference_seconds, 6)
        _write_json_atomic(
            result_path,
            {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "ok": True,
                "error_code": None,
                "error_message": None,
                "output": {
                    "file": output_file,
                    "shape": list(expected_shape),
                    "dtype": "uint8",
                    "color_order": output_color_order,
                    "byte_length": len(out_bytes),
                    "sha256": out_sha256,
                },
                "runtime": runtime,
            },
        )
        return 0
    except _WorkerFailure as exc:
        runtime["elapsed_seconds"] = round(time.monotonic() - started, 6)
        _write_error_result(result_path, request_id, exc.code, exc.message, runtime)
        sys.stderr.write(f"[{exc.code}] {exc.message}\n")
        return exc.exit_code
    except Exception as exc:
        runtime["elapsed_seconds"] = round(time.monotonic() - started, 6)
        _write_error_result(result_path, request_id, "inference_failed", f"{type(exc).__name__}: {exc}", runtime)
        sys.stderr.write(f"[inference_failed] {type(exc).__name__}: {exc}\n")
        return 5


def _run_daemon() -> int:
    proto_fd = os.dup(1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    state: dict[str, Any] = {}
    shutdown_received = False

    def emit(payload: dict[str, Any]) -> None:
        proto_out.write(json.dumps(payload) + "\n")
        proto_out.flush()

    try:
        while True:
            line = sys.stdin.readline(16 * 1024 + 1)
            if not line:
                break
            if len(line) > 16 * 1024:
                while line and not line.endswith("\n"):
                    line = sys.stdin.readline(16 * 1024 + 1)
                emit({"ok": False, "error": "command_too_large"})
                continue
            try:
                command = json.loads(line)
            except json.JSONDecodeError:
                emit({"ok": False, "error": "invalid_json"})
                continue
            if not isinstance(command, dict):
                emit({"ok": False, "error": "invalid_command"})
                continue
            operation = command.get("op")
            if operation == "shutdown":
                shutdown_received = True
                break
            request_path = command.get("request_path")
            inline_request = command.get("request")
            if operation == "detect" and isinstance(inline_request, dict):
                with contextlib.redirect_stdout(sys.stderr):
                    exit_code, result = _run_detect_rpc(
                        inline_request,
                        work_dir=Path.cwd(),
                        daemon_state=state,
                    )
                emit({"op": "detect", "ok": exit_code == 0, "exit_code": exit_code, "result": result})
                continue
            if operation not in {"restore", "detect"} or not isinstance(request_path, str) or not request_path:
                emit({"ok": False, "error": "invalid_command"})
                continue
            with contextlib.redirect_stdout(sys.stderr):
                exit_code = _run_request(Path(request_path), daemon_state=state)
            emit({"op": operation, "ok": exit_code == 0, "exit_code": exit_code})
    finally:
        state.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    if shutdown_received:
        try:
            emit({"op": "shutdown", "ok": True})
        except (BrokenPipeError, OSError):
            pass
    try:
        proto_out.close()
    except (BrokenPipeError, OSError):
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Nirmal LTX restoration worker")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", help="Path to bounded request JSON manifest")
    mode.add_argument(
        "--check-runtime",
        action="store_true",
        help="Import and validate the configured LTX runtime without loading model weights",
    )
    mode.add_argument("--daemon", action="store_true", help="Serve sequential line-delimited restore commands")
    args = parser.parse_args(argv)
    if args.check_runtime:
        try:
            _import_runtime()
        except _WorkerFailure as exc:
            sys.stderr.write(f"[{exc.code}] {exc.message}\n")
            return exc.exit_code
        except Exception as exc:
            sys.stderr.write(f"[runtime_unavailable] {type(exc).__name__}: {exc}\n")
            return 3
        sys.stdout.write("NIRMAL_LTX_RUNTIME_READY\n")
        sys.stdout.flush()
        return 0
    if args.daemon:
        return _run_daemon()
    return _run_request(Path(args.request))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
