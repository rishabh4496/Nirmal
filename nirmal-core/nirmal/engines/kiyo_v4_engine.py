"""Native, standalone Kiyo v4 BasicVSR++ restoration worker.

This module intentionally imports no ML packages at import time. The network
definition below is constructed only when a worker executes a restore request,
and mirrors the upstream Kukkiri BasicVSR++ module layout so the pinned v4
checkpoint loads with ``strict=True``.
"""

from __future__ import annotations

import gc
import hashlib
import math
import multiprocessing
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

_MODEL_ID = "kiyo-v4"
_RESTORER_NAME = "restorer.safetensors"


class KiyoV4Error(RuntimeError):
    """Raised when verified Kiyo v4 weights or inference are unavailable."""


@dataclass(frozen=True)
class KiyoV4Availability:
    available: bool
    weights_path: str | None = None
    code: str | None = None
    reason: str | None = None
    sha256: str | None = None

    def __bool__(self) -> bool:
        return self.available


def _restorer_artifact() -> Any:
    """Read the authoritative restorer byte pin from Nirmal's registry."""
    from nirmal.api.registry import BY_ID

    spec = BY_ID.get(_MODEL_ID)
    if spec is None:
        raise KiyoV4Error("The kiyo-v4 model is missing from nirmal.api.registry.")
    artifact = next((item for item in spec.artifacts if item.name == _RESTORER_NAME), None)
    if artifact is None or artifact.expected_bytes is None or not artifact.sha256:
        raise KiyoV4Error("The kiyo-v4 restorer artifact has no complete registry byte pin.")
    digest = str(artifact.sha256).lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise KiyoV4Error("The kiyo-v4 restorer registry SHA-256 pin is invalid.")
    return artifact


def _root_candidates(roots: Any) -> list[Path]:
    if roots is None:
        return []
    if isinstance(roots, (str, Path)):
        values: Iterable[Any] = (roots,)
    elif isinstance(roots, Mapping):
        values = roots.values()
    else:
        try:
            values = iter(roots)
        except TypeError:
            values = (roots,)

    out: list[Path] = []
    for value in values:
        if value is None:
            continue
        try:
            out.append(Path(value).expanduser())
        except (TypeError, ValueError):
            continue
    return out


def kiyo_v4_weights_path(roots: Any) -> Path | None:
    """Resolve ``v4/restorer.safetensors`` under one or more configured roots.

    A root may be the restoration root, the ``v4`` directory itself, or the
    checkpoint file. Existing candidates are preferred; when none exists the
    first deterministic candidate is returned for useful availability errors.
    """
    artifact = _restorer_artifact()
    relative = Path(*str(artifact.relative_path).split("/"))
    from nirmal.api.registry import restoration_artifact_candidates

    candidates: list[Path] = []
    for root in _root_candidates(roots):
        if root.name.casefold() == _RESTORER_NAME.casefold():
            candidates.append(root)
        elif root.name.casefold() == "v4":
            candidates.append(root / _RESTORER_NAME)
        else:
            candidates.extend(restoration_artifact_candidates(root, str(relative)))
    return next((path for path in candidates if path.is_file()), candidates[0] if candidates else None)


_WEIGHTS_VERIFY_LOCK = threading.Lock()
_WEIGHTS_VERIFY_CACHE: dict[tuple[str, int, int, int, str], tuple[int, str]] = {}


def _verify_weights(path: Path) -> tuple[int, str]:
    artifact = _restorer_artifact()
    try:
        if path.is_symlink() or not path.is_file():
            raise KiyoV4Error(f"Kiyo v4 restorer weights are missing or symlinked: {path}")
        st = path.stat()
        size = int(st.st_size)
        expected_size = int(artifact.expected_bytes)
        if size != expected_size:
            raise KiyoV4Error(
                f"Kiyo v4 restorer byte-size mismatch ({size} != {expected_size})."
            )
        expected = str(artifact.sha256).lower()
        cache_key = (str(path.resolve()), int(st.st_mtime_ns), size, expected_size, expected)
        with _WEIGHTS_VERIFY_LOCK:
            cached = _WEIGHTS_VERIFY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
        observed = hasher.hexdigest()
        if observed != expected:
            raise KiyoV4Error("Kiyo v4 restorer SHA-256 mismatch; refusing to load weights.")
        result = (size, observed)
        with _WEIGHTS_VERIFY_LOCK:
            _WEIGHTS_VERIFY_CACHE[cache_key] = result
        return result
    except OSError as exc:
        raise KiyoV4Error(f"Unable to verify Kiyo v4 restorer weights: {exc}") from exc


def check_kiyo_v4_availability(weights_root: Any) -> KiyoV4Availability:
    """Check the local v4 artifact against the registry without loading it."""
    try:
        path = kiyo_v4_weights_path(weights_root)
        if path is None:
            return KiyoV4Availability(False, code="weights_unavailable", reason="No weights root is configured.")
        _, digest = _verify_weights(path)
        return KiyoV4Availability(True, str(path.resolve()), sha256=digest)
    except KiyoV4Error as exc:
        return KiyoV4Availability(False, code="weights_unavailable", reason=str(exc))


def _build_basicvsrpp_class(torch: Any) -> type:
    """Build the exact Kukkiri BasicVSR++ module graph using lazy imports."""
    from torchvision.ops import deform_conv2d

    nn = torch.nn
    functional = torch.nn.functional

    def flow_warp(x: Any, flow: Any, interpolation: str = "bilinear", padding_mode: str = "zeros", align_corners: bool = True) -> Any:
        if x.size()[-2:] != flow.size()[1:3]:
            raise ValueError(f"spatial sizes of input {x.size()[-2:]} and flow {flow.size()[1:3]} differ")
        _, _, h, w = x.size()
        grid_y, grid_x = torch.meshgrid(
            torch.arange(0, h, device=flow.device, dtype=x.dtype),
            torch.arange(0, w, device=flow.device, dtype=x.dtype),
            indexing="ij",
        )
        grid = torch.stack((grid_x, grid_y), 2)
        grid.requires_grad = False
        grid_flow = grid + flow
        gx = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
        gy = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
        grid_flow = torch.stack((gx, gy), dim=3).to(x)
        return functional.grid_sample(
            x, grid_flow, mode=interpolation, padding_mode=padding_mode, align_corners=align_corners
        )

    def default_init_weights(module: Any, scale: float = 1.0) -> None:
        for layer in module.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight, a=0, mode="fan_in", nonlinearity="leaky_relu")
                layer.weight.data *= scale
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

    class ResidualBlockNoBN(nn.Module):
        def __init__(self, mid_channels: int = 64, res_scale: float = 1.0) -> None:
            super().__init__()
            self.res_scale = res_scale
            self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
            self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
            self.relu = nn.ReLU(inplace=True)
            if res_scale == 1.0:
                for layer in (self.conv1, self.conv2):
                    default_init_weights(layer, 0.1)

        def forward(self, x: Any) -> Any:
            return x + self.conv2(self.relu(self.conv1(x))) * self.res_scale

    class ResidualBlocksWithInputConv(nn.Module):
        def __init__(self, in_channels: int, out_channels: int = 64, num_blocks: int = 30) -> None:
            super().__init__()
            self.main = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True),
                nn.LeakyReLU(negative_slope=0.1, inplace=True),
                nn.Sequential(*[ResidualBlockNoBN(mid_channels=out_channels) for _ in range(num_blocks)]),
            )

        def forward(self, feat: Any) -> Any:
            return self.main(feat)

    class PixelShufflePack(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, scale_factor: int, upsample_kernel: int) -> None:
            super().__init__()
            self.scale_factor = scale_factor
            self.upsample_conv = nn.Conv2d(
                in_channels, out_channels * scale_factor * scale_factor, upsample_kernel,
                padding=(upsample_kernel - 1) // 2,
            )
            default_init_weights(self, 1)

        def forward(self, x: Any) -> Any:
            return functional.pixel_shuffle(self.upsample_conv(x), self.scale_factor)

    class ConvAct(nn.Module):
        def __init__(self, cin: int, cout: int, kernel: int, act: bool) -> None:
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, kernel, 1, kernel // 2)
            self.activate = nn.ReLU(inplace=True) if act else nn.Identity()

        def forward(self, x: Any) -> Any:
            return self.activate(self.conv(x))

    class SPyNetBasicModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.basic_module = nn.Sequential(
                ConvAct(8, 32, 7, True), ConvAct(32, 64, 7, True), ConvAct(64, 32, 7, True),
                ConvAct(32, 16, 7, True), ConvAct(16, 2, 7, False),
            )

        def forward(self, x: Any) -> Any:
            return self.basic_module(x)

    class SPyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.basic_module = nn.ModuleList([SPyNetBasicModule() for _ in range(6)])
            self.register_buffer("mean", torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def compute_flow(self, ref: Any, supp: Any) -> Any:
            n, _, h, w = ref.size()
            ref = [(ref - self.mean) / self.std]
            supp = [(supp - self.mean) / self.std]
            for _ in range(5):
                ref.append(functional.avg_pool2d(ref[-1], kernel_size=2, stride=2, count_include_pad=False))
                supp.append(functional.avg_pool2d(supp[-1], kernel_size=2, stride=2, count_include_pad=False))
            ref, supp = ref[::-1], supp[::-1]
            flow = ref[0].new_zeros(n, 2, h // 32, w // 32)
            for level in range(len(ref)):
                flow_up = flow if level == 0 else functional.interpolate(
                    flow, scale_factor=2, mode="bilinear", align_corners=True
                ) * 2.0
                warped = flow_warp(supp[level], flow_up.permute(0, 2, 3, 1), padding_mode="border")
                flow = flow_up + self.basic_module[level](torch.cat([ref[level], warped, flow_up], 1))
            return flow

        def forward(self, ref: Any, supp: Any) -> Any:
            h, w = ref.shape[2:4]
            w_up = w if (w % 32) == 0 else 32 * (w // 32 + 1)
            h_up = h if (h % 32) == 0 else 32 * (h // 32 + 1)
            ref = functional.interpolate(ref, size=(h_up, w_up), mode="bilinear", align_corners=False)
            supp = functional.interpolate(supp, size=(h_up, w_up), mode="bilinear", align_corners=False)
            flow = functional.interpolate(self.compute_flow(ref, supp), size=(h, w), mode="bilinear", align_corners=False)
            flow[:, 0, :, :] *= float(w) / float(w_up)
            flow[:, 1, :, :] *= float(h) / float(h_up)
            return flow

    class ModulatedDeformConv2d(nn.Module):
        def __init__(
            self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1,
            padding: int = 0, dilation: int = 1, groups: int = 1, deform_groups: int = 1,
            bias: bool = True,
        ) -> None:
            super().__init__()
            kernel = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
            self.in_channels, self.out_channels, self.kernel_size = in_channels, out_channels, kernel
            self.stride = (stride, stride) if isinstance(stride, int) else tuple(stride)
            self.padding = (padding, padding) if isinstance(padding, int) else tuple(padding)
            self.dilation = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
            self.groups, self.deform_groups = groups, deform_groups
            self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *kernel))
            self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
            stdv = 1.0 / math.sqrt(in_channels // groups * kernel[0] * kernel[1])
            nn.init.uniform_(self.weight, -stdv, stdv)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

        def deform_conv(self, x: Any, offset: Any, mask: Any) -> Any:
            return deform_conv2d(
                x, offset, self.weight, self.bias, self.stride, self.padding, self.dilation, mask=mask
            )

    class SecondOrderDeformableAlignment(ModulatedDeformConv2d):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.max_residue_magnitude = kwargs.pop("max_residue_magnitude", 10)
            super().__init__(*args, **kwargs)
            self.conv_offset = nn.Sequential(
                nn.Conv2d(3 * self.out_channels + 4, self.out_channels, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.1, inplace=True),
                nn.Conv2d(self.out_channels, self.out_channels, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.1, inplace=True),
                nn.Conv2d(self.out_channels, self.out_channels, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.1, inplace=True),
                nn.Conv2d(self.out_channels, 27 * self.deform_groups, 3, 1, 1),
            )
            nn.init.constant_(self.conv_offset[-1].weight, 0)
            nn.init.constant_(self.conv_offset[-1].bias, 0)

        def forward(self, x: Any, extra_feat: Any, flow_1: Any, flow_2: Any) -> Any:
            out = self.conv_offset(torch.cat([extra_feat, flow_1, flow_2], dim=1))
            o1, o2, mask = torch.chunk(out, 3, dim=1)
            offset = self.max_residue_magnitude * torch.tanh(torch.cat((o1, o2), dim=1))
            offset_1, offset_2 = torch.chunk(offset, 2, dim=1)
            offset_1 = offset_1 + flow_1.flip(1).repeat(1, offset_1.size(1) // 2, 1, 1)
            offset_2 = offset_2 + flow_2.flip(1).repeat(1, offset_2.size(1) // 2, 1, 1)
            offset = torch.cat([offset_1, offset_2], dim=1)
            return self.deform_conv(x, offset, torch.sigmoid(mask))

    class BasicVSRPlusPlusNet(nn.Module):
        def __init__(
            self, mid_channels: int = 64, num_blocks: int = 7, max_residue_magnitude: float = 10,
            is_low_res_input: bool = True,
        ) -> None:
            super().__init__()
            self.mid_channels = mid_channels
            self.is_low_res_input = is_low_res_input
            self.spynet = SPyNet()
            if is_low_res_input:
                self.feat_extract = ResidualBlocksWithInputConv(3, mid_channels, 5)
            else:
                self.feat_extract = nn.Sequential(
                    nn.Conv2d(3, mid_channels, 3, 2, 1), nn.LeakyReLU(negative_slope=0.1, inplace=True),
                    nn.Conv2d(mid_channels, mid_channels, 3, 2, 1), nn.LeakyReLU(negative_slope=0.1, inplace=True),
                    ResidualBlocksWithInputConv(mid_channels, mid_channels, 5),
                )
            self.deform_align = nn.ModuleDict()
            self.backbone = nn.ModuleDict()
            for i, module_name in enumerate(("backward_1", "forward_1", "backward_2", "forward_2")):
                self.deform_align[module_name] = SecondOrderDeformableAlignment(
                    2 * mid_channels, mid_channels, 3, padding=1, deform_groups=16,
                    max_residue_magnitude=max_residue_magnitude,
                )
                self.backbone[module_name] = ResidualBlocksWithInputConv(
                    (2 + i) * mid_channels, mid_channels, num_blocks
                )
            self.reconstruction = ResidualBlocksWithInputConv(5 * mid_channels, mid_channels, 5)
            self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, upsample_kernel=3)
            self.upsample2 = PixelShufflePack(mid_channels, 64, 2, upsample_kernel=3)
            self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
            self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
            self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        def compute_flow(self, lqs: Any) -> tuple[Any, Any]:
            n, t, c, h, w = lqs.size()
            lqs_1 = lqs[:, :-1].reshape(-1, c, h, w)
            lqs_2 = lqs[:, 1:].reshape(-1, c, h, w)
            flows_backward = self.spynet(lqs_1, lqs_2).view(n, t - 1, 2, h, w)
            flows_forward = self.spynet(lqs_2, lqs_1).view(n, t - 1, 2, h, w)
            return flows_forward, flows_backward

        def propagate(self, feats: dict[str, Any], flows: Any, module_name: str) -> dict[str, Any]:
            n, t, _, h, w = flows.size()
            frame_idx = list(range(0, t + 1))
            flow_idx = list(range(-1, t))
            mapping_idx = list(range(0, len(feats["spatial"])))
            mapping_idx += mapping_idx[::-1]
            if "backward" in module_name:
                frame_idx = frame_idx[::-1]
                flow_idx = frame_idx
            feat_prop = flows.new_zeros(n, self.mid_channels, h, w)
            for i, idx in enumerate(frame_idx):
                feat_current = feats["spatial"][mapping_idx[idx]]
                if i > 0:
                    flow_n1 = flows[:, flow_idx[i]]
                    cond_n1 = flow_warp(feat_prop, flow_n1.permute(0, 2, 3, 1))
                    feat_n2 = torch.zeros_like(feat_prop)
                    flow_n2 = torch.zeros_like(flow_n1)
                    cond_n2 = torch.zeros_like(cond_n1)
                    if i > 1:
                        feat_n2 = feats[module_name][-2]
                        flow_n2 = flow_n1 + flow_warp(
                            flows[:, flow_idx[i - 1]], flow_n1.permute(0, 2, 3, 1)
                        )
                        cond_n2 = flow_warp(feat_n2, flow_n2.permute(0, 2, 3, 1))
                    cond = torch.cat([cond_n1, feat_current, cond_n2], dim=1)
                    feat_prop = torch.cat([feat_prop, feat_n2], dim=1)
                    feat_prop = self.deform_align[module_name](feat_prop, cond, flow_n1, flow_n2)
                feat = [feat_current] + [feats[key][idx] for key in feats if key not in ("spatial", module_name)] + [feat_prop]
                feat_prop = feat_prop + self.backbone[module_name](torch.cat(feat, dim=1))
                feats[module_name].append(feat_prop)
            if "backward" in module_name:
                feats[module_name] = feats[module_name][::-1]
            return feats

        def upsample(self, lqs: Any, feats: dict[str, Any]) -> Any:
            outputs = []
            mapping_idx = list(range(0, len(feats["spatial"])))
            mapping_idx += mapping_idx[::-1]
            for i in range(0, lqs.size(1)):
                hr = [feats[key].pop(0) for key in feats if key != "spatial"]
                hr.insert(0, feats["spatial"][mapping_idx[i]])
                hr = self.reconstruction(torch.cat(hr, dim=1))
                hr = self.lrelu(self.upsample1(hr))
                hr = self.lrelu(self.upsample2(hr))
                hr = self.lrelu(self.conv_hr(hr))
                hr = self.conv_last(hr)
                hr = hr + (self.img_upsample(lqs[:, i]) if self.is_low_res_input else lqs[:, i])
                outputs.append(hr)
            return torch.stack(outputs, dim=1)

        def forward(self, lqs: Any) -> Any:
            n, t, c, h, w = lqs.size()
            if self.is_low_res_input:
                lqs_downsample = lqs.clone()
            else:
                lqs_downsample = functional.interpolate(
                    lqs.view(-1, c, h, w), scale_factor=0.25, mode="bicubic"
                ).view(n, t, c, h // 4, w // 4)
            feats_ = self.feat_extract(lqs.view(-1, c, h, w))
            fh, fw = feats_.shape[2:]
            feats_ = feats_.view(n, t, -1, fh, fw)
            feats: dict[str, Any] = {"spatial": [feats_[:, i] for i in range(0, t)]}
            if lqs_downsample.size(3) < 64 or lqs_downsample.size(4) < 64:
                raise ValueError("BasicVSR++ flow input must be at least 64x64 pixels")
            flows_forward, flows_backward = self.compute_flow(lqs_downsample)
            for iteration in (1, 2):
                for direction in ("backward", "forward"):
                    module_name = f"{direction}_{iteration}"
                    feats[module_name] = []
                    feats = self.propagate(
                        feats, flows_backward if direction == "backward" else flows_forward, module_name
                    )
            return self.upsample(lqs, feats)

    return BasicVSRPlusPlusNet


class BasicVSRPlusPlusNet:
    """Lazy factory for the exact BasicVSR++ module graph."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        import torch

        return _build_basicvsrpp_class(torch)(*args, **kwargs)


def _stack_from_input(np: Any, value: Any, shape: Any, dtype: str | None, label: str) -> Any:
    if isinstance(value, np.ndarray):
        arr = value
        if arr.dtype != np.uint8:
            raise ValueError(f"{label} dtype must be uint8, got {arr.dtype}")
        if shape is not None and tuple(int(d) for d in shape) != tuple(arr.shape):
            raise ValueError(f"{label} shape does not match the provided array")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        if shape is None:
            raise ValueError(f"{label}_shape is required when {label} is bytes")
        if dtype not in (None, "uint8"):
            raise ValueError(f"{label} dtype must be uint8, got {dtype!r}")
        dims = tuple(int(d) for d in shape)
        if len(dims) != 4 or any(d <= 0 for d in dims) or dims[3] != 3:
            raise ValueError(f"{label} shape must be [N, H, W, 3]")
        raw = bytes(value)
        expected = math.prod(dims)
        if len(raw) != expected:
            raise ValueError(f"{label} byte length {len(raw)} does not match shape ({expected})")
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(dims)
    else:
        raise ValueError(f"{label} must be a numpy array or bytes-like object")
    if arr.ndim != 4 or arr.shape[-1] != 3 or any(int(d) <= 0 for d in arr.shape):
        raise ValueError(f"{label} shape must be [N, H, W, 3]")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _infer_num_blocks(state: Mapping[str, Any]) -> int:
    indexes: list[int] = []
    for key in state:
        parts = key.split(".")
        if (
            len(parts) > 5 and parts[:4] == ["backbone", "backward_1", "main", "2"]
            and parts[-2:] == ["conv1", "weight"]
        ):
            try:
                indexes.append(int(parts[4]))
            except ValueError:
                continue
    return max(indexes) + 1 if indexes else 7


def _normalize_checkpoint_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """Strip Kukkiri's known training wrapper and non-inference parameters."""
    normalized: dict[str, Any] = {}
    for raw_key, value in state.items():
        key = str(raw_key)
        if key.startswith("generator."):
            key = key.removeprefix("generator.")
        if key.startswith("data_preprocessor") or key == "step_counter":
            continue
        if key in normalized:
            raise KiyoV4Error(f"Kiyo v4 checkpoint wrapper normalization collides at {key!r}.")
        normalized[key] = value
    return normalized


def _chunk_plan(
    frame_count: int,
    height: int,
    width: int,
    device: str,
    total_vram_bytes: int | None,
    gpu_memory_cap_percent: int | None = None,
    vram_cap_bytes: int | None = None,
    low_memory: bool = False,
) -> tuple[int, int]:
    if gpu_memory_cap_percent is not None and (
        type(gpu_memory_cap_percent) is not int or not 1 <= gpu_memory_cap_percent <= 100
    ):
        raise ValueError("gpu_memory_cap_percent must be an integer between 1 and 100")
    if vram_cap_bytes is not None and (type(vram_cap_bytes) is not int or vram_cap_bytes <= 0):
        raise ValueError("vram_cap_bytes must be a positive integer")

    effective_vram_bytes = total_vram_bytes
    if gpu_memory_cap_percent is not None and total_vram_bytes is not None:
        percent_cap = int(total_vram_bytes * (gpu_memory_cap_percent / 100.0))
        effective_vram_bytes = min(effective_vram_bytes, percent_cap)
    if vram_cap_bytes is not None:
        effective_vram_bytes = (
            min(effective_vram_bytes, vram_cap_bytes)
            if effective_vram_bytes is not None
            else vram_cap_bytes
        )

    if (height, width) != (256, 256):
        # Preserve the legacy planner for direct callers; Kiyo inference uses the fixed canvas below.
        area = height * width
        if area <= 256 * 256:
            chunk = 16
        elif area <= 384 * 384:
            chunk = 8
        elif area <= 512 * 512:
            chunk = 4
        elif area <= 768 * 768:
            chunk = 2
        else:
            chunk = 1
        if device.startswith("cuda") and effective_vram_bytes is not None and effective_vram_bytes < 8 * 1024**3:
            if area > 256 * 256:
                chunk = max(1, chunk // 2)
        elif device == "cpu":
            chunk = min(chunk, 8)
        overlap = min(4, max(1, chunk // 4)) if frame_count > chunk and chunk > 1 else 0
        return chunk, overlap

    six_gib = 6 * 1024**3
    eight_gib = 8 * 1024**3
    if effective_vram_bytes is not None and effective_vram_bytes < six_gib:
        chunk = max(1, 48 * effective_vram_bytes // six_gib)
        target_overlap = min(8, chunk // 6)
    elif low_memory or device == "cpu" or (effective_vram_bytes is not None and effective_vram_bytes < eight_gib):
        chunk, target_overlap = 48, 8
    else:
        chunk, target_overlap = 96, 12
    overlap = min(target_overlap, chunk - 1) if frame_count > chunk and chunk > 1 else 0
    return chunk, overlap


def _resize_nchw(torch: Any, tensor: Any, size: tuple[int, int]) -> Any:
    """Smooth aspect-preserving resize: area for downscale, bilinear for upscale."""
    src_h, src_w = int(tensor.shape[-2]), int(tensor.shape[-1])
    dst_h, dst_w = int(size[0]), int(size[1])
    if (src_h, src_w) == (dst_h, dst_w):
        return tensor
    if dst_h < src_h or dst_w < src_w:
        return torch.nn.functional.interpolate(tensor, size=(dst_h, dst_w), mode="area")
    return torch.nn.functional.interpolate(
        tensor,
        size=(dst_h, dst_w),
        mode="bilinear",
        align_corners=False,
    )


def _fit_to_canvas(np: Any, torch: Any, frames: Any) -> tuple[Any, tuple[int, int, int, int, int, int]]:
    """Pad NHWC RGB frames to BasicVSR++ alignment without resampling source pixels."""
    _, src_h, src_w, _ = frames.shape
    stride = 64
    canvas_h = max(256, ((src_h + stride - 1) // stride) * stride)
    canvas_w = max(256, ((src_w + stride - 1) // stride) * stride)
    top = (canvas_h - src_h) // 2
    left = (canvas_w - src_w) // 2
    bottom = canvas_h - src_h - top
    right = canvas_w - src_w - left
    canvas = np.pad(
        np.ascontiguousarray(frames),
        ((0, 0), (top, bottom), (left, right), (0, 0)),
        mode="edge",
    )
    return np.ascontiguousarray(canvas), (src_h, src_w, top, left, canvas_h, canvas_w)


def _unfit_from_canvas(torch: Any, frames: Any, geometry: tuple[int, int, int, int, int, int]) -> Any:
    src_h, src_w, top, left, _canvas_h, _canvas_w = geometry
    return frames[..., top : top + src_h, left : left + src_w].clamp(0.0, 1.0)


def _tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    step = max(1, tile_size - overlap)
    starts = list(range(0, length - tile_size + 1, step))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def _infer_tiled(torch: Any, model: Any, tensor: Any, tile_size: int) -> Any:
    """Infer aligned overlapping spatial tiles and blend overlaps on device."""
    height, width = int(tensor.shape[-2]), int(tensor.shape[-1])
    overlap = min(64, tile_size // 4)
    y_starts = _tile_starts(height, tile_size, overlap)
    x_starts = _tile_starts(width, tile_size, overlap)
    if len(y_starts) == len(x_starts) == 1:
        raise ValueError("spatial dimensions are too small for a tiled OOM retry")
    accum = torch.zeros_like(tensor)
    weight_sum = torch.zeros((1, 1, 1, height, width), device=tensor.device, dtype=tensor.dtype)

    def axis_weights(starts: list[int], index: int, extent: int) -> Any:
        values = torch.ones(extent, device=tensor.device, dtype=tensor.dtype)
        if index > 0:
            previous_end = starts[index - 1] + tile_size
            shared = max(0, min(extent, previous_end - starts[index]))
            if shared:
                values[:shared] = torch.linspace(0.0, 1.0, shared + 2, device=tensor.device, dtype=tensor.dtype)[1:-1]
        if index + 1 < len(starts):
            shared = max(0, min(extent, starts[index] + tile_size - starts[index + 1]))
            if shared:
                values[-shared:] = torch.linspace(1.0, 0.0, shared + 2, device=tensor.device, dtype=tensor.dtype)[1:-1]
        return values

    for yi, y0 in enumerate(y_starts):
        y1 = min(height, y0 + tile_size)
        wy = axis_weights(y_starts, yi, y1 - y0)
        for xi, x0 in enumerate(x_starts):
            x1 = min(width, x0 + tile_size)
            wx = axis_weights(x_starts, xi, x1 - x0)
            predicted = model(tensor[..., y0:y1, x0:x1])
            weight = (wy[:, None] * wx[None, :]).view(1, 1, 1, y1 - y0, x1 - x0)
            accum[..., y0:y1, x0:x1] += predicted * weight
            weight_sum[..., y0:y1, x0:x1] += weight
    return accum / weight_sum.clamp_min(1e-6)


def _infer_with_cuda_oom_tiles(torch: Any, model: Any, tensor: Any) -> Any:
    try:
        return model(tensor)
    except Exception as first_error:
        oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", ())
        is_oom = isinstance(first_error, oom_type) or "out of memory" in str(first_error).casefold()
        if tensor.device.type != "cuda" or not is_oom:
            raise
        torch.cuda.empty_cache()
        height, width = int(tensor.shape[-2]), int(tensor.shape[-1])
        last_error: Exception = first_error
        for tile_size in (512, 256):
            if height <= tile_size and width <= tile_size:
                continue
            try:
                return _infer_tiled(torch, model, tensor, tile_size)
            except Exception as exc:
                is_oom = isinstance(exc, oom_type) or "out of memory" in str(exc).casefold()
                if not is_oom:
                    raise
                last_error = exc
                torch.cuda.empty_cache()
        raise last_error


def _overlap_ramp(np: Any, count: int, *, entering: bool) -> Any:
    if count <= 1:
        return np.array([0.5], dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, count, dtype=np.float32))
    return ramp if entering else ramp[::-1].copy()


def _blend_restored_chunk(np: Any, source: Any, restored: Any, strength: float) -> Any:
    weight = min(1.0, max(0.0, float(strength)))
    return np.clip(source + (restored - source) * weight, 0.0, 255.0)


class KiyoV4WorkerClient:
    """In-process BasicVSR++ worker compatible with ``restore_manifest``."""

    def __init__(
        self,
        weights_root: Any = None,
        *,
        weights_path: str | Path | None = None,
        device: str = "cuda",
        model_config: Mapping[str, Any] | None = None,
        chunk_frames: int | None = None,
        overlap_frames: int | None = None,
        keep_loaded: bool = False,
    ) -> None:
        self.weights_root = weights_root
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.device = str(device)
        self.model_config = dict(model_config or {})
        self.chunk_frames = chunk_frames
        self.overlap_frames = overlap_frames
        self.keep_loaded = bool(keep_loaded)
        self._model_lock = threading.Lock()
        self._cached_model: Any = None
        self._cached_model_key: tuple[str, int, str, str, str, tuple[tuple[str, str], ...]] | None = None
        from nirmal.engines.ltx_protocol import LtxBounds
        from types import SimpleNamespace

        self.config = SimpleNamespace(bounds=LtxBounds())

    def __enter__(self) -> KiyoV4WorkerClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def release(self) -> None:
        """Explicitly release any cached BasicVSR++ model and GPU allocations."""
        with self._model_lock:
            model = self._cached_model
            self._cached_model = None
            self._cached_model_key = None
        if model is not None:
            del model
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    def unload(self) -> None:
        """Release the resident model and its cached CUDA allocations."""
        self.release()

    def close(self) -> None:
        """Close the client and release any model kept resident between calls."""
        self.release()

    def check_availability(self, *, adapter_path: str | Path | None = None) -> KiyoV4Availability:
        if adapter_path is not None:
            return KiyoV4Availability(
                False,
                str(self.weights_path) if self.weights_path is not None else None,
                "invalid_request",
                "Kiyo v4 does not accept LoRA adapter paths.",
            )
        if self.weights_path is not None:
            try:
                _, digest = _verify_weights(self.weights_path)
                return KiyoV4Availability(True, str(self.weights_path.resolve()), sha256=digest)
            except KiyoV4Error as exc:
                return KiyoV4Availability(False, str(self.weights_path), "weights_unavailable", str(exc))
        return check_kiyo_v4_availability(self.weights_root)

    def restore(
        self,
        crops: Any,
        *,
        crops_shape: tuple[int, int, int, int] | None = None,
        crops_dtype: str | None = None,
        input_color_order: str = "RGB",
        lead: Any = None,
        lead_shape: tuple[int, int, int, int] | None = None,
        lead_dtype: str | None = None,
        lead_color_order: str | None = None,
        output_color_order: str = "RGB",
        strength: float = 1.0,
        adapter_path: str | Path | None = None,
        resident_blocks: int | None = None,
        map_blocks: bool = False,
        low_memory: bool = False,
        timeout_seconds: float | None = None,
        cancel_event: Any = None,
        request_id: str | None = None,
        gpu_memory_cap_percent: int | None = None,
        enforce_process_memory_fraction: bool = False,
        vram_cap_bytes: int | None = None,
        roi_masks: Any = None,
        **_: Any,
    ) -> Any:
        del resident_blocks, map_blocks, lead, lead_shape, lead_dtype, lead_color_order
        from nirmal.engines.ltx_worker import LtxRestorationResult, LtxWorkerError, LtxWorkerErrorCode

        started = time.monotonic()
        req_id = request_id or uuid.uuid4().hex
        owns_model = True
        release_cached_after = False
        try:
            if adapter_path is not None:
                raise ValueError("Kiyo v4 does not accept LoRA adapter paths")
            if input_color_order not in ("RGB", "BGR") or output_color_order not in ("RGB", "BGR"):
                raise ValueError("Color order must be RGB or BGR")
            if not math.isfinite(float(strength)):
                raise ValueError("strength must be finite")
            if gpu_memory_cap_percent is not None and (
                type(gpu_memory_cap_percent) is not int or not 1 <= gpu_memory_cap_percent <= 100
            ):
                raise ValueError("gpu_memory_cap_percent must be an integer between 1 and 100")
            if timeout_seconds is not None and (not math.isfinite(float(timeout_seconds)) or timeout_seconds <= 0):
                raise ValueError("timeout_seconds must be finite and greater than zero")
            if cancel_event is not None and cancel_event.is_set():
                raise LtxWorkerError("Kiyo v4 restoration was cancelled before inference", code=LtxWorkerErrorCode.CANCELLED)
            np = __import__("numpy")
            crops_arr = _stack_from_input(np, crops, crops_shape, crops_dtype, "crops")
            path = self.weights_path or kiyo_v4_weights_path(self.weights_root)
            if path is None:
                raise KiyoV4Error("No Kiyo v4 weights root is configured.")
            weight_bytes, weight_sha256 = _verify_weights(path)

            import torch
            from safetensors.torch import load_file

            if type(enforce_process_memory_fraction) is not bool:
                raise ValueError("enforce_process_memory_fraction must be a bool")

            if self.device.startswith("cuda") and not torch.cuda.is_available():
                raise KiyoV4Error("CUDA was requested but is unavailable in this worker interpreter.")
            device = torch.device(self.device)
            in_worker_process = multiprocessing.parent_process() is not None
            if (
                device.type == "cuda"
                and gpu_memory_cap_percent is not None
                and (in_worker_process or enforce_process_memory_fraction)
            ):
                fraction = min(max(gpu_memory_cap_percent / 100.0, 0.1), 0.95)
                device_index = device.index
                if device_index is None:
                    device_index = int(torch.cuda.current_device())
                try:
                    torch.cuda.set_per_process_memory_fraction(fraction, device_index)
                except (AttributeError, RuntimeError) as exc:
                    raise KiyoV4Error(
                        "Could not enforce the configured per-process CUDA memory fraction."
                    ) from exc
            precision = torch.float16 if device.type == "cuda" else torch.float32
            config_key = tuple((str(k), repr(v)) for k, v in sorted(self.model_config.items()))
            model_key = (
                str(path.resolve()),
                int(weight_bytes),
                str(weight_sha256),
                str(device),
                str(precision),
                config_key,
            )
            with self._model_lock:
                cached = self._cached_model if self.keep_loaded and self._cached_model_key == model_key else None
            if cached is not None:
                model = cached
                model_cache_hit = True
                owns_model = False
            else:
                if self._cached_model is not None:
                    self.release()
                state = _normalize_checkpoint_state(load_file(str(path), device="cpu"))
                config = dict(self.model_config)
                config.setdefault("mid_channels", int(state["feat_extract.0.weight"].shape[0]))
                config.setdefault("num_blocks", _infer_num_blocks(state))
                config.setdefault("is_low_res_input", False)
                model = BasicVSRPlusPlusNet(**config)
                model.load_state_dict(state, strict=True)
                model = model.to(device=device, dtype=precision).eval()
                del state
                model_cache_hit = False
                if self.keep_loaded:
                    with self._model_lock:
                        self._cached_model = model
                        self._cached_model_key = model_key
                    owns_model = False

            # BasicVSR++ and SPyNet consume RGB; lead frames belong to LTX window context only.
            original = np.ascontiguousarray(
                crops_arr if input_color_order == "RGB" else crops_arr[..., ::-1],
                dtype=np.uint8,
            )
            _, src_h, src_w, _ = original.shape
            normalized_masks = None
            if roi_masks is not None:
                normalized_masks = np.asarray(roi_masks, dtype=np.float32)
                if normalized_masks.ndim == 4 and normalized_masks.shape[-1] == 1:
                    normalized_masks = normalized_masks[..., 0]
                if normalized_masks.shape != (len(original), src_h, src_w):
                    raise ValueError(
                        "roi_masks must match the input temporal crop shape "
                        f"({len(original)}, {src_h}, {src_w})"
                    )
                if not bool(np.isfinite(normalized_masks).all()):
                    raise ValueError("roi_masks must contain finite confidence values")
                normalized_masks = np.clip(normalized_masks, 0.0, 1.0)[..., None]
            model_rgb, canvas_geometry = _fit_to_canvas(np, torch, original)

            total_vram_bytes = None
            if device.type == "cuda":
                total_vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
            chunk_frames, overlap = _chunk_plan(
                len(model_rgb),
                int(model_rgb.shape[1]),
                int(model_rgb.shape[2]),
                str(device),
                total_vram_bytes,
                gpu_memory_cap_percent=gpu_memory_cap_percent,
                vram_cap_bytes=vram_cap_bytes,
                low_memory=low_memory,
            )
            if self.chunk_frames is not None:
                requested_chunk = max(1, min(96, int(self.chunk_frames)))
                if gpu_memory_cap_percent is not None or vram_cap_bytes is not None:
                    chunk_frames = min(requested_chunk, chunk_frames)
                else:
                    chunk_frames = requested_chunk
            if self.overlap_frames is not None:
                overlap = max(0, min(chunk_frames - 1, int(self.overlap_frames)))

            still_image_padded = len(model_rgb) == 1
            if still_image_padded:
                if cancel_event is not None and cancel_event.is_set():
                    raise LtxWorkerError("Kiyo v4 restoration was cancelled", code=LtxWorkerErrorCode.CANCELLED)
                if timeout_seconds is not None and time.monotonic() - started > timeout_seconds:
                    raise LtxWorkerError("Kiyo v4 restoration timed out", code=LtxWorkerErrorCode.TIMEOUT)
                # Pad single-frame stills symmetrically as [f, f, f] so BasicVSR++ has temporal alignment,
                # then keep only the center frame (index 1).
                clip = np.ascontiguousarray(np.repeat(model_rgb, 3, axis=0))
                tensor = torch.from_numpy(clip).to(device=device, dtype=precision)
                tensor = tensor.permute(0, 3, 1, 2).unsqueeze(0).div_(255.0).contiguous()
                with torch.inference_mode():
                    restored_tensor = _infer_with_cuda_oom_tiles(torch, model, tensor)
                expected_canvas = (int(model_rgb.shape[1]), int(model_rgb.shape[2]))
                if tuple(restored_tensor.shape) != (1, 3, 3, *expected_canvas):
                    raise KiyoV4Error(f"BasicVSR++ returned unexpected shape {tuple(restored_tensor.shape)}")
                center_frame = (
                    _unfit_from_canvas(torch, restored_tensor[0, 1:2].float().clamp(0.0, 1.0), canvas_geometry)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                    * 255.0
                )
                restored_rgb = _blend_restored_chunk(
                    np, original.astype(np.float32), center_frame, strength
                ).round().astype(np.uint8)
                del tensor, restored_tensor, center_frame, clip
            else:
                stride = max(1, chunk_frames - overlap)
                starts = [0]
                while starts[-1] + chunk_frames < len(model_rgb):
                    starts.append(starts[-1] + stride)

                accumulated = np.zeros(original.shape, dtype=np.float32)
                weights = np.zeros((len(original), 1, 1, 1), dtype=np.float32)
                for start in starts:
                    if cancel_event is not None and cancel_event.is_set():
                        raise LtxWorkerError("Kiyo v4 restoration was cancelled", code=LtxWorkerErrorCode.CANCELLED)
                    if timeout_seconds is not None and time.monotonic() - started > timeout_seconds:
                        raise LtxWorkerError("Kiyo v4 restoration timed out", code=LtxWorkerErrorCode.TIMEOUT)
                    end = min(len(model_rgb), start + chunk_frames)
                    chunk = np.ascontiguousarray(model_rgb[start:end])
                    tensor = torch.from_numpy(chunk).to(device=device, dtype=precision)
                    tensor = tensor.permute(0, 3, 1, 2).unsqueeze(0).div_(255.0).contiguous()
                    with torch.inference_mode():
                        restored_tensor = _infer_with_cuda_oom_tiles(torch, model, tensor)
                    expected_canvas = (int(model_rgb.shape[1]), int(model_rgb.shape[2]))
                    if tuple(restored_tensor.shape) != (1, end - start, 3, *expected_canvas):
                        raise KiyoV4Error(f"BasicVSR++ returned unexpected shape {tuple(restored_tensor.shape)}")
                    restored_chunk = (
                        _unfit_from_canvas(torch, restored_tensor[0].float().clamp(0.0, 1.0), canvas_geometry)
                        .permute(0, 2, 3, 1)
                        .cpu()
                        .numpy()
                        * 255.0
                    )
                    source_chunk = original[start:end].astype(np.float32)
                    restored_chunk = _blend_restored_chunk(np, source_chunk, restored_chunk, strength)
                    chunk_weights = np.ones((end - start,), dtype=np.float32)
                    if start > 0 and overlap > 0:
                        count = min(overlap, len(chunk_weights))
                        chunk_weights[:count] = _overlap_ramp(np, count, entering=True)
                    if end < len(model_rgb) and overlap > 0:
                        count = min(overlap, len(chunk_weights))
                        chunk_weights[-count:] = _overlap_ramp(np, count, entering=False)
                    accumulated[start:end] += restored_chunk * chunk_weights[:, None, None, None]
                    weights[start:end] += chunk_weights[:, None, None, None]
                    del tensor, restored_tensor, restored_chunk, source_chunk, chunk

                restored_rgb = np.clip(accumulated / np.maximum(weights, 1e-6), 0.0, 255.0).round().astype(np.uint8)
            if normalized_masks is not None:
                restored_rgb = np.clip(
                    original.astype(np.float32) * (1.0 - normalized_masks)
                    + restored_rgb.astype(np.float32) * normalized_masks,
                    0.0,
                    255.0,
                ).round().astype(np.uint8)
            if output_color_order == "BGR":
                restored_rgb = np.ascontiguousarray(restored_rgb[..., ::-1])
            output_bytes = restored_rgb.tobytes()
            runtime = {
                "engine": "kiyo-v4-basicvsrpp-native",
                "device": str(device),
                "precision": "float16" if precision == torch.float16 else "float32",
                "checkpoint_bytes": weight_bytes,
                "checkpoint_sha256": weight_sha256,
                "input_color_order": input_color_order,
                "output_color_order": output_color_order,
                "chunk_frames": chunk_frames,
                "overlap_frames": overlap,
                "model_cache_hit": model_cache_hit,
                "still_image_padded": still_image_padded,
                "elapsed_seconds": round(time.monotonic() - started, 6),
            }
            return LtxRestorationResult(
                request_id=req_id,
                data=output_bytes,
                shape=tuple(int(dim) for dim in restored_rgb.shape),
                dtype="uint8",
                color_order=output_color_order,
                sha256=hashlib.sha256(output_bytes).hexdigest(),
                runtime=runtime,
            )
        except LtxWorkerError:
            raise
        except KiyoV4Error as exc:
            raise LtxWorkerError(str(exc), code=LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE) from exc
        except ValueError as exc:
            raise LtxWorkerError(str(exc), code=LtxWorkerErrorCode.INVALID_REQUEST) from exc
        except Exception as exc:
            if "out of memory" in str(exc).lower() and not owns_model:
                release_cached_after = True
            raise LtxWorkerError(
                f"Kiyo v4 restoration failed ({type(exc).__name__}): {exc}",
                code=LtxWorkerErrorCode.INFERENCE_FAILED,
            ) from exc
        finally:
            try:
                if "model" in locals():
                    del model
                if "state" in locals():
                    del state
            finally:
                if release_cached_after:
                    self.release()
                elif owns_model and "torch" in locals() and torch.cuda.is_available():
                    gc.collect()
                    torch.cuda.empty_cache()

    def restore_region_canvas(
        self,
        frames_rgb: Any,
        box: Any,
        *,
        mask: Any = None,
        canvas_size: int = 256,
        margin_blocks: int = 2,
        strength: float = 1.0,
    ) -> Any:
        """Restore a masked region through a Kukkiri-style square edge-padded canvas.

        The result has the same shape as ``frames_rgb`` and changes only the
        expanded region. With no mask, the requested box is the edit mask.
        Strength follows :meth:`restore` and is clamped to ``[0, 1]``.
        """
        np = __import__("numpy")
        torch = __import__("torch")
        arr = np.asarray(frames_rgb)
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8 or not arr.shape[0]:
            raise ValueError("frames_rgb must be a non-empty N x H x W x 3 uint8 RGB array")
        if type(canvas_size) is not int or canvas_size < 8:
            raise ValueError("canvas_size must be an integer >= 8")
        if type(margin_blocks) is not int or margin_blocks < 0:
            raise ValueError("margin_blocks must be a non-negative integer")

        if all(hasattr(box, name) for name in ("x0", "y0", "x1", "y1")):
            raw_box = (box.x0, box.y0, box.x1, box.y1)
        else:
            raw_box = tuple(box)
        if len(raw_box) != 4:
            raise ValueError("box must contain x0, y0, x1, and y1")
        values = [float(value) for value in raw_box]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("box coordinates must be finite")
        height, width = int(arr.shape[1]), int(arr.shape[2])
        x0 = max(0, min(width, int(math.floor(values[0]))))
        y0 = max(0, min(height, int(math.floor(values[1]))))
        x1 = max(0, min(width, int(math.ceil(values[2]))))
        y1 = max(0, min(height, int(math.ceil(values[3]))))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("box must intersect frames_rgb with positive area")

        block = max(2, int(round(height / 36)))
        desired_side = max(x1 - x0, y1 - y0) + 2 * margin_blocks * block
        side = max(1, min(desired_side, height, width))
        center_x, center_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        crop_x0 = max(0, min(width - side, int(round(center_x - side / 2))))
        crop_y0 = max(0, min(height - side, int(round(center_y - side / 2))))
        crop_x1, crop_y1 = crop_x0 + side, crop_y0 + side
        source_mask = None
        if mask is not None:
            source_mask = np.asarray(mask, dtype=np.float32)
            if source_mask.ndim == 4 and source_mask.shape[-1] == 1:
                source_mask = source_mask[..., 0]
            if source_mask.shape == (height, width):
                source_mask = np.broadcast_to(source_mask, (len(arr), height, width))
            if source_mask.shape != (len(arr), height, width) or not bool(np.isfinite(source_mask).all()):
                raise ValueError("mask must be H x W or N x H x W with finite values")
            source_mask = np.clip(source_mask, 0.0, 1.0)

        canvas_frames = []
        canvas_masks = []
        for index, frame in enumerate(arr):
            crop = np.ascontiguousarray(frame[crop_y0:crop_y1, crop_x0:crop_x1])
            crop_h, crop_w = int(crop.shape[0]), int(crop.shape[1])
            scale = canvas_size / float(max(crop_h, crop_w))
            scaled_h = max(1, min(canvas_size, int(round(crop_h * scale))))
            scaled_w = max(1, min(canvas_size, int(round(crop_w * scale))))
            pad_top, pad_left = (canvas_size - scaled_h) // 2, (canvas_size - scaled_w) // 2
            tensor = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float()
            mode = "area" if scale < 1.0 else "bicubic"
            resize_kwargs = {} if mode == "area" else {"align_corners": False}
            resized = torch.nn.functional.interpolate(tensor, size=(scaled_h, scaled_w), mode=mode, **resize_kwargs)
            canvas = torch.nn.functional.pad(
                resized,
                (pad_left, canvas_size - scaled_w - pad_left, pad_top, canvas_size - scaled_h - pad_top),
                mode="replicate",
            )
            canvas_frames.append(canvas[0].round().clamp(0, 255).byte().permute(1, 2, 0).numpy())

            if source_mask is None:
                mask_crop = np.zeros((crop_h, crop_w), dtype=np.float32)
                mask_crop[y0 - crop_y0:y1 - crop_y0, x0 - crop_x0:x1 - crop_x0] = 1.0
            else:
                mask_crop = np.ascontiguousarray(source_mask[index, crop_y0:crop_y1, crop_x0:crop_x1])
            mask_tensor = torch.from_numpy(mask_crop).view(1, 1, crop_h, crop_w)
            mask_resized = torch.nn.functional.interpolate(
                mask_tensor, size=(scaled_h, scaled_w), mode="bilinear", align_corners=False
            )
            canvas_masks.append(
                torch.nn.functional.pad(
                    mask_resized,
                    (pad_left, canvas_size - scaled_w - pad_left, pad_top, canvas_size - scaled_h - pad_top),
                    mode="replicate",
                )[0, 0].numpy()
            )

        canvas_arr = np.ascontiguousarray(np.stack(canvas_frames), dtype=np.uint8)
        mask_arr = np.ascontiguousarray(np.stack(canvas_masks), dtype=np.float32)
        result = self.restore(
            canvas_arr,
            input_color_order="RGB",
            output_color_order="RGB",
            strength=strength,
            roi_masks=mask_arr,
        )
        restored_canvas = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
        regions = []
        for index in range(len(arr)):
            crop_h = crop_y1 - crop_y0
            crop_w = crop_x1 - crop_x0
            scale = canvas_size / float(max(crop_h, crop_w))
            scaled_h = max(1, min(canvas_size, int(round(crop_h * scale))))
            scaled_w = max(1, min(canvas_size, int(round(crop_w * scale))))
            pad_top, pad_left = (canvas_size - scaled_h) // 2, (canvas_size - scaled_w) // 2
            patch = restored_canvas[index, pad_top:pad_top + scaled_h, pad_left:pad_left + scaled_w]
            patch_tensor = torch.from_numpy(np.array(patch, copy=True, order="C")).permute(2, 0, 1).unsqueeze(0).float()
            mode = "bicubic" if crop_h > scaled_h or crop_w > scaled_w else "area"
            resize_kwargs = {} if mode == "area" else {"align_corners": False}
            restored_region = torch.nn.functional.interpolate(
                patch_tensor, size=(crop_h, crop_w), mode=mode, **resize_kwargs
            )[0].round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
            regions.append(restored_region)

        output = np.ascontiguousarray(arr.copy())
        output[:, crop_y0:crop_y1, crop_x0:crop_x1] = np.stack(regions)
        return output
