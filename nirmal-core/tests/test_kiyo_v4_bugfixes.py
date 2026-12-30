from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import nirmal.engines.kiyo_v4_engine as kiyo_v4
import nirmal.restore.stage as restore_stage
import nirmal.verifier.stage as verifier_stage
from nirmal.core.models import SpanKind, SpanRecord, SpanROI
from nirmal.engines.ltx_worker import LtxRestorationResult
from nirmal.restore import CropRect, RestoreConfig, RestoreSpanStatus, build_feather_mask
from nirmal.verifier.stage import CheckStatus


def _kiyo_with_real_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[kiyo_v4.KiyoV4WorkerClient, list[object]]:
    import torch
    import safetensors.torch

    torch.manual_seed(17)
    model_factory = kiyo_v4.BasicVSRPlusPlusNet
    state_model = model_factory(mid_channels=4, num_blocks=1, is_low_res_input=False)
    state = {key: value.detach().cpu().contiguous() for key, value in state_model.state_dict().items()}
    seen: list[object] = []

    def build_model(**config):
        model = model_factory(**config)
        model.register_forward_pre_hook(lambda _module, args: seen.append(args[0].detach().cpu().clone()))
        return model

    weights = tmp_path / "real-network-test-state.safetensors"
    weights.write_bytes(b"synthetic local test state")
    monkeypatch.setattr(kiyo_v4, "_verify_weights", lambda _path: (len(b"synthetic local test state"), "a" * 64))
    monkeypatch.setattr(kiyo_v4, "BasicVSRPlusPlusNet", build_model)
    monkeypatch.setattr(
        safetensors.torch,
        "load_file",
        lambda *_args, **_kwargs: state,
    )
    client = kiyo_v4.KiyoV4WorkerClient(
        weights_path=weights,
        device="cpu",
        model_config={"mid_channels": 4, "num_blocks": 1, "is_low_res_input": False},
    )
    return client, seen


def _run_kiyo(
    client: kiyo_v4.KiyoV4WorkerClient,
    crops: np.ndarray,
    *,
    input_color_order: str = "RGB",
    output_color_order: str = "RGB",
    strength: float = 1.0,
    lead: np.ndarray | None = None,
):
    return client.restore(
        crops,
        input_color_order=input_color_order,
        output_color_order=output_color_order,
        strength=strength,
        lead=lead,
        lead_shape=tuple(lead.shape) if lead is not None else None,
        lead_dtype="uint8" if lead is not None else None,
        lead_color_order=input_color_order if lead is not None else None,
    )


def test_kiyo_preserves_rgb_for_basicvsr_and_requested_output_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import torch

    client, seen = _kiyo_with_real_inference(monkeypatch, tmp_path)
    rgb = np.full((1, 8, 16, 3), (201, 37, 9), dtype=np.uint8)
    bgr = np.ascontiguousarray(rgb[..., ::-1])

    rgb_result = _run_kiyo(client, rgb, input_color_order="RGB", output_color_order="RGB")
    bgr_result = _run_kiyo(client, bgr, input_color_order="BGR", output_color_order="BGR")

    assert len(seen) == 2
    assert isinstance(seen[0], torch.Tensor)
    assert tuple(seen[0].shape) == (1, 1, 3, 256, 256)
    assert seen[0][0, 0, :, 128, 128].tolist() == pytest.approx([201 / 255, 37 / 255, 9 / 255])
    assert torch.equal(seen[0], seen[1])
    rgb_output = np.frombuffer(rgb_result.data, dtype=np.uint8).reshape(rgb_result.shape)
    bgr_output = np.frombuffer(bgr_result.data, dtype=np.uint8).reshape(bgr_result.shape)
    assert np.array_equal(bgr_output, rgb_output[..., ::-1])


def test_kiyo_resizes_to_centered_edge_padded_canvas_and_roundtrips_shape(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, seen = _kiyo_with_real_inference(monkeypatch, tmp_path)
    crops = np.zeros((1, 8, 16, 3), dtype=np.uint8)
    crops[0, :, :, 0] = np.arange(8, dtype=np.uint8)[:, None] * 20
    crops[0, :, :, 1] = 70
    crops[0, :, :, 2] = 130

    result = _run_kiyo(client, crops)

    model_input = seen[0]
    assert tuple(model_input.shape) == (1, 1, 3, 256, 256)
    # The 8x16 input fits as 128x256 with 64 replicated rows above and below.
    assert float(model_input[0, 0, 0, 0, 128]) == pytest.approx(0.0)
    assert float(model_input[0, 0, 0, 63, 128]) == pytest.approx(0.0)
    assert float(model_input[0, 0, 0, 64, 128]) == pytest.approx(0.0)
    assert float(model_input[0, 0, 0, 192, 128]) == float(model_input[0, 0, 0, 191, 128])
    assert result.shape == tuple(crops.shape)
    assert len(result.data) == crops.nbytes


def test_kiyo_does_not_prepend_lead_frames_to_basicvsr_time_axis(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, seen = _kiyo_with_real_inference(monkeypatch, tmp_path)
    crops = np.full((1, 8, 16, 3), 30, dtype=np.uint8)
    lead = np.full((1, 8, 16, 3), 230, dtype=np.uint8)

    result = _run_kiyo(client, crops, lead=lead)

    assert tuple(seen[0].shape) == (1, 1, 3, 256, 256)
    assert result.shape == tuple(crops.shape)


def test_kiyo_clamps_basicvsr_strength_at_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, _seen = _kiyo_with_real_inference(monkeypatch, tmp_path)
    crops = np.full((1, 8, 16, 3), 100, dtype=np.uint8)

    unit_strength = _run_kiyo(client, crops, strength=1.0)
    extrapolated_strength = _run_kiyo(client, crops, strength=1.4)

    assert unit_strength.data == extrapolated_strength.data


@pytest.mark.parametrize(
    ("vram_bytes", "expected"),
    [
        (12 * 1024**3, (96, 12)),
        (6 * 1024**3, (48, 8)),
    ],
)
def test_kiyo_uses_vram_tier_temporal_chunks_for_256_canvas(
    vram_bytes: int,
    expected: tuple[int, int],
) -> None:
    assert kiyo_v4._chunk_plan(240, 256, 256, "cuda:0", vram_bytes) == expected


def test_kiyo_small_memory_cap_is_the_only_reason_to_use_tiny_chunks() -> None:
    assert kiyo_v4._chunk_plan(240, 256, 256, "cuda:0", 12 * 1024**3, vram_cap_bytes=128 * 1024**2) == (1, 0)
    assert kiyo_v4._chunk_plan(240, 256, 256, "cuda:0", 12 * 1024**3, low_memory=True) == (48, 8)


def test_kiyo_overlap_weights_are_smooth_and_complementary() -> None:
    incoming = kiyo_v4._overlap_ramp(np, 5, entering=True)
    outgoing = kiyo_v4._overlap_ramp(np, 5, entering=False)

    assert incoming.tolist() == pytest.approx([0.0, 0.1464466, 0.5, 0.8535534, 1.0], abs=1e-6)
    assert np.allclose(incoming + outgoing, 1.0)


def test_restore_skips_guided_grid_reanchor_for_kiyo_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nirmal.engines.kiyo_v4_engine as kiyo_v4_module

    frames = [np.full((32, 32, 3), 80 + index, dtype=np.uint8) for index in range(2)]

    def decoded_frames(*_args, **_kwargs):
        yield from enumerate(frames)

    monkeypatch.setattr(
        restore_stage,
        "iter_frame_range",
        decoded_frames,
    )
    reanchor_calls: list[object] = []
    original_reanchor = restore_stage.apply_guided_reanchor_grid

    def record_reanchor(*args, **kwargs):
        reanchor_calls.append(args)
        return original_reanchor(*args, **kwargs)

    monkeypatch.setattr(restore_stage, "apply_guided_reanchor_grid", record_reanchor)
    worker = kiyo_v4_module.KiyoV4WorkerClient(device="cpu")
    worker.check_availability = lambda **_kwargs: SimpleNamespace(available=True, weights_dir=None, missing_weights=[])  # type: ignore[method-assign]

    def restore(crops, **kwargs):
        data = crops.tobytes()
        return LtxRestorationResult(
            request_id="kiyo-test",
            data=data,
            shape=tuple(kwargs["crops_shape"]),
            dtype="uint8",
            color_order="RGB",
            sha256=hashlib.sha256(data).hexdigest(),
            runtime={},
        )

    worker.restore = restore  # type: ignore[method-assign]
    span = SpanRecord(
        span_id=str(uuid.uuid4()),
        start_frame=0,
        end_frame=1,
        kind=SpanKind.PRIOR_DEMOSAIC_RESCUE,
        rois=[SpanROI(frame=0, x0=8, y0=8, x1=24, y1=24), SpanROI(frame=1, x0=8, y0=8, x1=24, y1=24)],
    )

    result = restore_stage.restore_span(
        job_id=str(uuid.uuid4()),
        span=span,
        source_path="unused.mp4",
        worker=worker,
        frame_width=32,
        frame_height=32,
        config=RestoreConfig(window_frames=2, seam_overlap_frames=0, lead_frames=0),
        tail_reflect_pad_frames=0,
    )

    assert result.status is RestoreSpanStatus.RESTORED
    assert reanchor_calls == []


def test_default_feather_mask_has_wide_smooth_cosine_transition() -> None:
    crop = CropRect(0, 0, 64, 64)
    roi = CropRect(16, 16, 32, 32)

    mask = build_feather_mask(crop, [roi], frame_width=64, frame_height=64)

    assert mask[20, 40, 0] == pytest.approx(0.40245484, abs=1e-5)
    assert 0.0 < mask[20, 45, 0] < mask[20, 40, 0]
    assert mask[20, 47, 0] == 0.0


def test_negative_sharpness_threshold_has_borderline_band_below_threshold() -> None:
    borderline = verifier_stage._lower_check(-0.80, -0.65, None)
    failed = verifier_stage._lower_check(-0.82, -0.65, None)

    assert borderline.status is CheckStatus.BORDERLINE
    assert failed.status is CheckStatus.FAIL


def test_escalation_loop_passes_span_kind_to_stage_three_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    actual_verify = verifier_stage.verify_frame_pairs

    def record_span_kind(*args, **kwargs):
        captured["span_kind"] = kwargs.get("span_kind")
        return actual_verify(*args, **kwargs)

    monkeypatch.setattr(verifier_stage, "verify_frame_pairs", record_span_kind)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    try:
        verifier_stage.run_verification_escalation_loop(
            [frame],
            lambda _strength, _mode, _retry: [frame],
            detector=None,
            span_kind="mosaic_ltx",
        )
    except TypeError as exc:
        pytest.fail(f"the escalation loop rejected span_kind: {exc}")

    assert captured["span_kind"] == "mosaic_ltx"
