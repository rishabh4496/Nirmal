from __future__ import annotations

import pytest

from nirmal.api.capabilities import _gpu_probe
from nirmal.api.jobs import _cuda_device_for_capability_id, _resolve_scan_device


def test_cuda_device_resolver_maps_uuid_to_visible_ordinal() -> None:
    assert _cuda_device_for_capability_id(
        "GPU-00000000-0000-0000-0000-000000000002",
        (
            "00000000-0000-0000-0000-000000000001",
            "00000000-0000-0000-0000-000000000002",
        ),
    ) == "cuda:1"


@pytest.mark.parametrize(
    "capability_id,visible_uuids",
    [
        ("GPU-00000000-0000-0000-0000-000000000003", (
            "00000000-0000-0000-0000-000000000001",
            "00000000-0000-0000-0000-000000000002",
        )),
        ("GPU-00000000-0000-0000-0000-000000000001", (
            "00000000-0000-0000-0000-000000000001",
            "GPU-00000000-0000-0000-0000-000000000001",
        )),
    ],
)
def test_cuda_device_resolver_fails_closed_for_missing_or_ambiguous_uuid(
    capability_id: str,
    visible_uuids: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        _cuda_device_for_capability_id(capability_id, visible_uuids)


def test_cuda_device_resolver_checks_legacy_ordinal_selection() -> None:
    assert _cuda_device_for_capability_id("cuda:1", ("gpu-one", "gpu-two")) == "cuda:1"
    with pytest.raises(ValueError, match="not visible"):
        _cuda_device_for_capability_id("cuda:2", ("gpu-one", "gpu-two"))


def test_automatic_gpu_policy_uses_runtime_default_without_uuid_mapping() -> None:
    assert _resolve_scan_device({"device_policy": "auto", "device_ids": []}) == "cuda"


def test_live_nvidia_capability_uuid_maps_to_real_cuda_ordinal() -> None:
    """Exercise the real NVIDIA UUID -> CUDA ordinal map when hardware is present."""
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch is unavailable")

    records, probe = _gpu_probe()
    if not probe["available"] or not records or not torch.cuda.is_available():
        pytest.skip("A working NVIDIA CUDA device and nvidia-smi are required")

    capability_id = records[0]["capability_id"]
    visible_uuids = tuple(
        str(torch.cuda.get_device_properties(index).uuid)
        for index in range(torch.cuda.device_count())
    )
    expected_matches = [
        index
        for index, visible_uuid in enumerate(visible_uuids)
        if visible_uuid.casefold() == str(capability_id).removeprefix("GPU-").casefold()
    ]
    assert len(expected_matches) == 1
    settings = {"device_policy": "explicit", "device_ids": [capability_id]}
    assert _resolve_scan_device(settings) == f"cuda:{expected_matches[0]}"
