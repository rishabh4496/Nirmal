from __future__ import annotations

import numpy as np
import pytest

from nirmal.upscale.contract import FrameIdentity, StreamGeometry, WindowSpec
from nirmal.upscale.registry import get_model
from nirmal.upscale.spandrel_adapter import _SpandrelFrameAdapter


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_spandrel_adapter_rejects_non_finite_output(value: float) -> None:
    torch = pytest.importorskip("torch")
    spec = get_model("fast.span")
    assert spec is not None
    geometry = StreamGeometry(
        width=2,
        height=2,
        pix_fmt="rgb24",
        color_primaries="bt709",
        color_transfer="bt709",
        color_space="bt709",
        color_range="jpeg",
        fps_num=24,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=24,
    )
    adapter = _SpandrelFrameAdapter.__new__(_SpandrelFrameAdapter)
    adapter._torch = torch
    adapter._spec = spec
    adapter._input_geometry = geometry
    adapter._device = torch.device("cpu")
    adapter._dtype = torch.float32
    adapter._scale = 1
    adapter._descriptor = lambda _image: torch.full((1, 3, 2, 2), value, dtype=torch.float32)
    identity = FrameIdentity(index=0, pts=0, time_base_num=1, time_base_den=24)

    with pytest.raises(ValueError, match="non-finite output"):
        adapter.process_window(
            [np.zeros((2, 2, 3), dtype=np.uint8)],
            WindowSpec(start=0, end=1, context_before=0, context_after=0),
            [identity],
        )
