from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from nirmal.upscale import (
    ContractViolation,
    FrameIdentity,
    FrameOutput,
    StreamGeometry,
    WindowSpec,
    check_window_output,
)


def _geometry(width: int = 32, height: int = 24) -> StreamGeometry:
    return StreamGeometry(
        width=width,
        height=height,
        pix_fmt="rgb24",
        color_primaries="bt709",
        color_transfer="bt709",
        color_space="bt709",
        color_range="jpeg",
        fps_num=24,
        fps_den=1,
        frame_count=4,
        time_base_num=1,
        time_base_den=24,
    )


def _identity(index: int) -> FrameIdentity:
    return FrameIdentity(index, index * 512, 1, 12288)


def _output(identity: FrameIdentity, geometry: StreamGeometry) -> FrameOutput:
    return FrameOutput(identity, np.zeros((geometry.height, geometry.width, 3), dtype=np.uint8), geometry)


def test_window_contract_accepts_ordered_outputs_and_scale_one_geometry() -> None:
    window = WindowSpec(start=1, end=3, context_before=1, context_after=1)
    identities = [_identity(i) for i in range(4)]
    expected = _geometry(width=16, height=12)
    outputs = [_output(identities[1], expected), _output(identities[2], expected)]

    check_window_output(window, identities, outputs, expected)


def test_window_contract_rejects_count_mismatch() -> None:
    window = WindowSpec(start=1, end=3, context_before=0, context_after=0)
    identities = [_identity(1), _identity(2)]

    with pytest.raises(ContractViolation, match="Expected 2 core outputs"):
        check_window_output(window, identities, [_output(identities[1], _geometry())], _geometry())


def test_window_contract_rejects_reordered_or_changed_identity() -> None:
    window = WindowSpec(start=1, end=3, context_before=0, context_after=0)
    identities = [_identity(1), _identity(2)]
    outputs = [_output(identities[1], _geometry()), _output(identities[0], _geometry())]

    with pytest.raises(ContractViolation, match="changed or is out of order"):
        check_window_output(window, identities, outputs, _geometry())


def test_window_contract_rejects_wrong_geometry() -> None:
    window = WindowSpec(start=0, end=1, context_before=0, context_after=0)
    identity = _identity(0)
    wrong_geometry = replace(_geometry(), width=64)

    with pytest.raises(ContractViolation, match="does not match expected geometry"):
        check_window_output(window, [identity], [_output(identity, wrong_geometry)], _geometry())


def test_window_contract_rejects_missing_core_identity() -> None:
    window = WindowSpec(start=0, end=2, context_before=0, context_after=0)

    with pytest.raises(ContractViolation, match="Input identities contain 1 core frames"):
        check_window_output(
            window,
            [_identity(0)],
            [_output(_identity(0), _geometry()), _output(_identity(0), _geometry())],
            _geometry(),
        )


def test_window_contract_rejects_reordered_input_identities() -> None:
    window = WindowSpec(start=1, end=3, context_before=0, context_after=0)
    identities = [_identity(2), _identity(1)]
    outputs = [_output(_identity(2), _geometry()), _output(_identity(1), _geometry())]

    with pytest.raises(ContractViolation, match="Input core identities are missing, duplicated, or out of order"):
        check_window_output(window, identities, outputs, _geometry())
