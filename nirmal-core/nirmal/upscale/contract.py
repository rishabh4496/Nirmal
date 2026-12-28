"""Frame/window adapter contracts shared by the coordinator and engines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class ContractViolation(ValueError):
    """Raised when an adapter violates frame identity or geometry rules."""


@dataclass(frozen=True)
class StreamGeometry:
    """Source or output geometry and exact stream timing metadata."""

    width: int
    height: int
    pix_fmt: str
    color_primaries: str | None
    color_transfer: str | None
    color_space: str | None
    color_range: str | None
    fps_num: int
    fps_den: int
    frame_count: int | None
    time_base_num: int
    time_base_den: int


@dataclass(frozen=True)
class FrameIdentity:
    """Coordinator-owned source index and exact presentation timestamp."""

    index: int
    pts: int | None
    time_base_num: int
    time_base_den: int


@dataclass(frozen=True)
class WindowSpec:
    """Core frame range plus context frame counts used only as model input."""

    start: int
    end: int
    context_before: int
    context_after: int


@dataclass(frozen=True)
class AdapterCapabilities:
    """Adapter behavior and measured runtime capabilities."""

    adapter_version: str
    scale_factors: tuple[float, ...]
    temporal_context: int
    tile_support: bool
    precision: str
    device: str
    generative: bool
    peak_memory_bytes_measured: int | None


@dataclass(frozen=True)
class FrameOutput:
    """Pixels for one core output frame with its preserved identity/geometry."""

    identity: FrameIdentity
    pixels: np.ndarray
    geometry: StreamGeometry


class EngineAdapter(Protocol):
    """Protocol implemented by a model-specific frame/window engine adapter."""

    def capabilities(self) -> AdapterCapabilities:
        """Return verified model and runtime capabilities."""

    def process_window(
        self,
        frames: Sequence[np.ndarray],
        window: WindowSpec,
        identities: Sequence[FrameIdentity],
    ) -> list[FrameOutput]:
        """Process a window and return only its core frames in original order."""


def check_window_output(
    window: WindowSpec,
    input_identities: Sequence[FrameIdentity],
    outputs: Sequence[FrameOutput],
    expected_geometry: StreamGeometry,
) -> None:
    """Validate core count, exact ordered identities, and expected output geometry."""
    expected_count = window.end - window.start
    if expected_count < 0:
        raise ContractViolation("Window end precedes its start.")
    if len(outputs) != expected_count:
        raise ContractViolation(
            f"Expected {expected_count} core outputs; received {len(outputs)}."
        )

    core_identities = [
        identity
        for identity in input_identities
        if window.start <= identity.index < window.end
    ]
    if len(core_identities) != expected_count:
        raise ContractViolation(
            f"Input identities contain {len(core_identities)} core frames; expected {expected_count}."
        )
    expected_indices = list(range(window.start, window.end))
    if [identity.index for identity in core_identities] != expected_indices:
        raise ContractViolation("Input core identities are missing, duplicated, or out of order.")

    for position, (expected_identity, output) in enumerate(zip(core_identities, outputs)):
        if output.identity != expected_identity:
            raise ContractViolation(
                f"Output identity at core position {position} changed or is out of order."
            )
        if output.geometry != expected_geometry:
            raise ContractViolation(
                f"Output geometry at core position {position} does not match expected geometry."
            )
