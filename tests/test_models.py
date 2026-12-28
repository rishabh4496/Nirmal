from uuid import uuid4

import pytest
from pydantic import ValidationError

from nirmal.core import (
    JobSettings,
    RangeSelection,
    SpanKind,
    SpanRecord,
    SpanState,
)


def test_job_settings_apply_pipeline_defaults_and_omit_inactive_fields():
    ltx = JobSettings()
    assert ltx.model_id == "kiyo-ltx-v1.2"
    assert ltx.ltx_strength == 1.05
    assert ltx.ltx_window_frames == 96
    assert ltx.ltx_overlap_frames == 12
    assert ltx.tail_reflect_pad_frames == 8

    other = JobSettings(model_id="seedvr2-3b")
    serialized = other.model_dump(mode="json")
    assert "ltx_strength" not in serialized
    assert "ltx_window_frames" not in serialized
    assert "tail_reflect_pad_frames" not in serialized


@pytest.mark.parametrize(
    "values",
    [
        {"model_id": "kiyo-ltx-v1.2", "ltx_window_frames": 121},
        {"model_id": "seedvr2-3b", "ltx_strength": 1.0},
        {"device_policy": "explicit"},
        {"gpu_memory_cap_percent": 91},
        {"gap_bridge_frames": True},
    ],
)
def test_job_settings_reject_invalid_cross_field_and_strict_values(values):
    with pytest.raises(ValidationError):
        JobSettings(**values)


def test_range_selection_requires_strict_ordered_millisecond_times():
    selection = RangeSelection(kind="range", start="00:00:01.000", end="00:00:02.000")
    assert selection.model_dump(mode="json") == {
        "kind": "range",
        "start": "00:00:01.000",
        "end": "00:00:02.000",
    }

    for values in (
        {"kind": "range", "start": "00:00:02.000", "end": "00:00:02.000"},
        {"kind": "range", "start": "00:60:00.000", "end": "01:00:00.000"},
        {"kind": "range", "start": "00:00:01", "end": "00:00:02.000"},
    ):
        with pytest.raises(ValidationError):
            RangeSelection(**values)


def test_span_records_use_inclusive_ordered_frames_and_clean_passthrough_rules():
    span_id = str(uuid4())
    span = SpanRecord(
        span_id=span_id,
        start_frame=10,
        end_frame=20,
        kind=SpanKind.MOSAIC_LTX,
        rois=[{"frame": 20, "x0": 1, "y0": 2, "x1": 3, "y1": 4}],
    )
    assert span.rois[0].frame == span.end_frame

    with pytest.raises(ValidationError):
        SpanRecord(span_id=span_id, start_frame=11, end_frame=10, kind=SpanKind.MOSAIC_LTX)
    with pytest.raises(ValidationError):
        SpanRecord(
            span_id=span_id,
            start_frame=10,
            end_frame=20,
            kind=SpanKind.CLEAN_PASSTHROUGH,
            state=SpanState.VERIFIED,
        )
