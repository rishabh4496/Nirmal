from __future__ import annotations

import numpy as np
import pytest

from nirmal.scanner import Box, DetectorArtifact, RfdetrDetector


def _artifact(class_names: tuple[str, ...]) -> DetectorArtifact:
    return DetectorArtifact(
        weights_path="weights.safetensors",
        metadata_path="detector.json",
        weights_sha256="0" * 64,
        metadata_sha256="1" * 64,
        class_names=class_names,
        resolution=384,
        trained_with_rfdetr="1.9.4",
        license_id="gpl-3.0-only",
    )


@pytest.mark.parametrize(
    "mapping",
    [
        {"genital": "prior_demosaic_rescue"},
        {"GENITAL": "mosaic_ltx"},
    ],
)
def test_custom_mapping_cannot_bypass_genital_frequency_gate(mapping) -> None:
    with pytest.raises(ValueError, match="frequency evidence gate"):
        RfdetrDetector(_artifact(("genital",)), object(), class_to_kind=mapping)  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", ["clean_passthrough", "unknown", None])
def test_custom_mapping_rejects_unsupported_output_kind(kind) -> None:
    with pytest.raises(ValueError, match="supported positive span kind"):
        RfdetrDetector(
            _artifact(("mosaic",)),
            object(),
            class_to_kind={"mosaic": kind},  # type: ignore[dict-item]
        )


def test_custom_mapping_normalizes_class_name_case() -> None:
    box = Box(10, 10, 40, 40)

    class Model:
        def predict(self, image, *, threshold, include_source_image):
            return type("Prediction", (), {
                "xyxy": [[box.x0, box.y0, box.x1, box.y1]],
                "confidence": [0.9],
                "class_id": [0],
            })()

    detector = RfdetrDetector(
        _artifact(("Mosaic",)),
        Model(),
        class_to_kind={"MOSAIC": "mosaic_ltx"},
    )

    detections = detector.detect(2, np.full((64, 64, 3), 128, dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].kind == "mosaic_ltx"


def test_rf_detr_rejects_mismatched_prediction_field_lengths() -> None:
    class Model:
        def predict(self, image, *, threshold, include_source_image):
            return type("Prediction", (), {
                "xyxy": [[10, 10, 40, 40]],
                "confidence": [0.9, 0.8],
                "class_id": [0],
            })()

    detector = RfdetrDetector(_artifact(("mosaic",)), Model())

    with pytest.raises(RuntimeError, match="mismatched box, confidence, and class-ID counts"):
        detector.detect(0, np.full((64, 64, 3), 128, dtype=np.uint8))
