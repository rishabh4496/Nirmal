"""Verified RF-DETR artifact loading and real per-frame prediction."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .manifest import sha256_file
from .frequency import Sensitivity, assess_prior_demosaic
from .types import Box, Detection, POSITIVE_SPAN_KINDS, SpanKind


class DetectorGateError(RuntimeError):
    """Raised when model identity, license, runtime, or checkpoint loading is unproven."""


@dataclass(frozen=True, slots=True)
class DetectorArtifact:
    weights_path: str
    metadata_path: str
    weights_sha256: str
    metadata_sha256: str
    class_names: tuple[str, ...]
    resolution: int
    trained_with_rfdetr: str | None
    license_id: str


@dataclass(frozen=True, slots=True)
class RawPrediction:
    frame_index: int
    class_name: str
    score: float
    box: Box


def _find_artifact(root: Path, relative_path: str, fallback_names: tuple[str, ...]) -> Path | None:
    basename = Path(relative_path).name
    search_root = root.parent if root.is_file() else root
    candidates = [root] if root.is_file() and root.name == basename else []
    if not root.is_file():
        candidates.append(root / relative_path)
    candidates.extend(search_root / name for name in fallback_names)
    candidates.append(search_root / basename)
    return next((path.resolve(strict=True) for path in candidates if path.is_file()), None)


def inspect_rfdetr_artifact(
    weights_root: str | Path,
    *,
    detector_id: str = "rfdetr-seg-medium",
) -> DetectorArtifact:
    """Verify a fine-tuned RF-DETR artifact against its licensed registry row.

    ``detector-v2`` is the separately pinned detector bundle nested in the Kiyo
    v4 model root. The stable ``rfdetr-seg-medium`` selector keeps its existing
    v4/LTX-compatible lookup behavior.
    """

    from nirmal.api.registry import BY_ID

    if detector_id == "detector-v2":
        model = BY_ID.get("kiyo-v4")
        weight_name = "detector-restore.safetensors"
        metadata_name = "detector-restore.json"
        weight_fallbacks = (
            "detectors/detector-v2/detector.safetensors",
            "detector-v2/detector.safetensors",
            "detector.safetensors",
        )
        metadata_fallbacks = (
            "detectors/detector-v2/detector.json",
            "detector-v2/detector.json",
        )
    elif detector_id == "rfdetr-seg-medium":
        model = BY_ID.get("rfdetr-seg-medium")
        weight_name = "detector.safetensors"
        metadata_name = "detector.json"
        weight_fallbacks = ("ltx-v1.2/detector.safetensors",)
        metadata_fallbacks = ("ltx-v1.2/detector.json",)
    else:
        raise DetectorGateError(f"unsupported RF-DETR detector ID: {detector_id}")
    if model is None:
        raise DetectorGateError(f"the {detector_id} detector registry row is missing")
    if model.license_status != "verified" or not model.license_id:
        raise DetectorGateError("RF-DETR fine-tuned weight license is not verified: " + model.license_evidence)
    weights_spec = next((artifact for artifact in model.artifacts if artifact.name == weight_name), None)
    metadata_spec = next((artifact for artifact in model.artifacts if artifact.name == metadata_name), None)
    if not weights_spec or not metadata_spec or not weights_spec.expected_bytes or not weights_spec.sha256:
        raise DetectorGateError("registry does not contain complete detector weight identity evidence")
    root = Path(weights_root).resolve(strict=True)
    weights_path = _find_artifact(root, weights_spec.relative_path, weight_fallbacks)
    if weights_path is None:
        raise DetectorGateError("the registered fine-tuned RF-DETR safetensors artifact was not found")
    metadata_path = _find_artifact(
        root,
        metadata_spec.relative_path,
        (*metadata_fallbacks, str(weights_path.parent / "detector.json")),
    )
    if metadata_path is None:
        raise DetectorGateError("the matching RF-DETR detector.json metadata was not found")

    actual_size = weights_path.stat().st_size
    actual_hash = sha256_file(weights_path)
    if actual_size != weights_spec.expected_bytes or actual_hash != weights_spec.sha256:
        raise DetectorGateError("fine-tuned RF-DETR weight size or SHA-256 does not match the registry")
    metadata_hash = sha256_file(metadata_path)
    if (
        (metadata_spec.expected_bytes is not None and metadata_path.stat().st_size != metadata_spec.expected_bytes)
        or (metadata_spec.sha256 and metadata_hash != metadata_spec.sha256)
    ):
        raise DetectorGateError("fine-tuned RF-DETR metadata SHA-256 does not match the registry")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DetectorGateError("RF-DETR detector metadata could not be read") from exc
    args = metadata.get("args")
    class_names = args.get("class_names") if isinstance(args, dict) else None
    resolution = args.get("resolution") if isinstance(args, dict) else None
    if metadata.get("model_name") != "RFDETRSegMedium":
        raise DetectorGateError("registered detector metadata does not identify RFDETRSegMedium")
    if (
        not isinstance(class_names, list)
        or not class_names
        or any(not isinstance(name, str) or not name for name in class_names)
        or type(resolution) is not int
        or resolution <= 0
    ):
        raise DetectorGateError("RF-DETR class names or trained resolution are missing")
    return DetectorArtifact(
        weights_path=str(weights_path),
        metadata_path=str(metadata_path),
        weights_sha256=actual_hash,
        metadata_sha256=metadata_hash,
        class_names=tuple(class_names),
        resolution=resolution,
        trained_with_rfdetr=str(metadata.get("rfdetr_version")) if metadata.get("rfdetr_version") else None,
        license_id=model.license_id,
    )


class RfdetrDetector:
    """RF-DETR inference backed by the verified fine-tuned Kukkiri detector weights.

    The source safetensors and metadata are read-only. RF-DETR 1.14.1 accepts native
    PyTorch checkpoints, so the two verified artifacts are wrapped using the exact
    conversion structure used by Kukkiri into a temporary Nirmal-owned checkpoint.
    No pretrained default or random model is returned if conversion/loading fails.
    """

    def __init__(
        self,
        artifact: DetectorArtifact,
        model: Any,
        *,
        class_to_kind: Mapping[str, SpanKind] | None = None,
        detector_id: str = "rfdetr-seg-medium",
    ) -> None:
        self.artifact = artifact
        self._model = model
        self.detector_id = detector_id
        requested_mapping = (
            {"mosaic": "mosaic_ltx", "face_mosaic": "face_mosaic"}
            if class_to_kind is None
            else class_to_kind
        )
        normalized_mapping: dict[str, SpanKind] = {}
        for class_name, kind in requested_mapping.items():
            if not isinstance(class_name, str) or not class_name.strip():
                raise ValueError("detector class mapping keys must be non-empty strings")
            normalized_name = class_name.casefold()
            if normalized_name == "genital":
                raise ValueError("the genital target-localizer class must use the frequency evidence gate")
            if not isinstance(kind, str) or kind not in POSITIVE_SPAN_KINDS:
                raise ValueError("detector class mappings must use a supported positive span kind")
            if normalized_name in normalized_mapping:
                raise ValueError("detector class mapping contains duplicate case-insensitive class names")
            normalized_mapping[normalized_name] = kind
        self.class_to_kind = normalized_mapping

    @classmethod
    def load_verified(
        cls,
        weights_root: str | Path,
        *,
        device: str = "cuda",
        temp_dir: str | Path | None = None,
        class_to_kind: Mapping[str, SpanKind] | None = None,
        detector_id: str = "rfdetr-seg-medium",
    ) -> "RfdetrDetector":
        artifact = inspect_rfdetr_artifact(weights_root, detector_id=detector_id)
        try:
            import torch
            from safetensors.torch import load_file
            from rfdetr import RFDETRSegMedium
        except ImportError as exc:
            raise DetectorGateError(f"RF-DETR runtime dependency is unavailable ({type(exc).__name__})") from exc
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise DetectorGateError("CUDA is unavailable for the requested RF-DETR device")

        configured_root = Path(weights_root).resolve(strict=True)
        read_only_root = configured_root.parent if configured_root.is_file() else configured_root
        temporary_parent = Path(temp_dir).resolve() if temp_dir is not None else None
        if temporary_parent is not None:
            try:
                temporary_parent.relative_to(read_only_root)
            except ValueError:
                pass
            else:
                raise DetectorGateError("Nirmal's detector checkpoint cache cannot be inside the read-only model root")
            temporary_parent.mkdir(parents=True, exist_ok=True)

        try:
            with tempfile.TemporaryDirectory(prefix="nirmal-rfdetr-", dir=temporary_parent) as work_dir:
                checkpoint_path = Path(work_dir) / f"detector-{artifact.weights_sha256[:16]}.pth"
                weights = load_file(artifact.weights_path, device="cpu")
                metadata = json.loads(Path(artifact.metadata_path).read_text(encoding="utf-8"))
                torch.save({"model": weights, **metadata}, checkpoint_path)
                model = RFDETRSegMedium(
                    pretrain_weights=os.fspath(checkpoint_path),
                    resolution=artifact.resolution,
                    num_classes=len(artifact.class_names),
                    device=device,
                )
        except Exception as exc:
            raise DetectorGateError(f"verified RF-DETR checkpoint could not load with the installed API ({type(exc).__name__})") from exc
        model_names = tuple(getattr(model, "class_names", ()))
        if model_names and model_names != artifact.class_names:
            raise DetectorGateError("loaded RF-DETR class names differ from the verified detector metadata")
        return cls(artifact, model, class_to_kind=class_to_kind, detector_id=detector_id)

    def predict_raw(self, frame_index: int, image_rgb, *, threshold: float = 0.35) -> tuple[RawPrediction, ...]:
        if frame_index < 0 or not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("frame_index and threshold are invalid")
        if getattr(getattr(image_rgb, "device", None), "type", None) == "cuda":
            import torch

            if image_rgb.dtype != torch.uint8 or image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
                raise DetectorGateError("Turbo RF-DETR requires a CUDA HWC uint8 RGB frame")
            try:
                context = self._model._prediction_context()
                model_device = torch.device(context.device)
            except Exception as exc:
                raise DetectorGateError(
                    "Turbo RF-DETR cannot verify its installed prediction device"
                ) from exc
            if model_device.type != "cuda":
                raise DetectorGateError(
                    f"Turbo RF-DETR is configured for {model_device}; CPU inference is disabled"
                )
            if model_device.index is not None and image_rgb.device.index != model_device.index:
                image_rgb = image_rgb.to(device=model_device, non_blocking=True)
            model_input = image_rgb.permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
            result = self._model.predict(
                model_input,
                threshold=threshold,
                include_source_image=False,
            )
        else:
            result = self._model.predict(image_rgb, threshold=threshold, include_source_image=False)
        if result is None:
            return ()
        if isinstance(result, (list, tuple)):
            if not result:
                return ()
            if len(result) != 1:
                raise RuntimeError("single-frame RF-DETR prediction returned multiple image results")
            result = result[0]
        boxes = getattr(result, "xyxy", None)
        scores = getattr(result, "confidence", None)
        class_ids = getattr(result, "class_id", None)
        if boxes is None or scores is None or class_ids is None:
            raise RuntimeError("RF-DETR returned an unsupported prediction object")
        try:
            lengths = (len(boxes), len(scores), len(class_ids))
        except TypeError as exc:
            raise RuntimeError("RF-DETR returned prediction fields without a usable length") from exc
        if len(set(lengths)) != 1:
            raise RuntimeError("RF-DETR returned mismatched box, confidence, and class-ID counts")
        output: list[RawPrediction] = []
        for box_values, score_value, class_value in zip(boxes, scores, class_ids):
            class_id = int(class_value)
            if not 0 <= class_id < len(self.artifact.class_names):
                raise RuntimeError("RF-DETR returned a class ID outside the trained metadata")
            score = float(score_value)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise RuntimeError("RF-DETR returned an invalid confidence score")
            x0, y0, x1, y1 = (float(value) for value in box_values)
            if x1 <= x0 or y1 <= y0:
                continue
            output.append(RawPrediction(frame_index, self.artifact.class_names[class_id], score, Box(x0, y0, x1, y1)))
        return tuple(output)

    def detect(
        self,
        frame_index: int,
        image_rgb,
        *,
        threshold: float = 0.35,
        prior_demosaic_sensitivity: Sensitivity = "normal",
    ) -> tuple[Detection, ...]:
        """Map trained mosaic labels and test localized ``genital`` ROIs for blur.

        The target-localizer label is not itself treated as evidence of prior
        demosaicing. A rescue detection requires the separate scene-relative
        Laplacian/FFT collapse test in :func:`assess_prior_demosaic`.
        """

        output: list[Detection] = []
        for prediction in self.predict_raw(frame_index, image_rgb, threshold=threshold):
            normalized_class_name = prediction.class_name.casefold()
            if normalized_class_name == "genital":
                evidence = assess_prior_demosaic(
                    image_rgb,
                    prediction.box,
                    sensitivity=prior_demosaic_sensitivity,
                )
                if evidence is not None and evidence.confidence > 0.0:
                    output.append(Detection(
                        frame_index,
                        "prior_demosaic_rescue",
                        min(prediction.score, evidence.confidence),
                        prediction.box,
                    ))
                continue
            kind = self.class_to_kind.get(normalized_class_name)
            if kind is not None:
                output.append(Detection(frame_index, kind, prediction.score, prediction.box))
        return tuple(output)
