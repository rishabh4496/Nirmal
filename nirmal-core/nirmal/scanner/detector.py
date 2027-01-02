"""Verified RF-DETR artifact loading and real per-frame prediction."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .manifest import sha256_file
from .frequency import Sensitivity, assess_prior_demosaic
from .types import Box, Detection, POSITIVE_SPAN_KINDS, SpanKind


class DetectorGateError(RuntimeError):
    """Raised when model identity, license, runtime, or checkpoint loading is unproven."""


def _rgb_u8_numpy(frame_rgb: Any) -> Any:
    """Materialize RGB uint8 tensors on CPU before NumPy/ONNX preprocessing."""
    import numpy as np

    if hasattr(frame_rgb, "detach") and hasattr(frame_rgb, "device"):
        import torch

        if frame_rgb.dtype != torch.uint8:
            raise ValueError("frame_rgb must be an H x W x 3 uint8 RGB frame")
        frame_rgb = frame_rgb.detach().to(device="cpu").numpy()
    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError("frame_rgb must be an H x W x 3 uint8 RGB frame")
    return np.ascontiguousarray(frame)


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
    onnx_path: str | None = None


@dataclass(frozen=True, slots=True)
class RawPrediction:
    frame_index: int
    class_name: str
    score: float
    box: Box


class _OnnxRfdetrRunner:
    """Verified RF-DETR segmentation ONNX runtime with Kukkiri preprocessing."""

    def __init__(self, artifact: DetectorArtifact, session: Any, backend: str) -> None:
        self.artifact = artifact
        self.session = session
        self.backend = backend
        inputs = tuple(session.get_inputs())
        if not inputs:
            raise DetectorGateError("RF-DETR ONNX graph has no input tensor")
        self.input_name = str(inputs[0].name)
        self.output_names = tuple(str(output.name) for output in session.get_outputs())
        required = {"labels", "dets"}
        if not required.issubset({name.casefold() for name in self.output_names}):
            raise DetectorGateError("RF-DETR ONNX graph is missing labels or dets outputs")

    def detect(self, frame_rgb: Any, *, threshold: float = 0.35) -> list[dict[str, Any]]:
        import numpy as np
        import torch

        try:
            frame = _rgb_u8_numpy(frame_rgb)
        except (TypeError, ValueError) as exc:
            raise DetectorGateError("RF-DETR ONNX requires an H x W x 3 uint8 RGB frame") from exc
        if not math.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must be finite and in [0, 1]")
        height, width = int(frame.shape[0]), int(frame.shape[1])
        tensor = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        resized = torch.nn.functional.interpolate(
            tensor,
            size=(self.artifact.resolution, self.artifact.resolution),
            mode="bilinear",
            align_corners=False,
            antialias=False,
        )
        model_input = resized.cpu().numpy()
        mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[None, :, None, None]
        std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[None, :, None, None]
        model_input = np.ascontiguousarray((model_input - mean) / std, dtype=np.float32)
        raw_outputs = self.session.run(None, {self.input_name: model_input})
        outputs = {name.casefold(): value for name, value in zip(self.output_names, raw_outputs)}
        labels = np.asarray(outputs["labels"])
        boxes = np.asarray(outputs["dets"])
        masks = np.asarray(outputs["masks"]) if "masks" in outputs else None
        if labels.ndim == 2:
            labels = labels[None]
        if boxes.ndim == 2:
            boxes = boxes[None]
        if labels.shape[0] != 1 or boxes.shape[0] != 1 or labels.shape[1] != boxes.shape[1]:
            raise DetectorGateError("RF-DETR ONNX returned incompatible labels and dets shapes")
        logits = np.clip(labels[0].astype(np.float32), -80.0, 80.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        class_ids = probabilities.argmax(axis=-1)
        scores = probabilities.max(axis=-1)
        xywh = boxes[0].astype(np.float32)
        if xywh.shape[-1] != 4:
            raise DetectorGateError("RF-DETR ONNX dets output must contain cxcywh boxes")
        xyxy = np.stack(
            (
                (xywh[:, 0] - xywh[:, 2] / 2.0) * width,
                (xywh[:, 1] - xywh[:, 3] / 2.0) * height,
                (xywh[:, 0] + xywh[:, 2] / 2.0) * width,
                (xywh[:, 1] + xywh[:, 3] / 2.0) * height,
            ),
            axis=-1,
        )
        if masks is not None and masks.ndim == 5 and masks.shape[2] == 1:
            masks = masks[:, :, 0]
        if masks is not None and (masks.ndim != 4 or masks.shape[0] != 1 or masks.shape[1] != labels.shape[1]):
            raise DetectorGateError("RF-DETR ONNX returned incompatible segmentation masks")

        detections: list[dict[str, Any]] = []
        for query, (score_value, class_value, box_values) in enumerate(zip(scores, class_ids, xyxy)):
            score = float(score_value)
            class_id = int(class_value)
            if score < threshold or not 0 <= class_id < len(self.artifact.class_names):
                continue
            x0, y0, x1, y1 = (int(value) for value in box_values)
            x0, x1 = max(0, min(width, x0)), max(0, min(width, x1))
            y0, y1 = max(0, min(height, y0)), max(0, min(height, y1))
            if x1 <= x0 or y1 <= y0:
                continue
            mask = None if masks is None else np.asarray(masks[0, query] > 0, dtype=np.bool_).copy()
            detections.append(
                {
                    "box": [x0, y0, x1, y1],
                    "score": score,
                    "label": class_id,
                    "class_name": self.artifact.class_names[class_id],
                    "mask": mask,
                }
            )
        return detections


_ONNX_RUNNERS: dict[tuple[str, int, int, str], _OnnxRfdetrRunner] = {}
_ONNX_RUNNERS_LOCK = threading.Lock()


def _load_onnx_runner(artifact: DetectorArtifact, *, device: str = "cuda") -> _OnnxRfdetrRunner | None:
    if artifact.onnx_path is None:
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    path = Path(artifact.onnx_path)
    stat = path.stat()
    cache_key = (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size), str(device))
    with _ONNX_RUNNERS_LOCK:
        cached = _ONNX_RUNNERS.get(cache_key)
        if cached is not None:
            return cached

    available = set(ort.get_available_providers())
    if device.startswith("cuda"):
        providers: list[Any] = []
        if "TensorrtExecutionProvider" in available:
            providers.append(("TensorrtExecutionProvider", {"trt_engine_cache_enable": False}))
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        if not providers:
            raise DetectorGateError("ONNX Runtime has no CUDA or TensorRT provider; CPU RF-DETR fallback is disabled")
    else:
        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(str(path), providers=providers)
    active = tuple(session.get_providers())
    if device.startswith("cuda") and not any(
        provider in active for provider in ("TensorrtExecutionProvider", "CUDAExecutionProvider")
    ):
        raise DetectorGateError("ONNX Runtime did not activate a CUDA or TensorRT provider")
    backend = "rfdetr_trt" if active and active[0] == "TensorrtExecutionProvider" else "rfdetr_ort"
    runner = _OnnxRfdetrRunner(artifact, session, backend)
    with _ONNX_RUNNERS_LOCK:
        _ONNX_RUNNERS[cache_key] = runner
    return runner


def _find_artifact(root: Path, relative_path: str, fallback_names: tuple[str, ...]) -> Path | None:
    from nirmal.api.registry import restoration_artifact_candidates

    basename = Path(relative_path).name
    search_root = root.parent if root.is_file() else root
    candidates = [root] if root.is_file() and root.name == basename else []
    if not root.is_file():
        candidates.extend(restoration_artifact_candidates(root, relative_path))
    for name in fallback_names:
        candidate = Path(name)
        if candidate.is_absolute():
            candidates.append(candidate)
        else:
            candidates.extend(restoration_artifact_candidates(search_root, name))
    candidates.extend(restoration_artifact_candidates(search_root, basename))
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
        onnx_name = "detector-restore-b32-fp16.onnx"
    elif detector_id == "rfdetr-seg-medium":
        model = BY_ID.get("rfdetr-seg-medium")
        weight_name = "detector.safetensors"
        metadata_name = "detector.json"
        weight_fallbacks = ("ltx-v1.2/detector.safetensors",)
        metadata_fallbacks = ("ltx-v1.2/detector.json",)
        onnx_name = "detector-b32-fp16.onnx"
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
    onnx_spec = next((artifact for artifact in model.artifacts if artifact.name == onnx_name), None)
    onnx_path = _find_artifact(root, onnx_spec.relative_path, ()) if onnx_spec is not None else None
    if onnx_path is not None and onnx_spec is not None:
        if (
            onnx_spec.expected_bytes is not None
            and onnx_path.stat().st_size != onnx_spec.expected_bytes
        ) or (onnx_spec.sha256 and sha256_file(onnx_path) != onnx_spec.sha256):
            raise DetectorGateError("fine-tuned RF-DETR ONNX size or SHA-256 does not match the registry")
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
        onnx_path=str(onnx_path) if onnx_path is not None else None,
    )


class _WorkerRfdetrRunner:
    """Keep one verified LTX worker alive for the complete scanner run."""

    backend = "rfdetr_worker"

    def __init__(self, client: Any) -> None:
        self._session = client.persistent_session()
        try:
            self._daemon = self._session.__enter__()
        except BaseException:
            self._session = None
            raise

    def detect(self, frame_rgb: Any, *, threshold: float = 0.35) -> list[dict[str, Any]]:
        detections = self._daemon.detect_mosaic(frame_rgb, threshold=threshold)
        output: list[dict[str, Any]] = []
        for item in detections:
            if not isinstance(item, Mapping):
                raise DetectorGateError("RF-DETR worker returned an invalid detection entry")
            box = item.get("box")
            score = item.get("score")
            if (
                not isinstance(box, (list, tuple))
                or len(box) != 4
                or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in box)
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or not 0.0 <= float(score) <= 1.0
            ):
                raise DetectorGateError("RF-DETR worker returned an invalid detection box or score")
            output.append({"class_name": "mosaic", "score": float(score), "box": tuple(float(v) for v in box)})
        return output

    def close(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            session.__exit__(None, None, None)


def _load_worker_rfdetr_runner(
    local_runtime: Any,
    *,
    weights_root: str | Path,
    device: str,
) -> _WorkerRfdetrRunner | None:
    """Build the persistent local worker only when its interpreter is verified."""

    ltx_python = getattr(local_runtime, "ltx_python", None)
    ltx_client = getattr(local_runtime, "ltx_client", None)
    if not callable(ltx_python):
        return None
    try:
        python_executable = ltx_python()
    except Exception:
        return None
    if not python_executable:
        return None
    try:
        if callable(ltx_client):
            client = ltx_client(weights_root, str(python_executable))
        else:
            from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig

            client = LtxWorkerClient(
                LtxWorkerConfig(
                    enabled=True,
                    python_executable=python_executable,
                    weights_root=weights_root,
                    device=device,
                )
            )
        return _WorkerRfdetrRunner(client)
    except Exception as exc:
        raise DetectorGateError(
            f"verified RF-DETR worker backend could not be constructed ({type(exc).__name__})"
        ) from exc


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
        self.detector_backend = str(getattr(model, "backend", "rfdetr_torch"))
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
        local_runtime: Any = None,
    ) -> "RfdetrDetector":
        artifact = inspect_rfdetr_artifact(weights_root, detector_id=detector_id)
        try:
            onnx_model = _load_onnx_runner(artifact, device=device)
        except Exception:
            onnx_model = None
        if onnx_model is not None:
            return cls(artifact, onnx_model, class_to_kind=class_to_kind, detector_id=detector_id)
        try:
            import torch
            from safetensors.torch import load_file
            from rfdetr import RFDETRSegMedium
        except ImportError as exc:
            worker_model = _load_worker_rfdetr_runner(
                local_runtime,
                weights_root=weights_root,
                device=device,
            )
            if worker_model is not None:
                try:
                    return cls(artifact, worker_model, class_to_kind=class_to_kind, detector_id=detector_id)
                except BaseException:
                    worker_model.close()
                    raise
            raise DetectorGateError(
                f"RF-DETR runtime dependency is unavailable ({type(exc).__name__}); "
                "no verified local worker backend is available"
            ) from exc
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

    def close(self) -> None:
        close = getattr(self._model, "close", None)
        if callable(close):
            close()

    def predict_raw(self, frame_index: int, image_rgb, *, threshold: float = 0.35) -> tuple[RawPrediction, ...]:
        if frame_index < 0 or not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("frame_index and threshold are invalid")
        if isinstance(self._model, _OnnxRfdetrRunner):
            return tuple(
                RawPrediction(
                    frame_index,
                    str(item["class_name"]),
                    float(item["score"]),
                    Box(*(float(value) for value in item["box"])),
                )
                for item in self._model.detect(frame_rgb, threshold=threshold)
            )
        if isinstance(self._model, _WorkerRfdetrRunner):
            worker_frame = image_rgb
            if getattr(getattr(image_rgb, "device", None), "type", None) == "cuda":
                import torch

                if image_rgb.dtype != torch.uint8 or image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
                    raise DetectorGateError("RF-DETR worker requires a CUDA HWC uint8 RGB frame")
                worker_frame = image_rgb.detach().to(device="cpu", non_blocking=False).contiguous().numpy()
            elif callable(getattr(image_rgb, "detach", None)):
                worker_frame = image_rgb.detach().to(device="cpu").contiguous().numpy()
            return tuple(
                RawPrediction(
                    frame_index,
                    str(item["class_name"]),
                    float(item["score"]),
                    Box(*(float(value) for value in item["box"])),
                )
                for item in self._model.detect(worker_frame, threshold=threshold)
            )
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


def _weight_roots(values: Any) -> tuple[Path, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, Path)):
        items = (values,)
    else:
        try:
            items = tuple(values)
        except TypeError:
            items = (values,)
    roots: list[Path] = []
    for item in items:
        if isinstance(item, (str, Path)):
            root = Path(item).expanduser()
            if root not in roots:
                roots.append(root)
    return tuple(roots)


def _mosaic_detections(predictions: Any) -> list[dict[str, Any]]:
    return [
        {
            "box": list(item["box"]),
            "score": float(item["score"]),
            "mask": item.get("mask"),
        }
        for item in predictions
        if str(item.get("class_name", "")).casefold() in {"mosaic", "face_mosaic"}
    ]


def detect_mosaic_regions_fast(
    frame_rgb: Any,
    *,
    weights_roots: Any,
    threshold: float = 0.35,
    worker_daemon: Any = None,
) -> dict[str, Any]:
    """Detect mosaic boxes and low-resolution masks through a verified fast backend.

    The returned mapping has ``detections`` (box, score and optional boolean
    mask) and ``detector_backend``. The preferred order is in-process ONNX
    with TensorRT/CUDA, the installed RF-DETR PyTorch API, then a persistent
    worker daemon. No unverified model or implicit CPU fallback is loaded.
    """
    frame = _rgb_u8_numpy(frame_rgb)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a finite number in [0, 1]")
    if not math.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be a finite number in [0, 1]")
    roots = _weight_roots(weights_roots)
    from importlib.util import find_spec

    onnx_available = find_spec("onnxruntime") is not None
    torch_api_available = find_spec("rfdetr") is not None

    # Use the separately pinned detector-v2 bundle first; the v4 selector is
    # retained as a compatible fallback for installations with only that row.
    if onnx_available:
        for detector_id in ("detector-v2", "rfdetr-seg-medium"):
            for root in roots:
                try:
                    artifact = inspect_rfdetr_artifact(root, detector_id=detector_id)
                    runner = _load_onnx_runner(artifact, device="cuda")
                    if runner is None:
                        continue
                    detections = _mosaic_detections(runner.detect(frame, threshold=float(threshold)))
                    return {"detections": detections, "detector_backend": runner.backend}
                except Exception:
                    continue

    if torch_api_available:
        for detector_id in ("detector-v2", "rfdetr-seg-medium"):
            for root in roots:
                try:
                    detector = RfdetrDetector.load_verified(root, device="cuda", detector_id=detector_id)
                    raw = detector.predict_raw(0, frame, threshold=float(threshold))
                    detections = [
                        {"box": [int(value) for value in (item.box.x0, item.box.y0, item.box.x1, item.box.y1)], "score": item.score, "mask": None}
                        for item in raw
                        if item.class_name.casefold() in {"mosaic", "face_mosaic"}
                    ]
                    return {"detections": detections, "detector_backend": detector.detector_backend}
                except Exception:
                    continue

    if worker_daemon is not None and callable(getattr(worker_daemon, "detect_mosaic", None)):
        try:
            detections = worker_daemon.detect_mosaic(frame, threshold=float(threshold))
            return {"detections": list(detections), "detector_backend": "rfdetr_worker"}
        except Exception:
            pass
    return {"detections": [], "detector_backend": "unavailable"}
