from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter, ImageOps, JpegImagePlugin

from nirmal.restore import image_restorer as ir
from nirmal.restore.image_restorer import (
    SUPPORTED_IMAGE_EXTENSIONS,
    ImageRestoreConfig,
    is_supported_image_path,
    main,
    restore_image,
)
from nirmal.restore.multi_specialist import (
    FrameRegions,
    MultiSpecialistConfig,
    MultiSpecialistOrchestrator,
    RegionPlan,
    union_mask_for_frame,
)
from nirmal.scanner.multi_pattern import MultiPatternScanner
from nirmal.scanner.types import Box, Detection


PKG_ROOT = Path(__file__).resolve().parents[1]
H, W = 360, 480
BOX = (120, 80, 300, 240)  # x0, y0, x1, y1 (half-open)


# ---------------------------------------------------------------- fixtures / fakes


def _texture(seed: int = 3, h: int = H, w: int = W) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _clean_photo(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.indices((H, W))
    base = np.stack([(x * 255 // W), (y * 255 // H), ((x + y) % 256)], -1).astype(np.float32)
    return np.clip(base + rng.normal(0, 18, (H, W, 1)), 0, 255).astype(np.uint8)


def _pixelate(img: np.ndarray, box: tuple[int, int, int, int], block: int = 16) -> np.ndarray:
    x0, y0, x1, y1 = box
    small = Image.fromarray(img[y0:y1, x0:x1]).resize(
        ((x1 - x0) // block, (y1 - y0) // block), Image.BOX
    )
    out = img.copy()
    out[y0:y1, x0:x1] = np.asarray(small.resize((x1 - x0, y1 - y0), Image.NEAREST))
    return out


def _gaussian_blur(img: np.ndarray, box: tuple[int, int, int, int], radius: int = 9) -> np.ndarray:
    x0, y0, x1, y1 = box
    blurred = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius)))
    out = img.copy()
    out[y0:y1, x0:x1] = blurred[y0:y1, x0:x1]
    return out


def _brighten(frame: np.ndarray) -> np.ndarray:
    return np.clip(frame.astype(np.int16) + 60, 0, 255).astype(np.uint8)


class _FixedScanner:
    """Stands in for MultiPatternScanner when a test needs exact detections."""

    def __init__(self, detections: tuple[Detection, ...] = ()) -> None:
        self._detections = detections
        self.calls: list[tuple[int, tuple[int, ...], float]] = []

    def detect(self, frame_index, image_rgb, *, threshold=0.35):
        self.calls.append((frame_index, tuple(image_rgb.shape), threshold))
        return self._detections


class _RecordingRestorer:
    """Specialist double that records routed kinds and returns a whole-frame edit."""

    def __init__(self, transform=_brighten) -> None:
        self._transform = transform
        self.kinds: list[str] = []

    def restore_batch(self, frames, *, regions, kind, cancel_check=None):
        self.kinds.append(kind)
        return [self._transform(frame) for frame in frames]

    @property
    def called(self) -> bool:
        return bool(self.kinds)


class _ExplodingOrchestrator:
    def restore_frames_to_sink(self, frames, regions, frame_sink, **_kwargs):
        raise AssertionError("clean images must not reach the specialist orchestrator")


class _ZeroFrameOrchestrator:
    def restore_frames_to_sink(self, frames, regions, frame_sink, **_kwargs):
        frame_sink(0, frames[0])
        return {"frames_written": 0, "performance_mode": "turbo_trt"}


def _orchestrator(*, body=None, face=None, blur=None) -> MultiSpecialistOrchestrator:
    return MultiSpecialistOrchestrator(
        MultiSpecialistConfig(device="cpu", performance_mode="turbo_trt", unified_ltx_subject=False),
        body_restorer=body,
        face_restorer=face,
        blur_restorer=blur,
        memory_cleanup_hook=lambda: None,
    )


def _detection(kind: str, box: tuple[int, int, int, int], score: float = 0.9) -> Detection:
    x0, y0, x1, y1 = box
    return Detection(0, kind, score, Box(float(x0), float(y0), float(x1), float(y1)))


def _save_rgb(path: Path, array: np.ndarray, **kwargs) -> Path:
    Image.fromarray(array).save(path, **kwargs)
    return path


def _read(path: Path) -> tuple[np.ndarray, np.ndarray | None, str]:
    with Image.open(path) as opened:
        fmt = opened.format
        has_alpha = opened.mode in {"RGBA", "LA"}
        pixels = np.array(opened.convert("RGBA" if has_alpha else "RGB"))
    return pixels[..., :3], (pixels[..., 3] if has_alpha else None), fmt


def _outside_diff(out_rgb: np.ndarray, src_rgb: np.ndarray, regions: tuple[RegionPlan, ...]) -> int:
    mask = union_mask_for_frame(src_rgb.shape[1], src_rgb.shape[0], FrameRegions(0, regions))
    diff = np.abs(out_rgb.astype(np.int16) - src_rgb.astype(np.int16)).max(axis=-1)
    return int(diff[~mask].max()) if (~mask).any() else 0


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


# ---------------------------------------------------------------- extension helper / config


@pytest.mark.parametrize("name", sorted(SUPPORTED_IMAGE_EXTENSIONS))
def test_supported_extensions_are_accepted_case_insensitively(name):
    assert is_supported_image_path(f"photo{name}")
    assert is_supported_image_path(f"photo{name.upper()}")
    assert is_supported_image_path(Path("dir") / f"photo{name}")


@pytest.mark.parametrize("name", ["clip.mp4", "anim.gif", "noext", "archive.png.zip"])
def test_unsupported_extensions_are_rejected(name):
    assert not is_supported_image_path(name)


def test_supported_extension_set_matches_spec():
    assert SUPPORTED_IMAGE_EXTENSIONS == frozenset(
        {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    )


def test_config_defaults_match_spec():
    cfg = ImageRestoreConfig()
    assert cfg.performance_mode == "turbo_trt"
    assert cfg.output_format == "lossless"
    assert cfg.detect_threshold == 0.35
    assert cfg.verify_outside_mask is True
    assert cfg.face_backend == "auto"
    assert cfg.face_identity_lock_enabled is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"performance_mode": "fast"},
        {"output_format": "lossy"},
        {"face_backend": "magic"},
        {"detect_threshold": float("nan")},
        {"detect_threshold": 1.5},
        {"detect_threshold": True},
        {"verify_outside_mask": 1},
        {"face_identity_lock_enabled": True},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ImageRestoreConfig(**kwargs)


def test_detection_box_is_rounded_outward_and_clamped():
    plan = ir._region_from_detection(
        Detection(0, "localized_blur", 0.7, Box(-3.2, 4.5, 50.1, 99.9)), width=40, height=40
    )
    assert plan is not None
    assert plan.box == (0, 4, 40, 40)
    assert plan.kind == "localized_blur"
    assert plan.confidence == pytest.approx(0.7)


def test_detection_fully_outside_frame_is_dropped():
    plan = ir._region_from_detection(
        Detection(0, "face_mosaic", 0.9, Box(60.0, 60.0, 70.0, 70.0)), width=40, height=40
    )
    assert plan is None


# ---------------------------------------------------------------- decode


def test_exif_orientation_is_applied_before_detection(tmp_path):
    stored = _texture(seed=11, h=20, w=40)
    src = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise for display
    Image.fromarray(stored).save(src, format="JPEG", quality=100, exif=exif.tobytes())

    expected = np.asarray(ImageOps.exif_transpose(Image.open(src)).convert("RGB"))
    assert expected.shape == (40, 20, 3)

    decoded = ir._decode_image(src)
    assert decoded.rgb.shape == (40, 20, 3)
    np.testing.assert_array_equal(decoded.rgb, expected)

    scanner = _FixedScanner()
    result = restore_image(
        src, tmp_path / "out.png", scanner=scanner, orchestrator=_ExplodingOrchestrator()
    )
    assert (result.width, result.height) == (20, 40)
    assert scanner.calls[0][1] == (40, 20, 3)


def test_rgba_source_decodes_alpha_separately(tmp_path):
    rgb = _pixelate(_texture(), BOX)
    alpha = np.tile(np.linspace(0, 255, W, dtype=np.uint8), (H, 1))
    src = _save_rgb(tmp_path / "alpha.png", np.dstack((rgb, alpha)))

    decoded = ir._decode_image(src)
    assert decoded.rgb.shape == (H, W, 3)
    assert decoded.alpha is not None
    np.testing.assert_array_equal(decoded.alpha, alpha)
    np.testing.assert_array_equal(decoded.rgb, rgb)


@pytest.mark.parametrize("with_region", [False, True])
def test_rgba_alpha_survives_restoration_exactly(tmp_path, with_region):
    rgb = _pixelate(_texture(), BOX)
    alpha = np.random.default_rng(5).integers(0, 256, (H, W), dtype=np.uint8)
    src = _save_rgb(tmp_path / "alpha.png", np.dstack((rgb, alpha)))
    detections = (_detection("face_mosaic", BOX),) if with_region else ()
    orch = _orchestrator(face=_RecordingRestorer())

    result = restore_image(
        src, tmp_path / "out.png", scanner=_FixedScanner(detections), orchestrator=orch
    )

    out_rgb, out_alpha, fmt = _read(tmp_path / "out.png")
    assert fmt == "PNG"
    assert out_alpha is not None
    np.testing.assert_array_equal(out_alpha, alpha)
    assert result.clean_passthrough is (not with_region)
    assert result.outside_mask_exact_verified is True
    assert result.outside_mask_max_abs_diff == 0


def test_multi_frame_tiff_is_rejected(tmp_path):
    frames = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(3)]
    src = tmp_path / "pages.tif"
    frames[0].save(src, save_all=True, append_images=frames[1:])
    with pytest.raises(ValueError, match="multi-frame"):
        restore_image(src, tmp_path / "out.png", scanner=_FixedScanner())


def test_high_bit_depth_source_is_rejected_not_silently_quantized(tmp_path):
    src = tmp_path / "depth16.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint16)).save(src)
    with pytest.raises(ValueError, match="not supported"):
        restore_image(src, tmp_path / "out.png", scanner=_FixedScanner())
    assert not (tmp_path / "out.png").exists()


# ---------------------------------------------------------------- routing & exact preservation


def test_clean_image_skips_orchestrator_and_is_bit_exact(tmp_path):
    src = _save_rgb(tmp_path / "clean.png", _clean_photo())
    result = restore_image(
        src, tmp_path / "out.png", scanner=_FixedScanner(()), orchestrator=_ExplodingOrchestrator()
    )
    out_rgb, _, _ = _read(tmp_path / "out.png")
    np.testing.assert_array_equal(out_rgb, _read(src)[0])
    assert result.clean_passthrough is True
    assert result.regions == ()
    assert result.outside_mask_exact_verified is True
    assert result.outside_mask_max_abs_diff == 0
    assert set(result.stage_timings) == {"decode", "detect", "restore", "encode", "verify"}


@pytest.mark.parametrize("use_gpu", [False, True])
def test_real_scanner_clean_image_is_clean_passthrough(tmp_path, use_gpu):
    src = _save_rgb(tmp_path / "clean.png", _clean_photo())
    result = restore_image(
        src,
        tmp_path / "out.png",
        scanner=MultiPatternScanner(use_gpu=use_gpu),
        orchestrator=_ExplodingOrchestrator(),
    )
    assert result.clean_passthrough is True
    assert result.outside_mask_max_abs_diff == 0


@pytest.mark.parametrize("use_gpu", [False, True])
def test_pixelated_mosaic_routes_through_real_scanner_and_orchestrator(tmp_path, use_gpu):
    mosaic = _pixelate(_texture(), BOX)
    src = _save_rgb(tmp_path / "mosaic.png", mosaic)
    body, blur = _RecordingRestorer(), _RecordingRestorer()
    result = restore_image(
        src,
        tmp_path / "out.png",
        config=ImageRestoreConfig(performance_mode="turbo_trt"),
        scanner=MultiPatternScanner(use_gpu=use_gpu),
        orchestrator=_orchestrator(body=body, blur=blur, face=body),
    )

    assert result.clean_passthrough is False
    assert any(_iou(region.box, BOX) >= 0.8 for region in result.regions)
    assert body.called or blur.called
    out_rgb, _, fmt = _read(tmp_path / "out.png")
    assert fmt == "PNG"
    assert result.outside_mask_exact_verified is True
    assert result.outside_mask_max_abs_diff == 0
    x0, y0, x1, y1 = BOX
    assert not np.array_equal(out_rgb[y0:y1, x0:x1], mosaic[y0:y1, x0:x1])


@pytest.mark.parametrize("use_gpu", [False, True])
def test_gaussian_blur_routes_to_blur_restorer_with_exact_outside_mask(tmp_path, use_gpu):
    blurred = _gaussian_blur(_texture(), BOX)
    src = _save_rgb(tmp_path / "blur.png", blurred)
    body, blur = _RecordingRestorer(), _RecordingRestorer()
    result = restore_image(
        src,
        tmp_path / "out.png",
        scanner=MultiPatternScanner(use_gpu=use_gpu),
        orchestrator=_orchestrator(body=body, blur=blur, face=body),
    )

    blur_regions = [r for r in result.regions if r.kind == "localized_blur"]
    assert any(_iou(r.box, BOX) >= 0.8 for r in blur_regions)
    assert "localized_blur" in blur.kinds
    assert result.outside_mask_max_abs_diff == 0
    out_rgb, _, _ = _read(tmp_path / "out.png")
    assert _outside_diff(out_rgb, blurred, result.regions) == 0


def test_face_mosaic_routes_only_to_face_restorer(tmp_path):
    mosaic = _pixelate(_texture(), BOX)
    src = _save_rgb(tmp_path / "face.png", mosaic)
    body, face, blur = _RecordingRestorer(), _RecordingRestorer(), _RecordingRestorer()
    result = restore_image(
        src,
        tmp_path / "out.png",
        scanner=_FixedScanner((_detection("face_mosaic", BOX),)),
        orchestrator=_orchestrator(body=body, face=face, blur=blur),
    )

    assert face.kinds == ["face_mosaic"]
    assert body.kinds == [] and blur.kinds == []
    assert [r.kind for r in result.regions] == ["face_mosaic"]
    assert result.regions[0].box == BOX
    assert result.outside_mask_exact_verified is True
    assert result.outside_mask_max_abs_diff == 0


def test_misbehaving_restorer_cannot_change_pixels_outside_the_mask(tmp_path):
    mosaic = _pixelate(_texture(), BOX)
    src = _save_rgb(tmp_path / "rogue.png", mosaic)
    rogue = _RecordingRestorer(transform=lambda frame: np.full_like(frame, 255))
    result = restore_image(
        src,
        tmp_path / "out.png",
        scanner=_FixedScanner((_detection("face_mosaic", BOX),)),
        orchestrator=_orchestrator(face=rogue),
    )

    out_rgb, _, _ = _read(tmp_path / "out.png")
    assert _outside_diff(out_rgb, mosaic, result.regions) == 0
    x0, y0, x1, y1 = BOX
    assert np.all(out_rgb[y0:y1, x0:x1] == 255)
    assert result.outside_mask_max_abs_diff == 0


def test_orchestrator_frame_count_mismatch_fails_loudly(tmp_path):
    src = _save_rgb(tmp_path / "x.png", _pixelate(_texture(), BOX))
    with pytest.raises(RuntimeError, match="expected exactly 1"):
        restore_image(
            src,
            tmp_path / "out.png",
            scanner=_FixedScanner((_detection("face_mosaic", BOX),)),
            orchestrator=_ZeroFrameOrchestrator(),
        )
    assert not (tmp_path / "out.png").exists()


def test_identity_lock_without_explicit_orchestrator_is_refused(tmp_path):
    src = _save_rgb(tmp_path / "x.png", _pixelate(_texture(), BOX))
    cfg = ImageRestoreConfig(face_identity_lock_enabled=True, allow_non_commercial_identity_models=True)
    with pytest.raises(ValueError, match="face_identity_refiner"):
        restore_image(
            src,
            tmp_path / "out.png",
            config=cfg,
            scanner=_FixedScanner((_detection("face_mosaic", BOX),)),
        )


def test_threshold_is_forwarded_to_scanner(tmp_path):
    src = _save_rgb(tmp_path / "clean.png", _clean_photo())
    scanner = _FixedScanner(())
    restore_image(
        src,
        tmp_path / "out.png",
        config=ImageRestoreConfig(detect_threshold=0.6),
        scanner=scanner,
        orchestrator=_ExplodingOrchestrator(),
    )
    assert scanner.calls == [(0, (H, W, 3), 0.6)]


# ---------------------------------------------------------------- lossless output handling


def test_jpeg_source_writes_lossless_png_from_decoded_pixels(tmp_path):
    src = tmp_path / "source.jpg"
    Image.fromarray(_pixelate(_texture(), BOX)).save(src, format="JPEG", quality=90)
    seen_pixels = np.asarray(Image.open(src).convert("RGB"))

    result = restore_image(
        src,
        tmp_path / "out.png",
        scanner=_FixedScanner((_detection("face_mosaic", BOX),)),
        orchestrator=_orchestrator(face=_RecordingRestorer()),
    )

    out_rgb, _, fmt = _read(tmp_path / "out.png")
    assert fmt == "PNG"
    assert result.outside_mask_exact_verified is True
    assert _outside_diff(out_rgb, seen_pixels, result.regions) == 0


def test_lossless_mode_refuses_jpeg_output_and_writes_nothing(tmp_path):
    src = _save_rgb(tmp_path / "x.png", _texture())
    with pytest.raises(ValueError, match="JPEG output is lossy"):
        restore_image(src, tmp_path / "out.jpg", scanner=_FixedScanner())
    assert not (tmp_path / "out.jpg").exists()


def test_match_input_writes_q95_444_jpeg_and_reports_lossy_diff(tmp_path):
    src = _save_rgb(tmp_path / "x.png", _texture())
    result = restore_image(
        src,
        tmp_path / "out.jpg",
        config=ImageRestoreConfig(output_format="match_input"),
        scanner=_FixedScanner(()),
        orchestrator=_ExplodingOrchestrator(),
    )

    with Image.open(tmp_path / "out.jpg") as opened:
        assert opened.format == "JPEG"
        assert JpegImagePlugin.get_sampling(opened) == 0  # 4:4:4
    assert result.outside_mask_exact_verified is False
    assert result.outside_mask_max_abs_diff is not None and result.outside_mask_max_abs_diff > 0


def test_match_input_jpeg_refuses_alpha_sources(tmp_path):
    src = _save_rgb(tmp_path / "rgba.png", np.dstack((_texture(), np.full((H, W), 128, np.uint8))))
    with pytest.raises(ValueError, match="alpha"):
        restore_image(
            src,
            tmp_path / "out.jpg",
            config=ImageRestoreConfig(output_format="match_input"),
            scanner=_FixedScanner(),
        )


def test_webp_source_writes_lossless_webp(tmp_path):
    src = tmp_path / "source.webp"
    mosaic = _pixelate(_texture(), BOX)
    Image.fromarray(mosaic).save(src, format="WEBP", lossless=True)
    seen = np.asarray(Image.open(src).convert("RGB"))

    result = restore_image(
        src,
        tmp_path / "out.webp",
        scanner=_FixedScanner((_detection("face_mosaic", BOX),)),
        orchestrator=_orchestrator(face=_RecordingRestorer()),
    )

    out_rgb, _, fmt = _read(tmp_path / "out.webp")
    assert fmt == "WEBP"
    assert result.outside_mask_exact_verified is True
    assert _outside_diff(out_rgb, seen, result.regions) == 0


def test_existing_output_is_never_overwritten(tmp_path):
    src = _save_rgb(tmp_path / "x.png", _texture())
    out = _save_rgb(tmp_path / "keep.png", np.zeros((4, 4, 3), np.uint8))
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        restore_image(src, out, scanner=_FixedScanner())
    assert out.read_bytes() == before


def test_same_input_and_output_path_is_rejected(tmp_path):
    src = _save_rgb(tmp_path / "x.png", _texture())
    with pytest.raises(ValueError, match="different files"):
        restore_image(src, src, scanner=_FixedScanner())


def test_unsupported_output_extension_is_rejected(tmp_path):
    src = _save_rgb(tmp_path / "x.png", _texture())
    with pytest.raises(ValueError, match="unsupported output extension"):
        restore_image(src, tmp_path / "out.gif", scanner=_FixedScanner())


def test_verification_failure_leaves_no_output_and_no_partial_file(tmp_path, monkeypatch):
    src = _save_rgb(tmp_path / "clean.png", _clean_photo())
    real_read = ir._read_pixels

    def corrupted(path):
        rgb, alpha = real_read(path)
        rgb = rgb.copy()
        rgb[0, 0, 0] ^= 1  # one outside-mask pixel
        return rgb, alpha

    monkeypatch.setattr(ir, "_read_pixels", corrupted)
    with pytest.raises(RuntimeError, match="outside-mask verification failed"):
        restore_image(src, tmp_path / "out.png", scanner=_FixedScanner(), orchestrator=_ExplodingOrchestrator())
    assert not (tmp_path / "out.png").exists()
    assert list(tmp_path.glob(".out.png.*.partial")) == []


def test_verification_can_be_disabled_and_reports_none(tmp_path):
    src = _save_rgb(tmp_path / "clean.png", _clean_photo())
    result = restore_image(
        src,
        tmp_path / "out.png",
        config=ImageRestoreConfig(verify_outside_mask=False),
        scanner=_FixedScanner(),
        orchestrator=_ExplodingOrchestrator(),
    )
    assert result.outside_mask_max_abs_diff is None
    assert result.outside_mask_exact_verified is False


def test_missing_input_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        restore_image(tmp_path / "missing.png", tmp_path / "out.png", scanner=_FixedScanner())


# ---------------------------------------------------------------- CLI


def test_cli_clean_image_reports_json_and_exits_zero(tmp_path, capsys):
    src = _save_rgb(tmp_path / "clean.png", _clean_photo())
    out = tmp_path / "out.png"
    code = main(["--input", str(src), "--output", str(out), "--mode", "turbo_trt"])
    assert code == 0
    stdout = capsys.readouterr().out
    # torch may print a CUDA-loading banner ahead of the JSON document.
    payload = json.loads(stdout[stdout.index("{"):])
    assert payload["clean_passthrough"] is True
    assert payload["outside_mask_exact_verified"] is True
    assert payload["outside_mask_max_abs_diff"] == 0
    assert out.exists()


def test_cli_reports_refused_output_on_stderr_with_exit_two(tmp_path, capsys):
    src = _save_rgb(tmp_path / "clean.png", _clean_photo())
    code = main(["--input", str(src), "--output", str(tmp_path / "out.jpg")])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_cli_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "--mode" in capsys.readouterr().out


def test_module_entry_point_runs_as_script(tmp_path):
    src = _save_rgb(tmp_path / "clean.png", _clean_photo())
    out = tmp_path / "out.png"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(PKG_ROOT), str(PKG_ROOT.parent), env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [
            sys.executable, "-m", "nirmal.restore.image_restorer",
            "--input", str(src), "--output", str(out), "--mode", "turbo_trt",
        ],
        cwd=str(PKG_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert payload["clean_passthrough"] is True
    assert out.exists()
