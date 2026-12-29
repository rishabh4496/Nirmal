from __future__ import annotations

import hashlib
import os
import sys
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from nirmal.subtitles import (
    SubtitleCue,
    SubtitleEngineError,
    engine_status,
    format_srt,
    generate_subtitles,
    task_for_language,
)
from nirmal.subtitles import engine


def test_task_for_language_transcribes_english_and_translates_other_languages() -> None:
    assert task_for_language("en") == "transcribe"
    assert task_for_language("EN-us") == "transcribe"
    assert task_for_language("fr") == "translate"
    assert task_for_language("zh_Hant") == "translate"
    with pytest.raises(ValueError, match="source language"):
        task_for_language(" ")


def test_format_srt_numbers_nonempty_cues_and_preserves_timing_and_lines() -> None:
    value = format_srt(
        [
            SubtitleCue(0.0, 1.2344, " First line\r\nSecond line "),
            SubtitleCue(1.25, 1.25, "   "),
            SubtitleCue(3_661.9996, 3_663.0, "Later"),
        ]
    )

    assert value == (
        "1\n00:00:00,000 --> 00:00:01,234\nFirst line\nSecond line\n\n"
        "2\n01:01:02,000 --> 01:01:03,000\nLater\n"
    )


@pytest.mark.parametrize(
    "cue",
    [
        SubtitleCue(-0.1, 1.0, "negative"),
        SubtitleCue(2.0, 1.0, "reversed"),
        SubtitleCue(float("nan"), 1.0, "nan"),
        SubtitleCue(0.0, float("inf"), "infinite"),
    ],
)
def test_format_srt_rejects_invalid_timing(cue: SubtitleCue) -> None:
    with pytest.raises(ValueError, match="timestamps"):
        format_srt([cue])


def test_engine_status_fails_closed_for_missing_model_without_loading_runtime(tmp_path: Path) -> None:
    status = engine_status(model_root=tmp_path, checkpoint=engine.CHECKPOINT, device="cpu")

    assert not status.available
    assert status.state == "unavailable"
    assert status.reason_code == "model_missing"
    assert status.revision == engine.UPSTREAM_REVISION


def test_engine_status_rejects_partial_checkpoint_without_inference(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / engine.CHECKPOINT
    checkpoint_dir.mkdir()
    (checkpoint_dir / "nirmal-revision.txt").write_text(
        f"{engine.UPSTREAM_REVISION}\n",
        encoding="utf-8",
    )

    status = engine_status(model_root=tmp_path, device="cpu")

    assert not status.available
    assert status.reason_code == "artifact_missing"


def test_engine_status_rejects_checkpoint_hash_mismatch(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / engine.CHECKPOINT
    checkpoint_dir.mkdir()
    (checkpoint_dir / "nirmal-revision.txt").write_text(engine.UPSTREAM_REVISION, encoding="utf-8")
    for filename, _ in engine._PINNED_FILE_SHA256:
        (checkpoint_dir / filename).write_bytes(b"not the pinned upstream file")

    status = engine_status(model_root=tmp_path, device="cpu")

    assert not status.available
    assert status.reason_code == "artifact_hash_mismatch"
    assert "README.md" in status.reason


def test_engine_status_rejects_unmanifested_runtime_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_dir = tmp_path / engine.CHECKPOINT
    checkpoint_dir.mkdir()
    (checkpoint_dir / "nirmal-revision.txt").write_text(engine.UPSTREAM_REVISION, encoding="utf-8")
    contents = {
        filename: f"pinned test data for {filename}".encode("ascii")
        for filename, _ in engine._PINNED_FILE_SHA256
    }
    for filename, content in contents.items():
        (checkpoint_dir / filename).write_bytes(content)
    monkeypatch.setattr(
        engine,
        "_PINNED_FILE_SHA256",
        tuple((filename, hashlib.sha256(content).hexdigest()) for filename, content in contents.items()),
    )
    (checkpoint_dir / "preprocessor_config.json").write_text(
        '{"feature_size": 80}',
        encoding="utf-8",
    )

    status = engine_status(model_root=tmp_path, device="cpu")

    assert not status.available
    assert status.reason_code == "unmanifested_artifact"
    assert "preprocessor_config.json" in status.reason


def test_engine_status_reports_checkpoint_that_changes_during_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_dir = tmp_path / engine.CHECKPOINT
    checkpoint_dir.mkdir()
    (checkpoint_dir / "nirmal-revision.txt").write_text(engine.UPSTREAM_REVISION, encoding="utf-8")
    (checkpoint_dir / "README.md").write_text("checkpoint", encoding="utf-8")
    monkeypatch.setattr(engine, "_PINNED_FILE_SHA256", (("README.md", "0" * 64),))

    observed_times = 0

    def changing_identity(path: Path) -> tuple[Path, int, int, int | None, int, int]:
        nonlocal observed_times
        observed_times += 1
        info = path.stat()
        return (path.resolve(strict=True), info.st_size, observed_times, None, info.st_dev, info.st_ino)

    monkeypatch.setattr(engine, "_file_identity", changing_identity)

    status = engine_status(model_root=tmp_path, device="cpu")

    assert status.reason_code == "artifact_changed"


def test_engine_status_reuses_and_invalidates_checkpoint_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_dir = tmp_path / engine.CHECKPOINT
    checkpoint_dir.mkdir()
    (checkpoint_dir / "nirmal-revision.txt").write_text(engine.UPSTREAM_REVISION, encoding="utf-8")
    (checkpoint_dir / ".gitattributes").write_text("* text=auto\n", encoding="utf-8")
    contents = {
        filename: f"pinned test data for {filename}".encode("ascii")
        for filename, _ in engine._PINNED_FILE_SHA256
    }
    for filename, content in contents.items():
        (checkpoint_dir / filename).write_bytes(content)
    expected_hashes = {
        filename: hashlib.sha256(content).hexdigest()
        for filename, content in contents.items()
    }
    monkeypatch.setattr(
        engine,
        "_PINNED_FILE_SHA256",
        tuple((filename, expected_hashes[filename]) for filename, _ in engine._PINNED_FILE_SHA256),
    )

    def package_version(name: str) -> str:
        return {
            "faster-whisper": engine.FASTER_WHISPER_VERSION,
            "ctranslate2": "test-version",
            "av": "test-version",
        }[name]

    monkeypatch.setattr(engine.importlib.metadata, "version", package_version)
    hash_calls: list[Path] = []
    sha256 = engine._sha256

    def counted_sha256(path: Path) -> str:
        hash_calls.append(path)
        return sha256(path)

    monkeypatch.setattr(engine, "_sha256", counted_sha256)

    first_status = engine_status(model_root=tmp_path, device="cpu")
    second_status = engine_status(model_root=tmp_path, device="cpu")
    assert first_status.available and second_status.available
    assert len(hash_calls) == len(contents)

    model_path = checkpoint_dir / "model.bin"
    initial_stat = model_path.stat()
    model_path.write_bytes(b"x" * len(contents["model.bin"]))
    os.utime(
        model_path,
        ns=(initial_stat.st_atime_ns, initial_stat.st_mtime_ns + 10_000_000_000),
    )
    changed_status = engine_status(model_root=tmp_path, device="cpu")
    assert changed_status.reason_code == "artifact_hash_mismatch"
    assert len(hash_calls) == len(contents) + 1

    contents["model.bin"] = model_path.read_bytes()
    expected_hashes["model.bin"] = hashlib.sha256(contents["model.bin"]).hexdigest()
    config_path = checkpoint_dir / "config.json"
    config_stat = config_path.stat()
    contents["config.json"] += b" with a changed size"
    config_path.write_bytes(contents["config.json"])
    os.utime(
        config_path,
        ns=(config_stat.st_atime_ns, config_stat.st_mtime_ns),
    )
    expected_hashes["config.json"] = hashlib.sha256(contents["config.json"]).hexdigest()
    monkeypatch.setattr(
        engine,
        "_PINNED_FILE_SHA256",
        tuple((filename, expected_hashes[filename]) for filename, _ in engine._PINNED_FILE_SHA256),
    )
    resized_status = engine_status(model_root=tmp_path, device="cpu")
    assert resized_status.available
    assert len(hash_calls) == len(contents) + 2


def test_checkpoint_hash_cache_stays_within_its_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_CHECKPOINT_HASH_CACHE_LIMIT", 2)
    engine._CHECKPOINT_HASH_CACHE.clear()
    try:
        paths = [tmp_path / f"artifact-{index}" for index in range(3)]
        for index, path in enumerate(paths):
            path.write_bytes(f"artifact {index}".encode("ascii"))
            assert engine._cached_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()

        assert len(engine._CHECKPOINT_HASH_CACHE) <= 2
    finally:
        engine._CHECKPOINT_HASH_CACHE.clear()


@pytest.mark.parametrize(
    ("detected_language", "translated"),
    [("fr-FR", True), ("en-US", False)],
)
def test_generation_uses_one_auto_detecting_translation_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    detected_language: str,
    translated: bool,
) -> None:
    source = tmp_path / "source.mkv"
    source.write_bytes(b"placeholder inspected by injected media probe")
    monkeypatch.setattr(engine, "_probe_media", lambda _source: engine._MediaStreams(1, 0))
    monkeypatch.setattr(
        engine,
        "engine_status",
        lambda **_kwargs: SimpleNamespace(available=True, model_path=tmp_path, device="cpu"),
    )

    calls: list[tuple[str, dict[str, object]]] = []
    class SpyWhisperModel:
        def __init__(self, _model_path: str, **_kwargs: object) -> None:
            pass

        def transcribe(self, audio: str, **kwargs: object):
            calls.append((audio, kwargs))
            return iter(()), SimpleNamespace(
                language=detected_language,
                language_probability=0.97,
            )

    fake_runtime = ModuleType("faster_whisper")
    fake_runtime.WhisperModel = SpyWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_runtime)

    result = generate_subtitles(source, model_root=tmp_path, device="cpu")

    assert calls == [(str(source.resolve()), {"task": "translate"})]
    assert result.source_language == detected_language.lower()
    assert result.language_probability == 0.97
    assert result.translated_to_english is translated
    assert result.srt == ""


def test_existing_embedded_subtitles_skip_before_engine_readiness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mkv"
    source.write_bytes(b"placeholder inspected by injected media probe")
    monkeypatch.setattr(engine, "_probe_media", lambda _source: engine._MediaStreams(1, 1))
    monkeypatch.setattr(
        engine,
        "engine_status",
        lambda **_kwargs: pytest.fail("skip must happen before readiness or inference"),
    )

    result = generate_subtitles(source, model_root=tmp_path)

    assert result.status == "skipped_existing_subtitles"
    assert result.srt is None
    assert result.source_language is None


def test_generation_reports_audio_missing_without_attempting_model_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "silent.mkv"
    source.write_bytes(b"placeholder inspected by injected media probe")
    monkeypatch.setattr(engine, "_probe_media", lambda _source: engine._MediaStreams(0, 0))
    monkeypatch.setattr(
        engine,
        "engine_status",
        lambda **_kwargs: pytest.fail("audio validation must happen before readiness"),
    )

    with pytest.raises(SubtitleEngineError) as error:
        generate_subtitles(source, model_root=tmp_path)

    assert error.value.reason_code == "audio_stream_missing"


def test_faster_whisper_audio_decoder_accepts_pinned_pyav(tmp_path: Path) -> None:
    """Exercise faster-whisper's real PyAV decode call without model weights."""
    audio_module = pytest.importorskip("faster_whisper.audio")
    import numpy as np

    source = tmp_path / "decoder-smoke.wav"
    samples = np.zeros(16_000, dtype=np.int16)
    with wave.open(str(source), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(samples.tobytes())

    decoded = audio_module.decode_audio(str(source), sampling_rate=16_000)

    assert decoded.shape == (16_000,)
    assert np.isfinite(decoded).all()
