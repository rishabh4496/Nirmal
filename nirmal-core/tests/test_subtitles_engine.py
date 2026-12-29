from __future__ import annotations

import wave
from pathlib import Path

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
