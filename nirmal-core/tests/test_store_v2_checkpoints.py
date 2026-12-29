from __future__ import annotations

import hashlib

import pytest
from nirmal.core import JobStore
from nirmal.core.checkpoints import (
    accepted_checkpoint_prefix,
    canonical_json,
    evaluate_checkpoint,
    identity_fingerprint,
    validate_rng_state,
)

IDENTITY = {
    "input_path": "C:\\media\\source.mkv",
    "input_content_hash": "1" * 64,
    "model_id": "fast-model",
    "model_revision": "r1",
    "artifact_sha256": ["2" * 64],
    "adapter_version": "adapter-1",
    "output_geometry": {"width": 640, "height": 360},
    "temporal_stability": "off",
    "precision": "fp16",
    "device": "cuda:0",
    "tile_settings": {"size": 128, "overlap": 16},
    "window_settings": {"frames": 32, "overlap": 4},
    "color_metadata": {"primaries": "bt709", "transfer": "bt709", "space": "bt709"},
    "window_range": {"start": 0, "end": 31},
    "pts": {"first": 0, "last": 31, "time_base_num": 1, "time_base_den": 25},
}


def _stored(root, window_index: int, *, identity: dict | None = None, output_name: str | None = None) -> dict:
    name = output_name or f"window-{window_index}.payload"
    payload = f"checkpoint payload {window_index}".encode()
    (root / name).write_bytes(payload)
    selected_identity = identity or IDENTITY
    return {
        "window_index": window_index,
        "identity_json": canonical_json(selected_identity),
        "identity_fingerprint": identity_fingerprint(selected_identity),
        "output_relpath": name,
        "output_sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_checkpoint_acceptance_uses_canonical_identity_and_real_file_hash(tmp_path):
    record = _stored(tmp_path, 0)
    assert evaluate_checkpoint(record, IDENTITY, tmp_path).accepted
    assert identity_fingerprint(IDENTITY) == identity_fingerprint(dict(reversed(list(IDENTITY.items()))))


@pytest.mark.parametrize("field", list(IDENTITY))
def test_each_checkpoint_identity_field_mismatch_is_rejected(tmp_path, field):
    record = _stored(tmp_path, 0)
    expected = {**IDENTITY, field: {"changed": True}}
    decision = evaluate_checkpoint(record, expected, tmp_path)
    assert not decision.accepted
    assert decision.reason_code == "checkpoint_identity_mismatch"


def test_checkpoint_rejects_escaping_paths_symlinks_and_tampered_outputs(tmp_path):
    escape = _stored(tmp_path, 0)
    escape["output_relpath"] = "../outside.payload"
    decision = evaluate_checkpoint(escape, IDENTITY, tmp_path)
    assert not decision.accepted
    assert decision.reason_code == "checkpoint_identity_mismatch"

    record = _stored(tmp_path, 1)
    path = tmp_path / record["output_relpath"]
    path.write_bytes(b"modified payload")
    decision = evaluate_checkpoint(record, IDENTITY, tmp_path)
    assert not decision.accepted
    assert decision.reason_code == "checkpoint_identity_mismatch"

    external = tmp_path.parent / "checkpoint-target.payload"
    external.write_bytes(b"target")
    link = tmp_path / "link.payload"
    try:
        link.symlink_to(external)
    except OSError as exc:
        pytest.skip(str(exc))
    link_record = {
        "identity_json": canonical_json(IDENTITY),
        "identity_fingerprint": identity_fingerprint(IDENTITY),
        "output_relpath": "link.payload",
        "output_sha256": hashlib.sha256(b"target").hexdigest(),
    }
    decision = evaluate_checkpoint(link_record, IDENTITY, tmp_path)
    assert not decision.accepted
    assert decision.reason_code == "checkpoint_identity_mismatch"


def test_resume_uses_only_the_longest_contiguous_accepted_prefix(tmp_path):
    first = _stored(tmp_path, 0)
    second = _stored(tmp_path, 1)
    second["output_sha256"] = "f" * 64
    third = _stored(tmp_path, 2)
    assert [row["window_index"] for row in accepted_checkpoint_prefix([third, first, second], IDENTITY, tmp_path)] == [0]
    assert accepted_checkpoint_prefix([first, third], IDENTITY, tmp_path) == [first]


def test_rng_state_is_json_only_and_bounded():
    assert validate_rng_state({"seed": 12, "state": [1, 2, 3]}) == '{"seed":12,"state":[1,2,3]}'
    with pytest.raises(ValueError, match="JSON-compatible"):
        validate_rng_state(object())
    with pytest.raises(ValueError, match="64 KiB"):
        validate_rng_state("x" * (64 * 1024))


def test_checkpoint_rows_persist_canonical_identity_rng_and_fingerprint(tmp_path):
    root = tmp_path / "temp"
    root.mkdir()
    payload = b"checkpoint test payload"
    (root / "window.bin").write_bytes(payload)
    batch_id = "00000000-0000-4000-8000-000000000010"
    job_id = "00000000-0000-4000-8000-000000000011"
    request = {
        "sources": [{"kind": "file", "path": "C:\\source.mkv"}],
        "mode": "upscale_only",
        "upscale": {"model_id": "fast-model", "segmentation": {"enabled": "auto"}},
        "output": {"output_root": str(tmp_path), "temp_root": str(root)},
    }
    with JobStore(tmp_path / "checkpoints.sqlite3") as store:
        store.create_v2_batch(batch_id, request, [{
            "input": "C:\\source.mkv", "size_bytes": 10, "mtime_ns": 20, "state": "queued", "job_id": job_id,
            "error": None, "output_path": str(tmp_path / "source.upscaled.mkv"), "probe": None,
        }])
        checkpoint = store.save_upscale_checkpoint(
            job_id,
            attempt=1,
            window_index=0,
            window_start=0,
            window_end=31,
            pts=0,
            time_base_num=1,
            time_base_den=25,
            identity=IDENTITY,
            output_relpath="window.bin",
            output_sha256=hashlib.sha256(payload).hexdigest(),
            rng_state={"seed": 7, "cursor": [1, 2]},
        )
        assert checkpoint["identity_fingerprint"] == identity_fingerprint(IDENTITY)
        assert checkpoint["rng_state_json"] == '{"cursor":[1,2],"seed":7}'
        stored = store.list_upscale_checkpoints(job_id, 1)[0]
        assert evaluate_checkpoint(stored, IDENTITY, root).accepted
