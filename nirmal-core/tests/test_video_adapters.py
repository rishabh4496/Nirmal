from __future__ import annotations

import hashlib
import json
import pickle
import struct
from pathlib import Path

import pytest

from nirmal.adapters.video import (
    ADAPTER_MANIFEST_VERSION,
    AdapterCompatibilityError,
    AdapterHashMismatchError,
    NemoAdapterRejectedError,
    UnsafeAdapterFormatError,
    UnsupportedModelFamilyError,
    VideoAdapterError,
    load_adapter_manifest,
    load_and_verify_adapter_stack,
    parse_adapter_manifest,
    reject_nemo_or_unknown_family,
    verify_adapter_stack,
)


def _write_safetensors(
    path: Path,
    *,
    tensors: dict[str, tuple[str, list[int], bytes]] | None = None,
    metadata: dict[str, str] | None = None,
) -> tuple[str, int]:
    """Write a tiny synthetic .safetensors fixture with no torch/safetensors dependency."""

    items = tensors or {
        "transformer.lora_a.weight": ("F32", [2], struct.pack("<2f", 1.0, 2.0)),
    }
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    payload = bytearray()
    for name, (dtype, shape, raw) in items.items():
        start = len(payload)
        payload.extend(raw)
        end = len(payload)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, end],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest(), len(blob)


def _base_model(
    *,
    model_id: str = "kiyo-ltx-v1.2",
    revision: str = "rev-2026-12-01",
    model_family: str = "ltx-2.5",
) -> dict[str, object]:
    return {
        "model_id": model_id,
        "revision": revision,
        "model_family": model_family,
    }


def _adapter_entry(
    path: Path,
    *,
    sha256: str,
    expected_bytes: int | None = None,
    adapter_id: str = "detail-lora",
    display_name: str = "Detail LoRA",
    model_family: str = "ltx-2.5",
    base_model: dict[str, object] | None = None,
    adapter_format: str = "lora",
    weight_format: str = "safetensors",
    weight: float = 0.8,
    enabled: bool = True,
    license_record: dict[str, object] | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "adapter_id": adapter_id,
        "display_name": display_name,
        "path": str(path),
        "sha256": sha256,
        "model_family": model_family,
        "base_model": base_model if base_model is not None else _base_model(model_family=model_family),
        "adapter_format": adapter_format,
        "weight_format": weight_format,
        "weight": weight,
        "enabled": enabled,
        "license": license_record
        if license_record is not None
        else {
            "license_id": "ltx-community-non-commercial",
            "status": "verified",
            "evidence": "Included test fixture license note",
            "source_url": "https://example.invalid/license",
        },
    }
    if expected_bytes is not None:
        entry["expected_bytes"] = expected_bytes
    return entry


def _manifest_dict(
    adapters: list[dict[str, object]],
    *,
    base_model: dict[str, object] | None = None,
    workflow: str = "video_restoration",
) -> dict[str, object]:
    return {
        "manifest_version": ADAPTER_MANIFEST_VERSION,
        "workflow": workflow,
        "base_model": base_model if base_model is not None else _base_model(),
        "adapters": adapters,
    }


def test_valid_ordered_stack_verifies_read_only_and_never_claims_loaded(tmp_path: Path) -> None:
    first_path = tmp_path / "01_detail.safetensors"
    second_path = tmp_path / "02_disabled.safetensors"
    third_path = tmp_path / "03_ic.safetensors"
    first_sha, first_size = _write_safetensors(
        first_path,
        metadata={"model_family": "ltx-2.5", "format": "pt"},
    )
    second_sha, second_size = _write_safetensors(second_path)
    third_sha, third_size = _write_safetensors(
        third_path,
        tensors={
            "blocks.0.attn.lora_a": ("BF16", [2, 2], b"\x00\x3c" * 4),
            "blocks.0.attn.lora_b": ("F16", [2], b"\x00\x3c" * 2),
        },
    )

    manifest_path = tmp_path / "stack.json"
    manifest_payload = _manifest_dict([
        _adapter_entry(
            first_path,
            sha256=first_sha.upper(),
            expected_bytes=first_size,
            adapter_id="first-detail",
            weight=0.75,
        ),
        _adapter_entry(
            second_path,
            sha256=second_sha,
            expected_bytes=second_size,
            adapter_id="second-disabled",
            enabled=False,
            license_record={
                "license_id": "unknown",
                "status": "unknown",
                "evidence": None,
                "source_url": None,
            },
        ),
        _adapter_entry(
            third_path,
            sha256=third_sha,
            expected_bytes=third_size,
            adapter_id="third-ic",
            adapter_format="ic_lora",
            weight=1.0,
        ),
    ])
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    descriptor = load_and_verify_adapter_stack(manifest_path, allowed_roots=[tmp_path])

    assert descriptor.weights_loaded is False
    assert descriptor.active is False
    assert descriptor.inference_backend_available is False
    assert descriptor.runtime_state == "validated_not_loaded"
    assert "isolated LTX worker boundary exists" in descriptor.runtime_reason
    assert "not connected to Stage 2 job processing" in descriptor.runtime_reason
    assert descriptor.local_training_available is False
    assert "32 GB+" in descriptor.local_training_reason
    assert [entry.order_index for entry in descriptor.adapters] == [0, 1, 2]
    assert [entry.spec.adapter_id for entry in descriptor.adapters] == [
        "first-detail",
        "second-disabled",
        "third-ic",
    ]
    assert descriptor.ordered_lora_paths() == (str(first_path.resolve()), str(third_path.resolve()))
    assert descriptor.path_strengths() == (
        (str(first_path.resolve()), 0.75),
        (str(third_path.resolve()), 1.0),
    )
    bindings = descriptor.lora_bindings()
    assert len(bindings) == 2
    assert bindings[0].adapter_id == "first-detail"
    assert bindings[0].order_index == 0
    assert bindings[0].as_path_strength() == (str(first_path.resolve()), 0.75)
    assert bindings[0].sha256 == first_sha
    assert bindings[0].base_model_id == "kiyo-ltx-v1.2"
    assert bindings[0].base_model_revision == "rev-2026-12-01"
    assert bindings[0].model_family == "ltx-2.5"
    assert bindings[0].license_id == "ltx-community-non-commercial"
    assert bindings[0].license_status == "verified"
    assert bindings[0].sd_ops_key is None
    assert bindings[1].adapter_id == "third-ic"
    assert bindings[1].order_index == 2
    assert bindings[1].adapter_format == "ic_lora"
    assert bindings[1].as_path_strength() == (str(third_path.resolve()), 1.0)
    assert descriptor.adapters[0].observed_sha256 == first_sha
    assert descriptor.adapters[0].safetensors.tensor_count == 1
    assert descriptor.adapters[2].safetensors.dtypes == ("BF16", "F16")
    assert descriptor.adapters[1].spec.license.status == "unknown"

    serialized = descriptor.to_dict()
    assert serialized["weights_loaded"] is False
    assert serialized["active"] is False
    assert serialized["runtime_state"] == "validated_not_loaded"
    assert serialized["local_training_available"] is False
    assert serialized["ordered_lora_paths"] == [str(first_path.resolve()), str(third_path.resolve())]
    assert serialized["lora_bindings"] == [binding.to_dict() for binding in bindings]
    assert all(item["weights_loaded"] is False and item["active"] is False for item in serialized["adapters"])
    assert json.loads(json.dumps(serialized)) == serialized


@pytest.mark.parametrize("family", ["nemo", "nemo-rl", "NeMo-Framework", "llm", "vlm", "automodel", "megatron"])
def test_rejects_nemo_and_llm_model_families(family: str) -> None:
    with pytest.raises(NemoAdapterRejectedError):
        reject_nemo_or_unknown_family(family)


@pytest.mark.parametrize("family", ["sdxl", "flux", "wan-2.1", "kiyo-v4", "unknown"])
def test_rejects_unknown_model_families(family: str) -> None:
    with pytest.raises(UnsupportedModelFamilyError):
        reject_nemo_or_unknown_family(family)


def test_rejects_nemo_workflow_and_nemo_metadata_inside_safetensors(tmp_path: Path) -> None:
    dummy = tmp_path / "a.safetensors"
    sha, size = _write_safetensors(dummy)
    with pytest.raises(NemoAdapterRejectedError):
        parse_adapter_manifest(
            _manifest_dict(
                [_adapter_entry(dummy, sha256=sha, expected_bytes=size)],
                workflow="nemo_rl_lora",
            )
        )

    nemo_file = tmp_path / "sneaky_nemo.safetensors"
    nemo_sha, nemo_size = _write_safetensors(
        nemo_file,
        metadata={"framework": "nvidia nemo rl", "policy.automodel_cfg": "lora_cfg"},
    )
    manifest = parse_adapter_manifest(
        _manifest_dict([_adapter_entry(nemo_file, sha256=nemo_sha, expected_bytes=nemo_size)])
    )
    with pytest.raises(NemoAdapterRejectedError):
        verify_adapter_stack(manifest, allowed_roots=[tmp_path])

    nemo_tensor_file = tmp_path / "sneaky_tensor.safetensors"
    t_sha, t_size = _write_safetensors(
        nemo_tensor_file,
        tensors={"policy.megatron_cfg.peft.lora_a": ("F32", [1], struct.pack("<f", 1.0))},
    )
    manifest2 = parse_adapter_manifest(
        _manifest_dict([_adapter_entry(nemo_tensor_file, sha256=t_sha, expected_bytes=t_size)])
    )
    with pytest.raises(NemoAdapterRejectedError):
        verify_adapter_stack(manifest2, allowed_roots=[tmp_path])


def test_rejects_pickle_and_non_safetensors_extensions(tmp_path: Path) -> None:
    for ext in (".pt", ".pth", ".bin", ".ckpt", ".pkl", ".nemo"):
        target = tmp_path / f"bad{ext}"
        target.write_bytes(b"placeholder")
        expected_exc = NemoAdapterRejectedError if ext == ".nemo" else UnsafeAdapterFormatError
        with pytest.raises(expected_exc):
            parse_adapter_manifest(
                _manifest_dict([_adapter_entry(target, sha256="0" * 64)])
            )

    disguised_pickle = tmp_path / "disguised.safetensors"
    payload = pickle.dumps({"unsafe": True})
    disguised_pickle.write_bytes(payload)
    manifest = parse_adapter_manifest(
        _manifest_dict([
            _adapter_entry(
                disguised_pickle,
                sha256=hashlib.sha256(payload).hexdigest(),
                expected_bytes=len(payload),
            )
        ])
    )
    with pytest.raises(UnsafeAdapterFormatError):
        verify_adapter_stack(manifest, allowed_roots=[tmp_path])


def test_rejects_hash_and_size_mismatches_and_corrupt_headers(tmp_path: Path) -> None:
    target = tmp_path / "adapter.safetensors"
    sha, size = _write_safetensors(target)

    bad_hash_manifest = parse_adapter_manifest(
        _manifest_dict([_adapter_entry(target, sha256="f" * 64, expected_bytes=size)])
    )
    with pytest.raises(AdapterHashMismatchError, match="SHA-256 mismatch"):
        verify_adapter_stack(bad_hash_manifest, allowed_roots=[tmp_path])

    bad_size_manifest = parse_adapter_manifest(
        _manifest_dict([_adapter_entry(target, sha256=sha, expected_bytes=size + 4)])
    )
    with pytest.raises(AdapterHashMismatchError, match="size mismatch"):
        verify_adapter_stack(bad_size_manifest, allowed_roots=[tmp_path])

    trailing = tmp_path / "trailing.safetensors"
    _write_safetensors(trailing)
    data = trailing.read_bytes() + b"\x00\x00"
    trailing.write_bytes(data)
    trailing_manifest = parse_adapter_manifest(
        _manifest_dict([_adapter_entry(trailing, sha256=hashlib.sha256(data).hexdigest())])
    )
    with pytest.raises(UnsafeAdapterFormatError, match="trailing"):
        verify_adapter_stack(trailing_manifest, allowed_roots=[tmp_path])


def test_rejects_base_model_revision_and_family_mismatches(tmp_path: Path) -> None:
    target = tmp_path / "adapter.safetensors"
    sha, size = _write_safetensors(target)

    with pytest.raises(AdapterCompatibilityError):
        parse_adapter_manifest(
            _manifest_dict(
                [_adapter_entry(target, sha256=sha, base_model=_base_model(revision="other-rev"))],
                base_model=_base_model(revision="rev-1"),
            )
        )

    for bad_rev in ("latest", "main", "auto", "unknown", "../rev-1"):
        with pytest.raises(AdapterCompatibilityError):
            parse_adapter_manifest(
                _manifest_dict(
                    [_adapter_entry(target, sha256=sha, base_model=_base_model(revision=bad_rev))],
                    base_model=_base_model(revision=bad_rev),
                )
            )

    mismatch_family_file = tmp_path / "family_mismatch.safetensors"
    f_sha, f_size = _write_safetensors(mismatch_family_file, metadata={"model_family": "ltx-2"})
    manifest = parse_adapter_manifest(
        _manifest_dict([_adapter_entry(mismatch_family_file, sha256=f_sha, expected_bytes=f_size)])
    )
    with pytest.raises(AdapterCompatibilityError):
        verify_adapter_stack(manifest, allowed_roots=[tmp_path])


def test_rejects_duplicate_entries_relative_paths_and_outside_allowed_root(tmp_path: Path) -> None:
    root_a = tmp_path / "allowed"
    root_b = tmp_path / "outside"
    root_a.mkdir()
    root_b.mkdir()
    target_a = root_a / "a.safetensors"
    target_b = root_b / "b.safetensors"
    sha_a, _ = _write_safetensors(target_a)
    sha_b, _ = _write_safetensors(target_b)

    with pytest.raises(VideoAdapterError, match="duplicate adapter_id"):
        parse_adapter_manifest(
            _manifest_dict([
                _adapter_entry(target_a, sha256=sha_a, adapter_id="dup"),
                _adapter_entry(target_b, sha256=sha_b, adapter_id="dup"),
            ])
        )

    with pytest.raises(UnsafeAdapterFormatError, match="absolute"):
        parse_adapter_manifest(
            _manifest_dict([_adapter_entry(Path("relative/a.safetensors"), sha256=sha_a)])
        )

    outside_manifest = parse_adapter_manifest(
        _manifest_dict([_adapter_entry(target_b, sha256=sha_b)])
    )
    with pytest.raises(UnsafeAdapterFormatError, match="outside"):
        verify_adapter_stack(outside_manifest, allowed_roots=[root_a])


def test_rejects_invalid_manifest_json_and_unverified_license_without_evidence(tmp_path: Path) -> None:
    manifest_file = tmp_path / "dup_keys.json"
    manifest_file.write_text('{"manifest_version": 1, "manifest_version": 1}', encoding="utf-8")
    with pytest.raises(UnsafeAdapterFormatError, match="Duplicate JSON key"):
        load_adapter_manifest(manifest_file)

    target = tmp_path / "a.safetensors"
    sha, _ = _write_safetensors(target)
    with pytest.raises(VideoAdapterError, match="license.evidence"):
        parse_adapter_manifest(
            _manifest_dict([
                _adapter_entry(
                    target,
                    sha256=sha,
                    license_record={
                        "license_id": "apache-2.0",
                        "status": "verified",
                        "evidence": None,
                    },
                )
            ])
        )
