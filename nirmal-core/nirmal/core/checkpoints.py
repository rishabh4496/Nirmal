"""Checkpoint identity and trust policy for future upscale runners."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any


@dataclass(frozen=True)
class TrustDecision:
    accepted: bool
    reason_code: str | None = None


def canonical_json(value: Any) -> str:
    _check_json_value(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def identity_fingerprint(identity: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(dict(identity)).encode("utf-8")).hexdigest()


def validate_rng_state(value: Any) -> str | None:
    if value is None:
        return None
    encoded = canonical_json(value)
    if len(encoded.encode("utf-8")) > 64 * 1024:
        raise ValueError("rng_state_json must not exceed 64 KiB")
    return encoded


def _check_json_value(value: Any) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _check_json_value(item)
        return
    raise ValueError("value must contain only JSON-compatible types")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _has_reparse_point(path: Path) -> bool:
    try:
        metadata = os.lstat(path)
    except OSError:
        return True
    return stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & 0x400)


def evaluate_checkpoint(stored: Mapping[str, Any] | Any, expected_identity: Mapping[str, Any], job_temp_root: str | Path) -> TrustDecision:
    """Accept only an exact identity match whose output remains trusted and intact."""
    try:
        if isinstance(stored, Mapping):
            identity_value = stored.get("identity_json")
            if isinstance(identity_value, str):
                stored_identity = json.loads(identity_value)
            elif isinstance(identity_value, Mapping):
                stored_identity = dict(identity_value)
            else:
                stored_identity = stored.get("identity")
            relative = stored.get("output_relpath")
            expected_hash = stored.get("output_sha256")
        else:
            identity_value = stored["identity_json"]
            stored_identity = json.loads(identity_value) if isinstance(identity_value, str) else identity_value
            relative = stored["output_relpath"]
            expected_hash = stored["output_sha256"]
        if not isinstance(stored_identity, Mapping) or canonical_json(dict(stored_identity)) != canonical_json(dict(expected_identity)):
            return TrustDecision(False, "checkpoint_identity_mismatch")
        if not isinstance(relative, str) or not relative:
            return TrustDecision(False, "checkpoint_identity_mismatch")
        lexical_relative = Path(relative)
        windows_relative = PureWindowsPath(relative)
        relative_parts = re.split(r"[\\/]", relative)
        if (
            lexical_relative.is_absolute()
            or lexical_relative.drive
            or lexical_relative.root
            or windows_relative.is_absolute()
            or windows_relative.drive
            or windows_relative.root
            or not lexical_relative.parts
            or any(part in {"", ".."} for part in relative_parts)
        ):
            return TrustDecision(False, "checkpoint_identity_mismatch")
        root = Path(job_temp_root).resolve(strict=True)
        candidate_lexical = root / lexical_relative
        try:
            candidate_lexical.relative_to(root)
        except ValueError:
            return TrustDecision(False, "checkpoint_identity_mismatch")
        cursor = candidate_lexical
        while True:
            if os.path.lexists(cursor) and _has_reparse_point(cursor):
                return TrustDecision(False, "checkpoint_identity_mismatch")
            if cursor == root or cursor.parent == cursor:
                break
            cursor = cursor.parent
        candidate = candidate_lexical.resolve(strict=True)
        try:
            candidate.relative_to(root)
        except ValueError:
            return TrustDecision(False, "checkpoint_identity_mismatch")
        if not candidate.is_file() or not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            return TrustDecision(False, "checkpoint_identity_mismatch")
        if _sha256(candidate) != expected_hash:
            return TrustDecision(False, "checkpoint_identity_mismatch")
        fingerprint = stored.get("identity_fingerprint") if isinstance(stored, Mapping) else stored["identity_fingerprint"]
        if fingerprint is not None and fingerprint != identity_fingerprint(expected_identity):
            return TrustDecision(False, "checkpoint_identity_mismatch")
        return TrustDecision(True)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return TrustDecision(False, "checkpoint_identity_mismatch")


def accepted_checkpoint_prefix(
    checkpoints: list[Mapping[str, Any]],
    expected_identity: Mapping[str, Any],
    job_temp_root: str | Path,
) -> list[Mapping[str, Any]]:
    """Return the contiguous accepted prefix, stopping permanently at a gap or reject."""
    accepted: list[Mapping[str, Any]] = []
    for expected_index, checkpoint in enumerate(sorted(checkpoints, key=lambda row: int(row.get("window_index", -1)))):
        if int(checkpoint.get("window_index", -1)) != expected_index:
            break
        if not evaluate_checkpoint(checkpoint, expected_identity, job_temp_root).accepted:
            break
        accepted.append(checkpoint)
    return accepted
