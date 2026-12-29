"""Read-only discovery of local Kukkiri weight files.

Nothing in this module writes, copies, renames, or deletes a file. Roots come only from
explicit arguments, the ``KUKKIRI_WEIGHTS_ROOT`` and ``NIRMAL_WEIGHTS_ROOTS`` environment
variables, or the documented ``F:/kukkiri/models`` folder when it exists. Symlinks and
Windows reparse points (junctions included) are rejected for every component of a root
and for every inventoried entry, so an inventoried path never resolves outside its root.

Each recognized weight file is hashed locally with SHA-256. A candidate is ``verified``
only when its exact hash matches a repository-pinned artifact whose model carries verified
license evidence and a pinned version, and no other pin with that hash names a different
license. Everything else is ``unverified``. Filenames and folder names never supply a
license.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nirmal.api.registry import REGISTRY

DOCUMENTED_KUKKIRI_MODELS_ROOT = Path("F:/kukkiri/models")
RECOGNIZED_SUFFIXES: frozenset[str] = frozenset({".safetensors", ".pth", ".pt", ".ckpt", ".onnx", ".engine"})
DEFAULT_MAX_DEPTH = 8

STATE_VERIFIED = "verified"
STATE_UNVERIFIED = "unverified"

ROOT_SCANNED = "scanned"
ROOT_MISSING = "missing"
ROOT_REJECTED = "rejected"

_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_HASH_BLOCK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class PinnedArtifact:
    """One repository-pinned artifact identity. ``version`` is the registry's pinned release tag."""

    model_id: str
    version: str | None
    license_id: str | None
    license_label: str | None
    license_status: str
    artifact_name: str
    relative_path: str
    expected_bytes: int | None
    sha256: str


@dataclass(frozen=True, slots=True)
class Classification:
    state: str
    reasons: tuple[str, ...]
    license: dict[str, Any] | None
    pinned: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class RootStatus:
    source: str
    configured: str
    state: str
    reason: str | None
    root: str | None


@dataclass(frozen=True, slots=True)
class RejectedEntry:
    root: str
    relative_path: str
    reason: str


@dataclass(frozen=True, slots=True)
class WeightCandidate:
    root: str
    relative_path: str
    size_bytes: int
    sha256: str
    verification_state: str
    reasons: tuple[str, ...]
    license: dict[str, Any] | None
    pinned: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class DiscoveryReport:
    roots: tuple[RootStatus, ...]
    candidates: tuple[WeightCandidate, ...]
    rejected: tuple[RejectedEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "roots": [asdict(root) for root in self.roots],
            "candidates": [asdict(candidate) for candidate in self.candidates],
            "rejected": [asdict(entry) for entry in self.rejected],
        }


class _ChangedDuringScan(Exception):
    """The file's identity or metadata changed while it was being hashed."""


def pins_from_registry() -> tuple[PinnedArtifact, ...]:
    """Every artifact in the checked-in registry that pins a SHA-256."""
    return tuple(
        PinnedArtifact(
            model_id=model.model_id,
            version=model.version,
            license_id=model.license_id,
            license_label=model.license_label,
            license_status=model.license_status,
            artifact_name=artifact.name,
            relative_path=artifact.relative_path,
            expected_bytes=artifact.expected_bytes,
            sha256=artifact.sha256,
        )
        for model in REGISTRY
        for artifact in model.artifacts
        if artifact.sha256
    )


def classify_candidate(sha256: str, size_bytes: int, pins: Iterable[PinnedArtifact]) -> Classification:
    """Label a locally computed hash against pinned evidence. Never infers from names or folders."""
    matches = [pin for pin in pins if pin.sha256 == sha256]
    if not matches:
        return Classification(STATE_UNVERIFIED, ("no_pinned_hash",), None, ())

    pinned = tuple(
        {
            "model_id": pin.model_id,
            "version": pin.version,
            "artifact_name": pin.artifact_name,
            "pinned_relative_path": pin.relative_path,
            "license_id": pin.license_id,
            "license_status": pin.license_status,
        }
        for pin in matches
    )
    if len({(pin.license_id, pin.license_label, pin.license_status) for pin in matches}) > 1:
        return Classification(STATE_UNVERIFIED, ("ambiguous_pinned_license",), None, pinned)

    pin = matches[0]
    reasons: list[str] = []
    if pin.expected_bytes is not None and pin.expected_bytes != size_bytes:
        reasons.append("pinned_size_mismatch")
    if pin.license_status != "verified" or not pin.license_id:
        reasons.append("pinned_license_unverified")
    if not pin.version:
        reasons.append("pinned_version_missing")
    if reasons:
        return Classification(STATE_UNVERIFIED, tuple(reasons), None, pinned)

    license_record = {
        "license_id": pin.license_id,
        "license_label": pin.license_label,
        "license_status": pin.license_status,
        "source": "pinned_registry",
    }
    return Classification(STATE_VERIFIED, (), license_record, pinned)


def discover_weights(
    explicit_roots: Iterable[str | os.PathLike[str]] = (),
    *,
    environ: Mapping[str, str] | None = None,
    documented_root: str | os.PathLike[str] | None = DOCUMENTED_KUKKIRI_MODELS_ROOT,
    pins: Sequence[PinnedArtifact] | None = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> DiscoveryReport:
    """Inventory recognized weight files under configured roots without modifying anything.

    Roots are processed in this order: explicit arguments, ``KUKKIRI_WEIGHTS_ROOT``,
    ``NIRMAL_WEIGHTS_ROOTS`` (``os.pathsep`` separated), then ``documented_root`` when it
    exists. Duplicate roots are scanned once. Pass ``documented_root=None`` to disable it.
    ``max_depth`` bounds how many path components below a root a file may sit.
    """
    env = os.environ if environ is None else environ
    pin_set = pins_from_registry() if pins is None else tuple(pins)

    requested: list[tuple[str, str]] = [("explicit", os.fspath(root)) for root in explicit_roots]
    if env.get("KUKKIRI_WEIGHTS_ROOT"):
        requested.append(("environment:KUKKIRI_WEIGHTS_ROOT", env["KUKKIRI_WEIGHTS_ROOT"]))
    requested.extend(
        ("environment:NIRMAL_WEIGHTS_ROOTS", part)
        for part in env.get("NIRMAL_WEIGHTS_ROOTS", "").split(os.pathsep)
        if part
    )
    if documented_root is not None and os.path.lexists(os.fspath(documented_root)):
        requested.append(("documented", os.fspath(documented_root)))

    statuses: list[RootStatus] = []
    candidates: list[WeightCandidate] = []
    rejected: list[RejectedEntry] = []
    seen: set[str] = set()
    for source, configured in requested:
        absolute = os.path.abspath(configured)
        key = os.path.normcase(absolute)
        if key in seen:
            continue
        seen.add(key)

        state, reason = _check_root(absolute)
        statuses.append(RootStatus(source, configured, state, reason, absolute))
        if state == ROOT_SCANNED:
            _scan_root(absolute, max_depth, pin_set, candidates, rejected)

    candidates.sort(key=lambda item: (item.root, item.relative_path))
    rejected.sort(key=lambda item: (item.root, item.relative_path))
    return DiscoveryReport(tuple(statuses), tuple(candidates), tuple(rejected))


def _is_link_like(st: os.stat_result) -> bool:
    """True for symlinks and every Windows reparse point (junctions, mount points, cloud placeholders)."""
    if stat.S_ISLNK(st.st_mode):
        return True
    return bool((getattr(st, "st_file_attributes", None) or 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _check_root(absolute: str) -> tuple[str, str | None]:
    """Reject a root whose own path or any ancestor is a link, and require an existing directory."""
    for node in (absolute, *map(str, Path(absolute).parents)):
        try:
            st = os.lstat(node)
        except (FileNotFoundError, NotADirectoryError):
            return ROOT_MISSING, "not_found"
        except OSError:
            return ROOT_REJECTED, "unreadable"
        if _is_link_like(st):
            return ROOT_REJECTED, "reparse_point_in_root_path"
        if node == absolute and not stat.S_ISDIR(st.st_mode):
            return ROOT_MISSING, "not_a_directory"
    return ROOT_SCANNED, None


def _is_within(root: str, path: str) -> bool:
    try:
        return os.path.commonpath([os.path.normcase(root), os.path.normcase(os.path.abspath(path))]) == os.path.normcase(root)
    except ValueError:
        return False


def _scan_root(
    root: str,
    max_depth: int,
    pins: tuple[PinnedArtifact, ...],
    candidates: list[WeightCandidate],
    rejected: list[RejectedEntry],
) -> None:
    stack: list[tuple[str, tuple[str, ...]]] = [(root, ())]
    while stack:
        directory, parts = stack.pop()
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError:
            rejected.append(RejectedEntry(root, "/".join(parts) or ".", "unreadable_directory"))
            continue

        for entry in entries:
            rel_parts = (*parts, entry.name)
            rel = "/".join(rel_parts)
            path = os.path.join(directory, entry.name)
            try:
                st = os.lstat(path)
            except OSError:
                rejected.append(RejectedEntry(root, rel, "unreadable_entry"))
                continue
            if _is_link_like(st):
                rejected.append(RejectedEntry(root, rel, "reparse_point"))
                continue
            if not _is_within(root, path):
                rejected.append(RejectedEntry(root, rel, "path_escape"))
                continue
            if stat.S_ISDIR(st.st_mode):
                if len(rel_parts) < max_depth:
                    stack.append((path, rel_parts))
                continue
            if os.path.splitext(entry.name)[1].casefold() not in RECOGNIZED_SUFFIXES:
                continue
            if not stat.S_ISREG(st.st_mode):
                rejected.append(RejectedEntry(root, rel, "not_a_regular_file"))
                continue
            if len(rel_parts) > max_depth:
                continue
            try:
                digest = _sha256_stable(path, st)
            except _ChangedDuringScan:
                rejected.append(RejectedEntry(root, rel, "changed_during_scan"))
                continue
            except OSError:
                rejected.append(RejectedEntry(root, rel, "unreadable_file"))
                continue
            verdict = classify_candidate(digest, st.st_size, pins)
            candidates.append(
                WeightCandidate(
                    root=root,
                    relative_path=rel,
                    size_bytes=st.st_size,
                    sha256=digest,
                    verification_state=verdict.state,
                    reasons=verdict.reasons,
                    license=verdict.license,
                    pinned=verdict.pinned,
                )
            )


def _sha256_stable(path: str, before: os.stat_result) -> str:
    """Stream-hash a file opened read-only, rejecting it if its identity or metadata moves."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise _ChangedDuringScan(path)
        while block := stream.read(_HASH_BLOCK_BYTES):
            digest.update(block)
    after = os.lstat(path)
    if _is_link_like(after) or (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise _ChangedDuringScan(path)
    return digest.hexdigest()
