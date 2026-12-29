"""Read-only discovery of local Kukkiri weight files.

Nothing in this module writes, copies, renames, or deletes a file. Roots come only from
explicit arguments, the ``KUKKIRI_WEIGHTS_ROOT`` and ``NIRMAL_WEIGHTS_ROOTS`` environment
variables, or a ``documented_root`` the caller passes explicitly. No location is assumed by
default. Symlinks and Windows reparse points (junctions included) are rejected for every raw
component of a root and for every inventoried entry. Each directory is re-checked after it is
listed and before and after each file is hashed. Traversal uses an explicit stack, so
directory depth is limited only by ``max_depth``, never by the interpreter's recursion limit.
On Windows, each directory on the current path holds an open handle from the moment it is entered
until its whole subtree has been scanned. The handle is opened with ``FILE_SHARE_READ`` only, so
while it is held other processes cannot rename or delete that directory or open it for write,
which blocks replacing it with a junction or symlink. The lease does NOT stop other processes from
creating new entries inside a held directory: an entry created after its directory was listed is
not inventoried, and each listed entry is still checked by lstat and the reparse-point test before
use. Other platforms retain only the before/after identity checks. Files with a stable, nonzero
filesystem identity are inventoried once even when roots overlap. A filesystem reporting
``st_ino == 0`` cannot provide cross-root file deduplication.

Each recognized weight file is hashed locally with SHA-256 and compared against the SHA-256
values pinned in ``registry.py``. A match is labelled ``hash_matched_registry_pin`` when its bytes
match a registry pin, regardless of whether that pin has license evidence. The license field is
reported separately and is ``None`` unless every matching pin has the same complete, verified
license record. A byte-pin match does NOT verify upstream commit provenance or upstream license
text: the registry pins no upstream commit SHA and no upstream license-file hash. Files without a
matching hash are ``unverified``. Filenames and folder names never supply a license.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nirmal.api.registry import REGISTRY

DOCUMENTED_KUKKIRI_MODELS_ROOT = Path("F:/kukkiri/models")
# Opt-in only: pass ``documented_root=DOCUMENTED_KUKKIRI_ROOT`` to scan this location.
DOCUMENTED_KUKKIRI_ROOT = DOCUMENTED_KUKKIRI_MODELS_ROOT
RECOGNIZED_SUFFIXES: frozenset[str] = frozenset({".safetensors", ".pth", ".pt", ".ckpt", ".onnx", ".engine", ".ep"})
DEFAULT_MAX_DEPTH = 8

STATE_HASH_MATCHED_REGISTRY_PIN = "hash_matched_registry_pin"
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
    license_evidence: str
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
            license_id=artifact.license.license_id,
            license_label=artifact.license.license_label,
            license_status=artifact.license.status,
            license_evidence=artifact.license.evidence,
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
    """Match byte identity independently from the evidence for a license claim.

    ``hash_matched_registry_pin`` only says that the locally computed digest appears in the
    registry. ``license`` is populated only when every matching registry pin has one complete,
    verified license record. A hash match never verifies upstream revision provenance or license
    text.
    """
    matches = [
        pin for pin in pins
        if isinstance(pin.sha256, str)
        and len(pin.sha256) == 64
        and all(char in "0123456789abcdef" for char in pin.sha256)
        and pin.sha256 == sha256
    ]
    if not matches:
        return Classification(STATE_UNVERIFIED, ("no_pinned_hash",), None, ())

    pinned = tuple(
        {
            "model_id": pin.model_id,
            "version": pin.version,
            "artifact_name": pin.artifact_name,
            "pinned_relative_path": pin.relative_path,
            "license_id": pin.license_id,
            "license_label": pin.license_label,
            "license_status": pin.license_status,
            "license_evidence": pin.license_evidence,
        }
        for pin in matches
    )
    reasons: list[str] = []
    if any(type(pin.expected_bytes) is not int or pin.expected_bytes <= 0 for pin in matches):
        reasons.append("pinned_size_missing")
    if any(type(pin.expected_bytes) is int and pin.expected_bytes != size_bytes for pin in matches):
        reasons.append("pinned_size_mismatch")
    if any(
        not isinstance(pin.version, str) or pin.version.strip().casefold() in {"", "unknown", "none", "null", "n/a"}
        for pin in matches
    ):
        reasons.append("pinned_version_missing")
    if len({(pin.license_id, pin.license_label, pin.license_status) for pin in matches}) > 1:
        reasons.append("ambiguous_pinned_license")
    placeholders = {"", "unknown", "unverified", "none", "null", "n/a", "not established"}
    if any(
        pin.license_status != "verified"
        or not isinstance(pin.license_id, str)
        or pin.license_id.strip().casefold() in placeholders
        or not isinstance(pin.license_label, str)
        or pin.license_label.strip().casefold() in placeholders
        or not isinstance(pin.license_evidence, str)
        or pin.license_evidence.strip().casefold() in placeholders
        for pin in matches
    ):
        reasons.append("pinned_license_unverified")

    license_record: dict[str, Any] | None = None
    if not reasons:
        # All matches share one verified license identity (checked above).
        pin = matches[0]
        license_record = {
            "license_id": pin.license_id,
            "license_label": pin.license_label,
            "license_status": pin.license_status,
            "license_evidence": "; ".join(dict.fromkeys(match.license_evidence for match in matches if match.license_evidence)),
            "source": "pinned_registry",
        }
    return Classification(STATE_HASH_MATCHED_REGISTRY_PIN, tuple(reasons), license_record, pinned)


def discover_weights(
    explicit_roots: Iterable[str | os.PathLike[str]] = (),
    *,
    environ: Mapping[str, str] | None = None,
    documented_root: str | os.PathLike[str] | None = None,
    pins: Sequence[PinnedArtifact] | None = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> DiscoveryReport:
    """Inventory recognized weight files under configured roots without modifying anything.

    Roots are processed in this order: explicit arguments, ``KUKKIRI_WEIGHTS_ROOT``,
    ``NIRMAL_WEIGHTS_ROOTS`` (``os.pathsep`` separated), then ``documented_root`` when one is
    given and exists. No location is assumed by default; pass
    ``documented_root=DOCUMENTED_KUKKIRI_ROOT`` to opt in. Blank roots are ignored and duplicate
    roots are scanned once. ``max_depth`` (at least 1) bounds how many path components below a
    root a file may sit. Directories beyond that bound are reported as ``max_depth_exceeded``.
    """
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")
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
    if documented_root is not None:
        documented = os.fspath(documented_root)
        # os.path.lexists answers False for an embedded NUL, which would hide the root. Keep it so it is rejected.
        if "\x00" in documented or os.path.lexists(documented):
            requested.append(("documented", documented))

    statuses: list[RootStatus] = []
    candidates: list[WeightCandidate] = []
    rejected: list[RejectedEntry] = []
    seen: set[str] = set()
    seen_files: set[tuple[int, int]] = set()
    for source, configured in requested:
        if not configured.strip():
            continue
        try:
            key = os.path.normcase(os.path.abspath(configured))
            absolute, state, reason, identity = _check_root(configured)
        except ValueError:
            # The OS path APIs raise ValueError for an embedded NUL. Report the root; never raise.
            statuses.append(RootStatus(source, configured, ROOT_REJECTED, "invalid_path", None))
            continue
        if key in seen:
            continue
        seen.add(key)

        statuses.append(RootStatus(source, configured, state, reason, absolute))
        if state == ROOT_SCANNED and identity is not None:
            _scan_root(absolute, identity, max_depth, pin_set, candidates, rejected, seen_files)

    candidates.sort(key=lambda item: (item.root, item.relative_path))
    rejected.sort(key=lambda item: (item.root, item.relative_path))
    return DiscoveryReport(tuple(statuses), tuple(candidates), tuple(rejected))


def _is_link_like(st: os.stat_result) -> bool:
    """True for symlinks and every Windows reparse point (junctions, mount points, cloud placeholders)."""
    if stat.S_ISLNK(st.st_mode):
        return True
    return bool((getattr(st, "st_file_attributes", None) or 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _check_root(configured: str) -> tuple[str, str, str | None, tuple[int, int] | None]:
    """Validate one configured root. Returns ``(absolute, state, reason, identity)``.

    Each raw component is lstat-ed before any ``..`` is applied, so a link named earlier in the
    configured path cannot be hidden by a later ``..`` that lexically collapses back into a clean
    path. Ancestors of the normalized path are checked as well.
    """
    absolute = os.path.abspath(configured)
    raw = Path(os.path.join(os.getcwd(), configured))
    nodes: list[str] = []
    current = Path(raw.anchor)
    for part in raw.parts[1:]:
        current = current / part
        if part != "..":
            nodes.append(str(current))
    nodes.extend([absolute, *map(str, Path(absolute).parents)])

    identity: tuple[int, int] | None = None
    for node in nodes:
        try:
            st = os.lstat(node)
        except (FileNotFoundError, NotADirectoryError):
            return absolute, ROOT_MISSING, "not_found", None
        except OSError:
            return absolute, ROOT_REJECTED, "unreadable", None
        if _is_link_like(st):
            return absolute, ROOT_REJECTED, "reparse_point_in_root_path", None
        if node == absolute:
            if not stat.S_ISDIR(st.st_mode):
                return absolute, ROOT_REJECTED, "not_a_directory", None
            identity = (st.st_dev, st.st_ino)
    return absolute, ROOT_SCANNED, None, identity


def _is_within(root: str, path: str) -> bool:
    try:
        return os.path.commonpath([os.path.normcase(root), os.path.normcase(os.path.abspath(path))]) == os.path.normcase(root)
    except ValueError:
        return False


def _directory_problem(path: str, identity: tuple[int, int]) -> str | None:
    """Re-check a directory immediately before listing it. Returns a rejection reason, or None."""
    try:
        st = os.lstat(path)
    except OSError:
        return "unreadable_directory"
    if _is_link_like(st):
        return "reparse_point"
    if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != identity:
        return "changed_during_scan"
    return None


@contextmanager
def _hold_directory(path: str, identity: tuple[int, int]) -> Iterator[str | None]:
    """Pin a Windows directory against replacement or reparse mutation while it is scanned."""
    if os.name != "nt":
        yield None
        return

    import ctypes
    from ctypes import wintypes

    class _ByHandleFileInformation(ctypes.Structure):
        _fields_ = [
            ("attributes", wintypes.DWORD),
            ("creation_time", wintypes.FILETIME),
            ("last_access_time", wintypes.FILETIME),
            ("last_write_time", wintypes.FILETIME),
            ("volume_serial", wintypes.DWORD),
            ("file_size_high", wintypes.DWORD),
            ("file_size_low", wintypes.DWORD),
            ("number_of_links", wintypes.DWORD),
            ("file_index_high", wintypes.DWORD),
            ("file_index_low", wintypes.DWORD),
        ]

    class _FileIdInfo(ctypes.Structure):
        _fields_ = [("volume_serial", ctypes.c_ulonglong), ("file_id", ctypes.c_ubyte * 16)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    get_information = kernel32.GetFileInformationByHandle
    get_information.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ByHandleFileInformation))
    get_information.restype = wintypes.BOOL
    get_id_information = kernel32.GetFileInformationByHandleEx
    get_id_information.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.POINTER(_FileIdInfo),
        wintypes.DWORD,
    )
    get_id_information.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    # FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES. FILE_SHARE_READ permits scandir while denying
    # new write or delete access until enumeration and child traversal finish.
    handle = create_file(
        path,
        0x0001 | 0x0080,
        0x0001,
        None,
        3,  # OPEN_EXISTING
        0x02000000 | 0x00200000,  # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        None,
    )
    if handle == wintypes.HANDLE(-1).value:
        yield "unreadable_directory"
        return

    fd: int | None = None
    try:
        attributes = _ByHandleFileInformation()
        if not get_information(handle, ctypes.byref(attributes)):
            yield "unreadable_directory"
            return
        if attributes.attributes & _FILE_ATTRIBUTE_REPARSE_POINT:
            yield "reparse_point"
            return

        file_id = _FileIdInfo()
        if not get_id_information(handle, 18, ctypes.byref(file_id), ctypes.sizeof(file_id)):
            # Some filesystems lack FileIdInfo. Accept the legacy handle identity only when
            # Python's fstat on this same handle reports the same identity as the prior path stat.
            try:
                import msvcrt

                fd = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
                handle_stat = os.fstat(fd)
            except (OSError, OverflowError, ValueError):
                yield "unreadable_directory"
                return
            file_identity = (
                attributes.volume_serial,
                (attributes.file_index_high << 32) | attributes.file_index_low,
            )
            python_handle_identity = (handle_stat.st_dev, handle_stat.st_ino)
            if file_identity != python_handle_identity or python_handle_identity != identity:
                yield "changed_during_scan"
                return
        else:
            file_identity = (file_id.volume_serial, int.from_bytes(bytes(file_id.file_id), "little"))
            if file_identity != identity:
                yield "changed_during_scan"
                return

        if not attributes.attributes & 0x10:
            yield "changed_during_scan"
            return
        yield None
    finally:
        if fd is not None:
            os.close(fd)
        else:
            close_handle(handle)


@dataclass(slots=True)
class _DirectoryFrame:
    """A directory on the explicit scan stack. ``leases`` stays open until ``pending`` is exhausted."""

    path: str
    parts: tuple[str, ...]
    identity: tuple[int, int]
    leases: ExitStack
    pending: list[tuple[str, tuple[str, ...], tuple[int, int]]]


def _scan_root(
    root: str,
    root_identity: tuple[int, int],
    max_depth: int,
    pins: tuple[PinnedArtifact, ...],
    candidates: list[WeightCandidate],
    rejected: list[RejectedEntry],
    seen_files: set[tuple[int, int]],
) -> None:
    """Inventory one root depth-first with an explicit stack.

    The stack, not the call stack, carries the traversal, so directory depth is bounded only by
    ``max_depth``. A directory's lease is entered when it is pushed and released only after every
    descendant has been popped, so each ancestor stays pinned for its whole descendant scan.
    """
    stack: list[_DirectoryFrame] = []

    def scan_entries(frame: _DirectoryFrame, lease_problem: str | None) -> None:
        directory = frame.path
        identity = frame.identity
        parts = frame.parts
        dir_rel = "/".join(parts) or "."
        problem = lease_problem or _directory_problem(directory, identity)
        if problem is not None:
            rejected.append(RejectedEntry(root, dir_rel, problem))
            return
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError:
            rejected.append(RejectedEntry(root, dir_rel, "unreadable_directory"))
            return
        # The Windows handle blocks a swap during listing. Keep the identity check on every
        # platform to discard entries if a change was visible around enumeration.
        problem = _directory_problem(directory, identity)
        if problem is not None:
            rejected.append(RejectedEntry(root, dir_rel, problem))
            return

        children: list[tuple[str, tuple[str, ...], tuple[int, int]]] = []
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
                    children.append((path, rel_parts, (st.st_dev, st.st_ino)))
                else:
                    rejected.append(RejectedEntry(root, rel, "max_depth_exceeded"))
                continue
            if os.path.splitext(entry.name)[1].casefold() not in RECOGNIZED_SUFFIXES:
                continue
            if not stat.S_ISREG(st.st_mode):
                rejected.append(RejectedEntry(root, rel, "not_a_regular_file"))
                continue
            # st_ino 0 means the filesystem gives no file identity, so it cannot prove two paths are one file.
            file_key = (st.st_dev, st.st_ino)
            if st.st_ino and file_key in seen_files:
                rejected.append(RejectedEntry(root, rel, "already_inventoried"))
                continue
            # The parent remains pinned on Windows while the file is opened and read.
            guard = _directory_problem(directory, identity)
            if guard is not None:
                rejected.append(RejectedEntry(root, rel, guard))
                continue
            try:
                digest = _sha256_stable(path, st)
            except _ChangedDuringScan:
                rejected.append(RejectedEntry(root, rel, "changed_during_scan"))
                continue
            except OSError:
                rejected.append(RejectedEntry(root, rel, "unreadable_file"))
                continue
            guard = _directory_problem(directory, identity)
            if guard is not None:
                rejected.append(RejectedEntry(root, rel, guard))
                continue
            if st.st_ino:
                seen_files.add(file_key)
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

        # Listing order is kept and children are popped from the end, so the last name is scanned
        # first, matching the order of the recursive version this replaces.
        frame.pending.extend(children)

    def push(directory: str, parts: tuple[str, ...], identity: tuple[int, int]) -> None:
        frame = _DirectoryFrame(directory, parts, identity, ExitStack(), [])
        stack.append(frame)
        lease_problem = frame.leases.enter_context(_hold_directory(directory, identity))
        scan_entries(frame, lease_problem)

    try:
        push(root, (), root_identity)
        while stack:
            frame = stack[-1]
            if frame.pending:
                child_path, child_parts, child_identity = frame.pending.pop()
                push(child_path, child_parts, child_identity)
            else:
                stack.pop().leases.close()
    finally:
        # Reached on normal completion (already empty) and on any error, so no lease outlives the scan.
        while stack:
            stack.pop().leases.close()


def _sha256_stable(path: str, before: os.stat_result) -> str:
    """Stream-hash a file opened read-only, rejecting it if its identity, size, or mtime moves.

    Identity is checked on the opened handle before reading. Identity, size, and mtime are checked
    again on the handle after reading and on a fresh path lstat after that.
    """
    expected_identity = (before.st_dev, before.st_ino)
    expected_meta = (before.st_size, before.st_mtime_ns)
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino) != expected_identity:
            raise _ChangedDuringScan(path)
        while block := stream.read(_HASH_BLOCK_BYTES):
            digest.update(block)
        finished = os.fstat(stream.fileno())
    after = os.lstat(path)
    if _is_link_like(after):
        raise _ChangedDuringScan(path)
    for seen in (finished, after):
        if (seen.st_dev, seen.st_ino) != expected_identity or (seen.st_size, seen.st_mtime_ns) != expected_meta:
            raise _ChangedDuringScan(path)
    return digest.hexdigest()
