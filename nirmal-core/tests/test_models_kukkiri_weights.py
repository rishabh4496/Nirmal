"""Read-only Kukkiri weight discovery: root selection, hashing, pin classification, and link rejection."""

import hashlib
import inspect
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nirmal.models import (
    DOCUMENTED_KUKKIRI_MODELS_ROOT,
    DOCUMENTED_KUKKIRI_ROOT,
    PinnedArtifact,
    classify_candidate,
    discover_weights,
    pins_from_registry,
)
from nirmal.models import kukkiri_weights
from nirmal.models.kukkiri_weights import _ChangedDuringScan, _is_link_like, _is_within, _sha256_stable

HASH_MATCHED = "hash_matched_registry_pin"
REPO_ROOT = Path(__file__).resolve().parents[2]
SHA_ABC = hashlib.sha256(b"abc").hexdigest()


def _write(path: Path, data: bytes = b"abc") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _pin(sha256: str = SHA_ABC, **overrides) -> PinnedArtifact:
    fields = dict(
        model_id="test-model",
        version="v1",
        license_id="test-license",
        license_label="Test License",
        license_status="verified",
        artifact_name="weights.safetensors",
        relative_path="weights.safetensors",
        expected_bytes=3,
        sha256=sha256,
    )
    fields.update(overrides)
    return PinnedArtifact(**fields)


def _tree_snapshot(top: Path) -> dict[str, tuple]:
    snapshot: dict[str, tuple] = {}
    for dirpath, dirnames, filenames in os.walk(top):
        for name in dirnames + filenames:
            full = Path(dirpath) / name
            st = os.lstat(full)
            content = None
            if stat.S_ISREG(st.st_mode):
                content = hashlib.sha256(full.read_bytes()).hexdigest()
            snapshot[full.relative_to(top).as_posix()] = (stat.S_IFMT(st.st_mode), st.st_size, st.st_mtime_ns, content)
    return snapshot


def _make_junction(link: Path, target: Path) -> None:
    if sys.platform != "win32":
        pytest.skip("junctions are Windows-only")
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip(f"junction creation unavailable: {result.stdout}{result.stderr}")


def _make_link(link: Path, target: Path) -> None:
    """Symlink where the host allows it; otherwise a Windows junction for directories."""
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except OSError as exc:
        if sys.platform == "win32" and target.is_dir():
            _make_junction(link, target)
            return
        pytest.skip(f"symlink creation unavailable on this host: {exc}")


def _swap_on_recheck(monkeypatch, target: Path, replace) -> None:
    """Return ``replace(real_stat)`` for ``target`` from its second lstat onward (the first lstat is real)."""
    real_lstat = os.lstat
    target_key = os.path.normcase(str(target))
    calls = {"count": 0}

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(os.fspath(path)) == target_key:
            calls["count"] += 1
            if calls["count"] > 1:
                return replace(st)
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)


# --- root selection -------------------------------------------------------------------

def test_no_roots_configured_yields_empty_report():
    report = discover_weights(environ={}, documented_root=None, pins=())
    assert report.roots == ()
    assert report.candidates == ()
    assert report.rejected == ()


def test_roots_come_from_explicit_args_then_environment_and_dedupe(tmp_path):
    explicit = tmp_path / "explicit"
    kukkiri = tmp_path / "kukkiri"
    extra = tmp_path / "extra"
    for folder in (explicit, kukkiri, extra):
        folder.mkdir()
    environ = {
        "KUKKIRI_WEIGHTS_ROOT": str(kukkiri),
        "NIRMAL_WEIGHTS_ROOTS": os.pathsep.join([str(extra), str(kukkiri), ""]),
    }
    report = discover_weights([explicit, kukkiri], environ=environ, documented_root=None, pins=())
    assert [(root.source, Path(root.configured)) for root in report.roots] == [
        ("explicit", explicit),
        ("explicit", kukkiri),
        ("environment:NIRMAL_WEIGHTS_ROOTS", extra),
    ]
    assert all(root.state == "scanned" for root in report.roots)


def test_blank_roots_are_ignored_and_never_resolve_to_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "cwd.safetensors")  # would be inventoried if a blank root resolved to cwd
    environ = {"KUKKIRI_WEIGHTS_ROOT": " \t", "NIRMAL_WEIGHTS_ROOTS": os.pathsep.join(["", " "])}
    report = discover_weights(["", "   "], environ=environ, documented_root=None, pins=())
    assert report.roots == ()
    assert report.candidates == ()


def test_plain_discovery_assumes_no_documented_root(monkeypatch):
    requested: list[str] = []

    def spy_lexists(path):
        requested.append(os.fspath(path))
        return False

    monkeypatch.setattr(os.path, "lexists", spy_lexists)
    report = discover_weights(environ={}, pins=())
    assert report.roots == ()
    assert report.candidates == ()
    assert requested == []
    assert not [path for path in requested if path.replace("\\", "/").lower().startswith("f:")]


def test_documented_root_defaults_to_none_in_the_signature():
    assert inspect.signature(discover_weights).parameters["documented_root"].default is None


def test_documented_constant_is_an_explicit_opt_in_only(monkeypatch):
    assert DOCUMENTED_KUKKIRI_ROOT == DOCUMENTED_KUKKIRI_MODELS_ROOT == Path("F:/kukkiri/models")
    requested: list[str] = []

    def spy_lexists(path):
        requested.append(os.fspath(path))
        return False  # answer "absent" so the opt-in path never touches the real F: drive

    monkeypatch.setattr(os.path, "lexists", spy_lexists)
    report = discover_weights(environ={}, documented_root=DOCUMENTED_KUKKIRI_ROOT, pins=())
    assert requested == [os.fspath(DOCUMENTED_KUKKIRI_ROOT)]
    assert report.roots == ()


def test_documented_candidate_is_used_only_when_it_exists(tmp_path):
    missing = tmp_path / "no-such-models"
    absent = discover_weights(environ={}, documented_root=missing, pins=())
    assert absent.roots == ()

    present = tmp_path / "models"
    present.mkdir()
    included = discover_weights(environ={}, documented_root=present, pins=())
    assert [(root.source, Path(root.configured)) for root in included.roots] == [("documented", present)]


def test_missing_and_non_directory_roots_are_reported_not_raised(tmp_path):
    a_file = _write(tmp_path / "plain.txt")
    report = discover_weights(
        [tmp_path / "nope", a_file], environ={}, documented_root=None, pins=()
    )
    assert [(root.state, root.reason) for root in report.roots] == [
        ("missing", "not_found"),
        ("rejected", "not_a_directory"),
    ]
    assert report.candidates == ()


def test_link_before_dotdot_is_rejected_even_when_dotdot_collapses_to_a_clean_path(tmp_path):
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    _write(real / "models" / "inside.safetensors")  # physical target of link/../models
    work = tmp_path / "work"
    _write(work / "models" / "decoy.safetensors")  # what a lexical abspath of link/../models would scan
    link = work / "link"
    _make_link(link, real / "sub")

    report = discover_weights([link / ".." / "models"], environ={}, documented_root=None, pins=())
    assert [(root.state, root.reason) for root in report.roots] == [("rejected", "reparse_point_in_root_path")]
    assert report.candidates == ()


def test_max_depth_must_be_positive(tmp_path):
    with pytest.raises(ValueError):
        discover_weights([tmp_path], environ={}, documented_root=None, pins=(), max_depth=0)


# --- inventory and hashing ------------------------------------------------------------

def test_only_recognized_weight_files_are_inventoried(tmp_path):
    root = tmp_path / "models"
    for name in ("a.safetensors", "b.PTH", "c.pt", "d.ckpt", "e.onnx", "f.engine"):
        _write(root / name)
    for name in ("detector.json", "notes.txt", "pickle.pkl", "README.md"):
        _write(root / name)

    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert sorted(candidate.relative_path for candidate in report.candidates) == [
        "a.safetensors",
        "b.PTH",
        "c.pt",
        "d.ckpt",
        "e.onnx",
        "f.engine",
    ]


def test_candidate_reports_size_and_local_sha256_and_is_unverified_without_pin(tmp_path):
    root = tmp_path / "models"
    _write(root / "nested" / "weights.safetensors", b"abc")

    report = discover_weights([root], environ={}, documented_root=None, pins=())
    (candidate,) = report.candidates
    assert candidate.relative_path == "nested/weights.safetensors"
    assert candidate.size_bytes == 3
    assert candidate.sha256 == SHA_ABC
    assert candidate.verification_state == "unverified"
    assert candidate.reasons == ("no_pinned_hash",)
    assert candidate.license is None
    assert candidate.pinned == ()


def test_folder_and_filename_never_supply_a_license(tmp_path):
    root = tmp_path / "ltx-v1.2"
    _write(root / "detector.safetensors", b"abc")
    pins = [_pin(sha256="0" * 64, relative_path="ltx-v1.2/detector.safetensors", artifact_name="detector.safetensors")]

    report = discover_weights([root.parent], environ={}, documented_root=None, pins=pins)
    (candidate,) = report.candidates
    assert candidate.verification_state == "unverified"
    assert candidate.license is None


def test_complete_registry_pin_is_hash_matched_not_upstream_verified(tmp_path):
    root = tmp_path / "models"
    _write(root / "weights.safetensors", b"abc")

    report = discover_weights([root], environ={}, documented_root=None, pins=[_pin()])
    (candidate,) = report.candidates
    assert candidate.verification_state == HASH_MATCHED
    assert candidate.reasons == ()
    assert candidate.license == {
        "license_id": "test-license",
        "license_label": "Test License",
        "license_status": "verified",
        "source": "pinned_registry",
    }
    assert candidate.pinned[0]["model_id"] == "test-model"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"license_status": "unknown", "license_id": None, "license_label": None}, "pinned_license_unverified"),
        ({"version": None}, "pinned_version_missing"),
        ({"expected_bytes": 999}, "pinned_size_mismatch"),
    ],
)
def test_pinned_hash_without_complete_evidence_stays_unverified(overrides, reason):
    verdict = classify_candidate(SHA_ABC, 3, [_pin(**overrides)])
    assert verdict.state == "unverified"
    assert reason in verdict.reasons
    assert verdict.license is None


@pytest.mark.parametrize(
    ("second_overrides", "expected_reason"),
    [
        ({"expected_bytes": 999}, "pinned_size_mismatch"),
        ({"version": None}, "pinned_version_missing"),
        ({"license_status": "unknown", "license_id": None, "license_label": None}, "ambiguous_pinned_license"),
    ],
)
def test_every_matched_pin_entry_is_checked_not_only_the_first(second_overrides, expected_reason):
    first = _pin(model_id="model-a")
    assert classify_candidate(SHA_ABC, 3, [first]).state == HASH_MATCHED

    second = _pin(model_id="model-a", artifact_name="copy.safetensors", relative_path="copy.safetensors", **second_overrides)
    verdict = classify_candidate(SHA_ABC, 3, [first, second])
    assert verdict.state == "unverified"
    assert expected_reason in verdict.reasons
    assert verdict.license is None
    assert len(verdict.pinned) == 2


def test_same_hash_pinned_under_conflicting_licenses_is_unverified():
    pins = [
        _pin(model_id="model-a", license_id="gpl-3.0-only", license_label="GPL-3.0"),
        _pin(model_id="model-b", license_id="ltx-community", license_label="LTX Community"),
    ]
    verdict = classify_candidate(SHA_ABC, 3, pins)
    assert verdict.state == "unverified"
    assert verdict.reasons == ("ambiguous_pinned_license",)
    assert verdict.license is None
    assert {entry["model_id"] for entry in verdict.pinned} == {"model-a", "model-b"}


def test_real_registry_pins_classify_known_hashes():
    pins = pins_from_registry()
    transformer = "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09"
    verdict = classify_candidate(transformer, 13364075432, pins)
    assert verdict.state == HASH_MATCHED
    # Pass-through check: the emitted license identity is the registry's own, not re-worded here.
    registry_ids = {pin.license_id for pin in pins if pin.sha256 == transformer}
    assert verdict.license["license_id"] in registry_ids
    assert verdict.license["license_id"]

    # Same detector bytes are pinned under both an LTX Community model and GPL-3.0 models.
    detector = "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"
    verdict = classify_candidate(detector, 141176868, pins)
    assert verdict.state == "unverified"
    assert verdict.reasons == ("ambiguous_pinned_license",)

    assert classify_candidate("0" * 64, 1, pins).reasons == ("no_pinned_hash",)


def test_recursion_depth_bounds_inventory(tmp_path):
    root = tmp_path / "models"
    _write(root / "top.safetensors")
    _write(root / "a" / "b" / "deep.safetensors")

    shallow = discover_weights([root], environ={}, documented_root=None, pins=(), max_depth=1)
    assert [c.relative_path for c in shallow.candidates] == ["top.safetensors"]

    deep = discover_weights([root], environ={}, documented_root=None, pins=(), max_depth=3)
    assert [c.relative_path for c in deep.candidates] == ["a/b/deep.safetensors", "top.safetensors"]


def test_directory_beyond_depth_limit_is_reported_not_silently_dropped(tmp_path):
    root = tmp_path / "models"
    _write(root / "a" / "b" / "deep.safetensors")

    report = discover_weights([root], environ={}, documented_root=None, pins=(), max_depth=2)
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("a/b", "max_depth_exceeded")]


# --- read-only guarantee --------------------------------------------------------------

def test_discovery_never_modifies_copies_renames_or_creates_anything(tmp_path):
    root = tmp_path / "models"
    _write(root / "weights.safetensors", b"abc")
    _write(root / "sub" / "other.pth", b"defg")
    _write(root / "detector.json", b"{}")
    before = _tree_snapshot(tmp_path)

    report = discover_weights([root], environ={}, documented_root=None, pins=[_pin()])

    assert len(report.candidates) == 2
    assert _tree_snapshot(tmp_path) == before


# --- symlink / reparse / escape rejection ---------------------------------------------

def test_symlinked_file_is_rejected_and_target_not_inventoried(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    outside = _write(tmp_path / "outside" / "secret.safetensors", b"abc")
    _make_link(root / "linked.safetensors", outside)

    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("linked.safetensors", "reparse_point"),
    ]


def test_symlinked_directory_cannot_escape_the_root(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    outside = tmp_path / "outside"
    _write(outside / "escaped.safetensors", b"abc")
    _make_link(root / "escape", outside)

    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("escape", "reparse_point")]


def test_junction_inside_root_is_rejected(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    outside = tmp_path / "outside"
    _write(outside / "escaped.safetensors", b"abc")
    _make_junction(root / "junction", outside)

    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("junction", "reparse_point")]


def test_symlinked_root_is_rejected(tmp_path):
    real = tmp_path / "real-models"
    _write(real / "weights.safetensors", b"abc")
    link_root = tmp_path / "link-models"
    _make_link(link_root, real)

    report = discover_weights([link_root], environ={}, documented_root=None, pins=())
    assert [(root.state, root.reason) for root in report.roots] == [("rejected", "reparse_point_in_root_path")]
    assert report.candidates == ()


def test_root_under_a_junctioned_ancestor_is_rejected(tmp_path):
    real = tmp_path / "real"
    _write(real / "models" / "weights.safetensors", b"abc")
    junction = tmp_path / "junctioned"
    _make_junction(junction, real)

    report = discover_weights([junction / "models"], environ={}, documented_root=None, pins=())
    assert [(root.state, root.reason) for root in report.roots] == [("rejected", "reparse_point_in_root_path")]
    assert report.candidates == ()


def test_symlinked_documented_candidate_is_rejected_not_skipped(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    documented = tmp_path / "documented"
    _make_link(documented, real)

    report = discover_weights(environ={}, documented_root=documented, pins=())
    assert [(root.source, root.state) for root in report.roots] == [("documented", "rejected")]
    assert report.candidates == ()


def test_subdirectory_swapped_for_another_object_before_listing_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _write(root / "sub" / "inside.safetensors", b"abc")

    def same_path_new_identity(st):
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_ino=st.st_ino + 1,
            st_dev=st.st_dev,
            st_size=st.st_size,
            st_mtime_ns=st.st_mtime_ns,
            st_file_attributes=0x10,
        )

    _swap_on_recheck(monkeypatch, root / "sub", same_path_new_identity)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("sub", "changed_during_scan")]


def test_subdirectory_swapped_for_a_link_before_listing_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _write(root / "sub" / "inside.safetensors", b"abc")

    def link_now(_st):
        return SimpleNamespace(
            st_mode=stat.S_IFLNK | 0o777,
            st_ino=0,
            st_dev=0,
            st_size=0,
            st_mtime_ns=0,
            st_file_attributes=0,
        )

    _swap_on_recheck(monkeypatch, root / "sub", link_now)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("sub", "reparse_point")]


def test_directory_swapped_for_a_link_before_listing_is_not_enumerated(tmp_path, monkeypatch):
    """Root-escape probe for the check-then-list race.

    The subdirectory is a real directory when it is checked, then becomes a junction (or symlink)
    to a directory outside the root just before ``os.scandir`` runs. The outside file must not be
    listed, hashed, or inventoried.
    """
    root = tmp_path / "models"
    sub = root / "sub"
    _write(sub / "inside.safetensors", b"abc")
    outside = tmp_path / "outside"
    _write(outside / "escaped.safetensors", b"abc")
    real_scandir = os.scandir
    sub_key = os.path.normcase(str(sub))
    swapped: list[bool] = []

    def swap_then_list(path="."):
        if not swapped and os.path.normcase(os.fspath(path)) == sub_key:
            swapped.append(True)
            os.rename(sub, root / "sub-original")
            _make_link(sub, outside)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", swap_then_list)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert swapped == [True]  # the swap really happened before the listing
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("sub", "reparse_point")]


def test_directory_swapped_for_a_link_during_hashing_does_not_inventory_outside_file(tmp_path, monkeypatch):
    root = tmp_path / "models"
    sub = root / "sub"
    _write(sub / "inside.safetensors", b"abc")
    outside = tmp_path / "outside"
    _write(outside / "inside.safetensors", b"abc")
    real_hash = kukkiri_weights._sha256_stable
    swapped: list[bool] = []

    def swap_then_hash(path, before):
        if not swapped:
            swapped.append(True)
            os.rename(sub, root / "sub-original")
            _make_link(sub, outside)
        return real_hash(path, before)

    monkeypatch.setattr(kukkiri_weights, "_sha256_stable", swap_then_hash)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert swapped == [True]
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("sub/inside.safetensors", "changed_during_scan"),
    ]


def test_embedded_nul_root_is_reported_rejected_not_raised(tmp_path):
    report = discover_weights(
        ["bad\x00root", tmp_path],
        environ={"KUKKIRI_WEIGHTS_ROOT": "env\x00root"},
        documented_root="doc\x00root",
        pins=(),
    )
    assert [(root.source, root.state, root.reason) for root in report.roots] == [
        ("explicit", "rejected", "invalid_path"),
        ("explicit", "scanned", None),
        ("environment:KUKKIRI_WEIGHTS_ROOT", "rejected", "invalid_path"),
        ("documented", "rejected", "invalid_path"),
    ]
    assert report.candidates == ()


def test_nested_roots_inventory_each_file_once(tmp_path):
    root = tmp_path / "models"
    _write(root / "top.safetensors")
    _write(root / "sub" / "inner.safetensors")

    report = discover_weights([root, root / "sub"], environ={}, documented_root=None, pins=())
    assert sorted(candidate.relative_path for candidate in report.candidates) == [
        "sub/inner.safetensors",
        "top.safetensors",
    ]
    # The outer root lists the file first; the nested root sees the same file and does not inventory it again.
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("inner.safetensors", "already_inventoried"),
    ]


def test_hardlinked_file_is_inventoried_once(tmp_path):
    root = tmp_path / "models"
    original = _write(root / "weights.safetensors", b"abc")
    try:
        os.link(original, root / "alias.safetensors")
    except OSError as exc:
        pytest.skip(f"hard links unavailable on this host: {exc}")

    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert [candidate.relative_path for candidate in report.candidates] == ["alias.safetensors"]
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("weights.safetensors", "already_inventoried"),
    ]


def test_link_classifier_covers_posix_symlinks_and_windows_reparse_points():
    # Synthetic stat results, so the symlink and reparse branches run without link privileges.
    symlink = os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    plain_file = os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, 3, 0, 0, 0))
    junction_like = SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_file_attributes=0x400)
    ordinary_dir = SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_file_attributes=0x10)

    assert _is_link_like(symlink) is True
    assert _is_link_like(junction_like) is True
    assert _is_link_like(plain_file) is False
    assert _is_link_like(ordinary_dir) is False


def test_is_within_rejects_paths_that_leave_the_root(tmp_path):
    root = str(tmp_path / "models")
    assert _is_within(root, str(tmp_path / "models" / "a" / "w.safetensors")) is True
    assert _is_within(root, str(tmp_path / "models" / ".." / "outside.safetensors")) is False
    assert _is_within(root, str(tmp_path / "models-other" / "w.safetensors")) is False


def test_path_escape_is_reported_for_an_entry_outside_the_root(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _write(root / "escape.safetensors", b"abc")
    _write(root / "inside.safetensors", b"abc")
    monkeypatch.setattr(
        kukkiri_weights,
        "_is_within",
        lambda base, path: not path.endswith("escape.safetensors"),
    )

    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert [c.relative_path for c in report.candidates] == ["inside.safetensors"]
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("escape.safetensors", "path_escape")]


# --- failure paths: every rejection reason is reachable and reported ------------------

def test_file_resized_between_inventory_and_hashing_is_changed_during_scan(tmp_path, monkeypatch):
    root = tmp_path / "models"
    target = _write(root / "weights.safetensors", b"abc")
    real_hash = kukkiri_weights._sha256_stable

    def grow_then_hash(path, before):
        target.write_bytes(b"abcdef")
        return real_hash(path, before)

    monkeypatch.setattr(kukkiri_weights, "_sha256_stable", grow_then_hash)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("weights.safetensors", "changed_during_scan"),
    ]


def test_same_size_rewrite_with_new_mtime_is_changed_during_scan(tmp_path, monkeypatch):
    root = tmp_path / "models"
    target = _write(root / "weights.safetensors", b"abc")
    real_hash = kukkiri_weights._sha256_stable

    def rewrite_then_hash(path, before):
        target.write_bytes(b"xyz")
        later = before.st_mtime_ns + 10_000_000_000
        os.utime(target, ns=(later, later))
        return real_hash(path, before)

    monkeypatch.setattr(kukkiri_weights, "_sha256_stable", rewrite_then_hash)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("weights.safetensors", "changed_during_scan"),
    ]


def test_hash_rejects_identity_change_even_when_size_and_mtime_match(tmp_path):
    target = _write(tmp_path / "weights.safetensors", b"abc")
    real = os.lstat(target)
    other_object = SimpleNamespace(
        st_dev=real.st_dev,
        st_ino=real.st_ino + 1,
        st_size=real.st_size,
        st_mtime_ns=real.st_mtime_ns,
    )
    with pytest.raises(_ChangedDuringScan):
        _sha256_stable(str(target), other_object)
    assert _sha256_stable(str(target), real) == SHA_ABC  # control: unchanged identity hashes normally


def test_hash_rejects_mtime_drift_recorded_before_hashing(tmp_path):
    target = _write(tmp_path / "weights.safetensors", b"abc")
    real = os.lstat(target)
    drifted = SimpleNamespace(
        st_dev=real.st_dev,
        st_ino=real.st_ino,
        st_size=real.st_size,
        st_mtime_ns=real.st_mtime_ns + 1,
    )
    with pytest.raises(_ChangedDuringScan):
        _sha256_stable(str(target), drifted)


def test_unreadable_directory_is_reported_not_raised(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _write(root / "locked" / "hidden.safetensors", b"abc")
    locked_key = os.path.normcase(str(root / "locked"))
    real_scandir = os.scandir

    def denied_scandir(path="."):
        if os.path.normcase(os.fspath(path)) == locked_key:
            raise PermissionError(13, "access denied")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", denied_scandir)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("locked", "unreadable_directory")]


def test_unreadable_entry_is_reported_and_the_scan_continues(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _write(root / "locked.safetensors", b"abc")
    _write(root / "ok.safetensors", b"abc")
    locked_key = os.path.normcase(str(root / "locked.safetensors"))
    real_lstat = os.lstat

    def denied_lstat(path, *args, **kwargs):
        if os.path.normcase(os.fspath(path)) == locked_key:
            raise PermissionError(13, "access denied")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", denied_lstat)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert [c.relative_path for c in report.candidates] == ["ok.safetensors"]
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("locked.safetensors", "unreadable_entry")]


def test_unreadable_file_is_reported_not_raised(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _write(root / "weights.safetensors", b"abc")

    def denied_hash(path, before):
        raise PermissionError(13, "access denied")

    monkeypatch.setattr(kukkiri_weights, "_sha256_stable", denied_hash)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("weights.safetensors", "unreadable_file"),
    ]


def test_non_regular_file_named_like_a_weight_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _write(root / "pipe.safetensors", b"abc")
    pipe_key = os.path.normcase(str(root / "pipe.safetensors"))
    real_lstat = os.lstat

    def fifo_lstat(path, *args, **kwargs):
        if os.path.normcase(os.fspath(path)) == pipe_key:
            return SimpleNamespace(st_mode=stat.S_IFIFO | 0o644, st_ino=1, st_dev=1, st_size=0, st_mtime_ns=0, st_file_attributes=0)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fifo_lstat)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("pipe.safetensors", "not_a_regular_file"),
    ]


def test_file_symlink_branch_is_rejected_without_link_privileges(tmp_path, monkeypatch):
    # Synthetic lstat, so the file-level symlink branch runs on hosts that cannot create symlinks.
    root = tmp_path / "models"
    _write(root / "linked.safetensors", b"abc")
    link_key = os.path.normcase(str(root / "linked.safetensors"))
    real_lstat = os.lstat

    def symlink_lstat(path, *args, **kwargs):
        if os.path.normcase(os.fspath(path)) == link_key:
            return SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_ino=1, st_dev=1, st_size=0, st_mtime_ns=0, st_file_attributes=0)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", symlink_lstat)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("linked.safetensors", "reparse_point")]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are POSIX-only")
def test_real_fifo_named_like_a_weight_is_rejected(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    os.mkfifo(root / "pipe.safetensors")
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    assert report.candidates == ()
    assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [
        ("pipe.safetensors", "not_a_regular_file"),
    ]


# --- .gitignore negation rule for the models package ----------------------------------

def _own_git_checkout(root: Path) -> bool:
    """True only when ``root`` is itself a git checkout with a ``.gitignore``.

    A ``git archive`` extract keeps ``.gitignore`` but has no ``.git``; ``git check-ignore`` there
    exits 128 instead of answering, so the tests must skip rather than fail.
    """
    if shutil.which("git") is None or not (root / ".gitignore").is_file() or not (root / ".git").exists():
        return False
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and Path(result.stdout.strip()).resolve() == root.resolve()


_GIT_REQUIRED = pytest.mark.skipif(
    not _own_git_checkout(REPO_ROOT),
    reason="needs git and a .git checkout of the repository (skipped in git-archive extracts)",
)


def _git_ignored(relative: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", relative],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        pytest.fail(f"git check-ignore failed for {relative}: {result.stderr!r}")
    return result.returncode == 0


@_GIT_REQUIRED
@pytest.mark.parametrize(
    "relative",
    [
        "nirmal-core/nirmal/models/weights.safetensors",
        "nirmal-core/nirmal/models/weights.ckpt",
        "nirmal-core/nirmal/models/weights.pt",
        "nirmal-core/nirmal/models/weights.pth",
        "nirmal-core/nirmal/models/weights.onnx",
        "nirmal-core/nirmal/models/weights.engine",
        "nirmal-core/nirmal/models/weights.bin",
        "nirmal-core/nirmal/models/detector.json",
        "nirmal-core/nirmal/models/README.md",
        "nirmal-core/nirmal/models/sub/x.py",
    ],
)
def test_gitignore_keeps_weight_artifacts_and_subfolders_ignored(relative):
    assert _git_ignored(relative) is True


def test_gitignore_tests_skip_in_a_git_archive_extract(tmp_path):
    (tmp_path / ".gitignore").write_text(".venv/\n", encoding="utf-8")  # what `git archive` carries
    assert not (tmp_path / ".git").exists()
    assert _own_git_checkout(tmp_path) is False


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_own_git_checkout_is_detected_only_at_its_top(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True, capture_output=True)
    (checkout / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    nested = checkout / "nested"
    nested.mkdir()
    (nested / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    assert _own_git_checkout(checkout) is True
    assert _own_git_checkout(nested) is False


@_GIT_REQUIRED
@pytest.mark.parametrize(
    "relative",
    [
        "nirmal-core/nirmal/models/__init__.py",
        "nirmal-core/nirmal/models/kukkiri_weights.py",
        "nirmal-core/nirmal/models/new_module.py",
    ],
)
def test_gitignore_keeps_python_modules_under_models_trackable(relative):
    assert _git_ignored(relative) is False
