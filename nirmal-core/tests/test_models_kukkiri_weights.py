"""Read-only Kukkiri weight discovery: root selection, hashing, pin classification, and link rejection."""

import hashlib
import inspect
import os
import shutil
import stat
import subprocess
import sys
from contextlib import contextmanager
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
        license_evidence="test evidence",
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
    for name in ("a.safetensors", "b.PTH", "c.pt", "d.ckpt", "e.onnx", "f.engine", "g.ep"):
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
        "g.ep",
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
        "license_evidence": "test evidence",
        "source": "pinned_registry",
    }
    assert candidate.pinned[0]["model_id"] == "test-model"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"license_status": "unverified", "license_id": None, "license_label": "Not established"}, "pinned_license_unverified"),
        ({"license_evidence": ""}, "pinned_license_unverified"),
        ({"license_evidence": "  "}, "pinned_license_unverified"),
        ({"license_id": " unknown "}, "pinned_license_unverified"),
        ({"license_label": "  "}, "pinned_license_unverified"),
        ({"license_label": None}, "pinned_license_unverified"),
        ({"version": None}, "pinned_version_missing"),
        ({"version": "  "}, "pinned_version_missing"),
        ({"expected_bytes": None}, "pinned_size_missing"),
        ({"expected_bytes": 999}, "pinned_size_mismatch"),
    ],
)
def test_byte_pin_match_is_separate_from_incomplete_license_or_identity_evidence(overrides, reason):
    verdict = classify_candidate(SHA_ABC, 3, [_pin(**overrides)])
    assert verdict.state == HASH_MATCHED
    assert reason in verdict.reasons
    assert verdict.license is None


@pytest.mark.parametrize(
    ("second_overrides", "expected_reason"),
    [
        ({"expected_bytes": 999}, "pinned_size_mismatch"),
        ({"version": None}, "pinned_version_missing"),
        ({"license_status": "unverified", "license_id": None, "license_label": "Not established"}, "ambiguous_pinned_license"),
    ],
)
def test_every_matched_pin_entry_is_checked_not_only_the_first(second_overrides, expected_reason):
    first = _pin(model_id="model-a")
    assert classify_candidate(SHA_ABC, 3, [first]).state == HASH_MATCHED

    second = _pin(model_id="model-a", artifact_name="copy.safetensors", relative_path="copy.safetensors", **second_overrides)
    verdict = classify_candidate(SHA_ABC, 3, [first, second])
    assert verdict.state == HASH_MATCHED
    assert expected_reason in verdict.reasons
    assert verdict.license is None
    assert len(verdict.pinned) == 2


def test_same_hash_pinned_under_conflicting_licenses_is_byte_matched_but_license_unverified():
    pins = [
        _pin(model_id="model-a", license_id="gpl-3.0-only", license_label="GPL-3.0"),
        _pin(model_id="model-b", license_id="fixture-license-b", license_label="Fixture License B"),
    ]
    verdict = classify_candidate(SHA_ABC, 3, pins)
    assert verdict.state == HASH_MATCHED
    assert "ambiguous_pinned_license" in verdict.reasons
    assert verdict.license is None
    assert {entry["model_id"] for entry in verdict.pinned} == {"model-a", "model-b"}


def test_real_registry_pins_keep_byte_identity_separate_from_unresolved_license_proof():
    pins = pins_from_registry()
    ltx_identity_pins = {
        "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327": 141176868,
        "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429": 2326,
        "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766": 39085084,
        "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09": 13364075432,
        "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d": 1452269922,
        "46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511": 8388704,
        "78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4": 1308756368,
        "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0": 65103632,
        "7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4": 141176868,
        "8243d669afe2c1930f6f78347c1071aefe81cdf7c4196c229ffbfd3d991029a8": 2552,
        "72aa2d0c42accca5a5fa16b1e2e4a237b1dccd654c139aec10af92628681b51a": 65103632,
    }
    for digest, size in ltx_identity_pins.items():
        ltx_matches = [pin for pin in pins if pin.model_id == "kiyo-ltx-v1.2" and pin.sha256 == digest]
        assert len(ltx_matches) == 1
        assert ltx_matches[0].expected_bytes == size
        assert ltx_matches[0].license_id in {"GPL-3.0-only", "LTX-2.x-Community"}
        assert ltx_matches[0].license_status == "verified"
        verdict = classify_candidate(digest, size, pins)
        assert verdict.state == HASH_MATCHED
        assert verdict.license is not None
        assert verdict.reasons == ()

    shared_digest = "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"
    shared_matches = [pin for pin in pins if pin.sha256 == shared_digest]
    assert {pin.model_id for pin in shared_matches} >= {"kiyo-v4", "kiyo-ltx-v1.2", "rfdetr-seg-medium"}
    assert all(pin.license_id == "GPL-3.0-only" and pin.license_status == "verified" for pin in shared_matches)
    shared_verdict = classify_candidate(shared_digest, 141176868, pins)
    assert shared_verdict.state == HASH_MATCHED
    assert shared_verdict.reasons == ()
    assert shared_verdict.license is not None
    assert shared_verdict.license["license_id"] == "GPL-3.0-only"

    assert classify_candidate("0" * 64, 1, pins).reasons == ("no_pinned_hash",)


def test_generated_engine_and_ep_caches_are_unverified_without_build_records(tmp_path):
    root = tmp_path / "models"
    _write(root / "detectors" / "detector-v2" / "local.engine", b"locally generated engine cache")
    _write(root / "detectors" / "detector-v2" / "local.ep", b"locally generated ep cache")

    report = discover_weights([root], environ={}, documented_root=None)
    by_suffix = {Path(candidate.relative_path).suffix: candidate for candidate in report.candidates}
    assert set(by_suffix) == {".engine", ".ep"}
    for candidate in by_suffix.values():
        assert candidate.verification_state == "unverified"
        assert candidate.reasons == ("no_pinned_hash",)
        assert candidate.license is None
        assert candidate.pinned == ()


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


DEEP_TREE_DEPTH = 1200


def _make_deep_tree(top: Path, depth: int) -> Path:
    """Build ``top/d/d/.../d`` with one ``os.mkdir`` per level.

    ``Path.mkdir(parents=True)`` and ``os.makedirs`` both recurse through their parents, which would
    hit the interpreter recursion limit before the scanner is ever reached.
    """
    current = top
    os.mkdir(current)
    for _ in range(depth):
        current = current / "d"
        try:
            os.mkdir(current)
        except OSError as exc:
            pytest.skip(f"cannot create a {depth}-level tree on this host: {exc}")
    return current


def _remove_deep_tree(top: Path, leaf: Path, depth: int) -> None:
    """Delete bottom-up without recursion (``shutil.rmtree`` recurses on some Python versions)."""
    current = leaf
    for _ in range(depth):
        os.rmdir(current)
        current = current.parent
    os.rmdir(top)


def test_deep_tree_is_scanned_without_recursion_limit(tmp_path):
    """Depth beyond the interpreter recursion limit must not escape discovery as RecursionError.

    The scanner is expected to walk directories with an explicit stack. The file sits at the bottom
    of a 1200-level chain, which the recursive scanner could not reach under the default limit.
    """
    root = tmp_path / "models"
    leaf = _make_deep_tree(root, DEEP_TREE_DEPTH)
    try:
        (leaf / "deep.safetensors").write_bytes(b"abc")
        report = discover_weights([root], environ={}, documented_root=None, pins=(), max_depth=5000)
        assert report.rejected == ()
        assert [candidate.relative_path for candidate in report.candidates] == [
            "/".join([*["d"] * DEEP_TREE_DEPTH, "deep.safetensors"])
        ]
    finally:
        (leaf / "deep.safetensors").unlink(missing_ok=True)
        _remove_deep_tree(root, leaf, DEEP_TREE_DEPTH)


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
    blocked: list[bool] = []

    def swap_then_list(path="."):
        if not swapped and os.path.normcase(os.fspath(path)) == sub_key:
            try:
                os.rename(sub, root / "sub-original")
            except OSError:
                blocked.append(True)
                return real_scandir(path)
            swapped.append(True)
            _make_link(sub, outside)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", swap_then_list)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    if sys.platform == "win32":
        assert blocked == [True]
        assert swapped == []
        assert [candidate.relative_path for candidate in report.candidates] == ["sub/inside.safetensors"]
    else:
        assert swapped == [True]  # the swap really happened before the listing
        assert report.candidates == ()
        assert [(entry.relative_path, entry.reason) for entry in report.rejected] == [("sub", "reparse_point")]


def test_windows_lease_blocks_junction_swap_during_listing_so_no_outside_name_leaks(tmp_path, monkeypatch):
    """A junction visible only during scandir must not put an outside name in the report."""
    if sys.platform != "win32":
        pytest.skip("the transient junction race is Windows-specific")

    root = tmp_path / "models"
    sub = root / "sub"
    _write(sub / "inside.safetensors", b"local")
    outside = tmp_path / "outside"
    _write(outside / "outside-only.safetensors", b"outside")

    real_scandir = os.scandir
    sub_key = os.path.normcase(str(sub))
    attempted: list[bool] = []
    blocked: list[bool] = []
    swapped: list[bool] = []

    def swap_and_restore_during_scandir(path="."):
        if not attempted and os.path.normcase(os.fspath(path)) == sub_key:
            attempted.append(True)
            original = root / "sub-original"
            try:
                os.rename(sub, original)
            except OSError:
                blocked.append(True)
                return real_scandir(path)

            try:
                _make_junction(sub, outside)
                iterator = real_scandir(path)
            finally:
                if os.path.lexists(sub):
                    os.rmdir(sub)
                os.rename(original, sub)
            swapped.append(True)
            return iterator
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", swap_and_restore_during_scandir)
    report = discover_weights([root], environ={}, documented_root=None, pins=())

    assert attempted == [True]
    assert [entry.relative_path for entry in report.rejected] == []
    assert blocked == [True]
    assert swapped == []
    assert [candidate.relative_path for candidate in report.candidates] == ["sub/inside.safetensors"]


def test_windows_directory_lease_blocks_write_handle_for_in_place_reparse_mutation(tmp_path):
    if sys.platform != "win32":
        pytest.skip("the directory handle lease is Windows-specific")

    import ctypes
    from ctypes import wintypes

    leaf = tmp_path / "empty-leaf"
    leaf.mkdir()
    st = os.stat(leaf, follow_symlinks=False)
    identity = (st.st_dev, st.st_ino)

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
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    with kukkiri_weights._hold_directory(str(leaf), identity) as problem:
        assert problem is None
        ctypes.set_last_error(0)
        write_handle = create_file(
            str(leaf),
            0x40000000,  # GENERIC_WRITE, required for FSCTL_SET_REPARSE_POINT
            0x0001 | 0x0002 | 0x0004,
            None,
            3,  # OPEN_EXISTING
            0x02000000 | 0x00200000,  # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
            None,
        )
        error = ctypes.get_last_error()
        invalid_handle = wintypes.HANDLE(-1).value
        if write_handle != invalid_handle:
            close_handle(write_handle)
        assert write_handle == invalid_handle
        assert error == 32  # ERROR_SHARING_VIOLATION


def test_every_ancestor_lease_is_open_while_the_deepest_directory_is_listed(tmp_path, monkeypatch):
    """Ancestor leases must stay open for the whole descendant scan, not only the current directory.

    Records which directory leases are open at the moment the deepest directory is listed. Every
    directory on the path from the root down to that leaf must still be leased.
    """
    root = tmp_path / "models"
    depth = 30
    root.mkdir()
    leaf = _make_deep_tree(root / "a", depth)
    try:
        (leaf / "w.safetensors").write_bytes(b"abc")
        open_leases: set[str] = set()
        real_hold = kukkiri_weights._hold_directory

        @contextmanager
        def recording_hold(path, identity):
            key = os.path.normcase(path)
            open_leases.add(key)
            try:
                with real_hold(path, identity) as problem:
                    yield problem
            finally:
                open_leases.discard(key)

        real_scandir = os.scandir
        leaf_key = os.path.normcase(str(leaf))
        seen_while_leaf_listed: list[set[str]] = []

        def snapshot_when_leaf_is_listed(path="."):
            if os.path.normcase(os.fspath(path)) == leaf_key and not seen_while_leaf_listed:
                seen_while_leaf_listed.append(set(open_leases))
            return real_scandir(path)

        monkeypatch.setattr(kukkiri_weights, "_hold_directory", recording_hold)
        monkeypatch.setattr(os, "scandir", snapshot_when_leaf_is_listed)
        report = discover_weights([root], environ={}, documented_root=None, pins=(), max_depth=depth + 2)

        expected_path = [root]
        current = root / "a"
        for _ in range(depth + 1):
            expected_path.append(current)
            current = current / "d"
        expected = {os.path.normcase(str(directory)) for directory in expected_path[: depth + 2]}
        assert len(seen_while_leaf_listed) == 1
        assert expected <= seen_while_leaf_listed[0]
        assert [candidate.relative_path for candidate in report.candidates] == [
            "/".join(["a", *["d"] * depth, "w.safetensors"])
        ]
    finally:
        (leaf / "w.safetensors").unlink(missing_ok=True)
        _remove_deep_tree(root / "a", leaf, depth)
        os.rmdir(root)


def test_windows_lease_still_allows_creating_entries_inside_held_directory(tmp_path):
    """Documents the lease boundary: it blocks rename, delete, and write-open, but not new children."""
    if sys.platform != "win32":
        pytest.skip("the directory handle lease is Windows-specific")

    leaf = tmp_path / "held"
    leaf.mkdir()
    st = os.stat(leaf, follow_symlinks=False)

    with kukkiri_weights._hold_directory(str(leaf), (st.st_dev, st.st_ino)) as problem:
        assert problem is None
        created = leaf / "created-while-held.safetensors"
        created.write_bytes(b"abc")

    assert created.read_bytes() == b"abc"


def test_windows_legacy_directory_identity_fallback_uses_same_handle_fstat(tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("the legacy handle identity fallback is Windows-specific")

    import ctypes
    from ctypes import wintypes

    leaf = tmp_path / "empty-leaf"
    leaf.mkdir()
    st = os.stat(leaf, follow_symlinks=False)
    expected_identity = (st.st_dev, st.st_ino)

    class _LegacyInfo(ctypes.Structure):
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
    get_information.argtypes = (wintypes.HANDLE, ctypes.POINTER(_LegacyInfo))
    get_information.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    handle = create_file(
        str(leaf),
        0x0080,  # FILE_READ_ATTRIBUTES
        0x0001 | 0x0002 | 0x0004,
        None,
        3,
        0x02000000 | 0x00200000,
        None,
    )
    assert handle != wintypes.HANDLE(-1).value
    try:
        legacy = _LegacyInfo()
        assert get_information(handle, ctypes.byref(legacy))
        legacy_identity = (
            legacy.volume_serial,
            (legacy.file_index_high << 32) | legacy.file_index_low,
        )
    finally:
        close_handle(handle)

    expected_problem = None if legacy_identity == expected_identity else "changed_during_scan"
    real_fstat = os.fstat
    fstat_calls: list[int] = []

    def tracked_fstat(fd):
        fstat_calls.append(fd)
        return real_fstat(fd)

    class _FailFileIdInfo:
        argtypes = None
        restype = None

        def __call__(self, *_args):
            return 0

    class _Kernel32Proxy:
        GetFileInformationByHandleEx = _FailFileIdInfo()

        def __getattr__(self, name):
            return getattr(kernel32, name)

    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: _Kernel32Proxy())
    monkeypatch.setattr(os, "fstat", tracked_fstat)

    with kukkiri_weights._hold_directory(str(leaf), expected_identity) as problem:
        assert problem == expected_problem
    assert len(fstat_calls) == 1


def test_directory_swapped_for_a_link_during_hashing_does_not_inventory_outside_file(tmp_path, monkeypatch):
    root = tmp_path / "models"
    sub = root / "sub"
    _write(sub / "inside.safetensors", b"abc")
    outside = tmp_path / "outside"
    _write(outside / "inside.safetensors", b"abc")
    real_hash = kukkiri_weights._sha256_stable
    swapped: list[bool] = []
    blocked: list[bool] = []

    def swap_then_hash(path, before):
        if not swapped:
            try:
                os.rename(sub, root / "sub-original")
            except OSError:
                blocked.append(True)
                return real_hash(path, before)
            swapped.append(True)
            _make_link(sub, outside)
        return real_hash(path, before)

    monkeypatch.setattr(kukkiri_weights, "_sha256_stable", swap_then_hash)
    report = discover_weights([root], environ={}, documented_root=None, pins=())
    if sys.platform == "win32":
        assert blocked == [True]
        assert swapped == []
        assert [candidate.relative_path for candidate in report.candidates] == ["sub/inside.safetensors"]
    else:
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
