"""Read-only Kukkiri weight discovery: root selection, hashing, pin classification, and link rejection."""

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nirmal.models import (
    DOCUMENTED_KUKKIRI_MODELS_ROOT,
    PinnedArtifact,
    classify_candidate,
    discover_weights,
    pins_from_registry,
)
from nirmal.models.kukkiri_weights import _is_link_like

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


def _make_link(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable on this host: {exc}")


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


def test_documented_candidate_is_used_only_when_it_exists(tmp_path):
    missing = tmp_path / "no-such-models"
    absent = discover_weights(environ={}, documented_root=missing, pins=())
    assert absent.roots == ()

    present = tmp_path / "models"
    present.mkdir()
    included = discover_weights(environ={}, documented_root=present, pins=())
    assert [(root.source, Path(root.configured)) for root in included.roots] == [("documented", present)]


def test_documented_default_is_the_repository_documented_path():
    assert DOCUMENTED_KUKKIRI_MODELS_ROOT == Path("F:/kukkiri/models")


def test_missing_and_non_directory_roots_are_reported_not_raised(tmp_path):
    a_file = _write(tmp_path / "plain.txt")
    report = discover_weights(
        [tmp_path / "nope", a_file], environ={}, documented_root=None, pins=()
    )
    assert [(root.state, root.reason) for root in report.roots] == [
        ("missing", "not_found"),
        ("missing", "not_a_directory"),
    ]
    assert report.candidates == ()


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


def test_pinned_hash_with_verified_license_and_version_is_verified(tmp_path):
    root = tmp_path / "models"
    _write(root / "weights.safetensors", b"abc")

    report = discover_weights([root], environ={}, documented_root=None, pins=[_pin()])
    (candidate,) = report.candidates
    assert candidate.verification_state == "verified"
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
    assert verdict.state == "verified"
    assert verdict.license["license_id"] == "ltx-community-non-commercial"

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


def test_report_serializes_to_plain_structures(tmp_path):
    root = tmp_path / "models"
    _write(root / "weights.safetensors", b"abc")
    report = discover_weights([root], environ={}, documented_root=None, pins=[_pin()])

    payload = report.to_dict()
    assert payload["candidates"][0]["verification_state"] == "verified"
    assert payload["roots"][0]["state"] == "scanned"
    assert payload["rejected"] == []
