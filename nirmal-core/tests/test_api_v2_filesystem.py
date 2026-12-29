from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from nirmal.api.app import _expand_directory


def test_directory_expansion_depth_sort_exclusions_and_empty_rules(tmp_path):
    root = tmp_path / "input"
    child = root / "sub"
    child.mkdir(parents=True)
    (root / "z.mp4").write_bytes(b"direct")
    (root / "readme.txt").write_text("not video", encoding="utf-8")
    (child / "b.mkv").write_bytes(b"nested b")
    (child / "a.webm").write_bytes(b"nested a")

    flat, excluded_flat = _expand_directory(root, recursive=False)
    assert [path.name for path in flat] == ["z.mp4"]
    assert [(Path(item["input"]).name, item["reason"]) for item in excluded_flat] == [("readme.txt", "unsupported_extension")]

    recursive, excluded_recursive = _expand_directory(root, recursive=True)
    assert [path.relative_to(root).as_posix() for path in recursive] == ["sub/a.webm", "sub/b.mkv", "z.mp4"]
    assert [item["reason"] for item in excluded_recursive] == ["unsupported_extension"]

    empty = tmp_path / "empty"
    empty.mkdir()
    no_files, _ = _expand_directory(empty, recursive=True)
    assert no_files == []


def test_recursive_directory_expansion_skips_a_real_windows_junction(tmp_path):
    root = tmp_path / "input"
    target = tmp_path / "outside"
    root.mkdir()
    target.mkdir()
    (target / "linked.mkv").write_bytes(b"outside")
    junction = root / "junction"
    try:
        subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(target)], check=True, capture_output=True, text=True)
    except OSError as exc:
        pytest.skip(str(exc))
    except subprocess.CalledProcessError as exc:
        pytest.skip(exc.stderr.strip() or exc.stdout.strip() or str(exc))

    files, excluded = _expand_directory(root, recursive=True)
    assert files == []
    assert {item["reason"] for item in excluded} == {"reparse_point"}
