"""Unit tests for unified FFmpeg/ffprobe discovery in nirmal.core.media_tools."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nirmal.api import capabilities
from nirmal.api.v2_dispatch import V2JobDispatcher
from nirmal.convert import encoder
from nirmal.core import media_tools
from nirmal.muxer import planner


def _touch_binary(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"binary")
    return path


def _clear_media_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NIRMAL_FFMPEG", raising=False)
    monkeypatch.delenv("NIRMAL_FFPROBE", raising=False)
    monkeypatch.delenv("NIRMAL_FFMPEG_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty-local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "empty-roaming"))
    monkeypatch.setenv("PATH", "")


def test_managed_ffmpeg_bin_dirs_derives_and_deduplicates(tmp_path: Path) -> None:
    local = tmp_path / "local"
    roaming = tmp_path / "roaming"
    dirs = media_tools.managed_ffmpeg_bin_dirs({"LOCALAPPDATA": str(local), "APPDATA": str(roaming)})
    assert dirs == (
        local / "Nirmal Studio" / "tools" / "ffmpeg" / "bin",
        roaming / "app.nirmal.studio" / "tools" / "ffmpeg" / "bin",
    )
    assert media_tools.managed_ffmpeg_bin_dirs({"LOCALAPPDATA": "   ", "APPDATA": ""}) == ()


@pytest.mark.parametrize(("tool", "env_var"), [("ffmpeg", "NIRMAL_FFMPEG"), ("ffprobe", "NIRMAL_FFPROBE")])
def test_explicit_env_var_takes_precedence_over_dir_managed_and_path(
    tmp_path: Path,
    tool: str,
    env_var: str,
) -> None:
    explicit = _touch_binary(tmp_path / "explicit" / f"{tool}.exe")
    override_dir = tmp_path / "dir"
    _touch_binary(override_dir / f"{tool}.exe")
    local = tmp_path / "local"
    _touch_binary(local / "Nirmal Studio" / "tools" / "ffmpeg" / "bin" / f"{tool}.exe")
    path_dir = tmp_path / "path"
    _touch_binary(path_dir / f"{tool}.exe")

    resolved = media_tools.resolve_media_tool(
        tool,  # type: ignore[arg-type]
        env={
            env_var: str(explicit),
            "NIRMAL_FFMPEG_DIR": str(override_dir),
            "LOCALAPPDATA": str(local),
            "PATH": str(path_dir),
        },
    )
    assert resolved == str(explicit)


def test_invalid_explicit_env_falls_through_to_ffmpeg_dir(tmp_path: Path) -> None:
    override_dir = tmp_path / "dir"
    from_dir = _touch_binary(override_dir / "ffmpeg.exe")
    not_a_file = tmp_path / "a-directory"
    not_a_file.mkdir()

    resolved_missing = media_tools.resolve_media_tool(
        "ffmpeg",
        env={
            "NIRMAL_FFMPEG": str(tmp_path / "does-not-exist.exe"),
            "NIRMAL_FFMPEG_DIR": str(override_dir),
            "PATH": "",
        },
    )
    resolved_dir = media_tools.resolve_media_tool(
        "ffmpeg",
        env={
            "NIRMAL_FFMPEG": str(not_a_file),
            "NIRMAL_FFMPEG_DIR": str(override_dir),
            "PATH": "",
        },
    )
    assert resolved_missing == str(from_dir)
    assert resolved_dir == str(from_dir)


@pytest.mark.parametrize("filename", ["ffmpeg.exe", "ffmpeg"])
def test_ffmpeg_dir_beats_managed_and_path(tmp_path: Path, filename: str) -> None:
    override_dir = tmp_path / "override"
    from_dir = _touch_binary(override_dir / filename)
    local = tmp_path / "local"
    _touch_binary(local / "Nirmal Studio" / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe")
    path_dir = tmp_path / "path"
    _touch_binary(path_dir / "ffmpeg.exe")

    resolved = media_tools.resolve_media_tool(
        "ffmpeg",
        env={
            "NIRMAL_FFMPEG_DIR": str(override_dir),
            "LOCALAPPDATA": str(local),
            "PATH": str(path_dir),
        },
    )
    assert resolved == str(from_dir)


def test_managed_localappdata_and_appdata_discovered_with_empty_path(tmp_path: Path) -> None:
    local = tmp_path / "local"
    roaming = tmp_path / "roaming"
    local_ffmpeg = _touch_binary(local / "Nirmal Studio" / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe")
    roaming_ffprobe = _touch_binary(roaming / "app.nirmal.studio" / "tools" / "ffmpeg" / "bin" / "ffprobe.exe")
    roaming_ffmpeg = _touch_binary(roaming / "app.nirmal.studio" / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe")

    env = {"LOCALAPPDATA": str(local), "APPDATA": str(roaming), "PATH": ""}
    assert media_tools.resolve_media_tool("ffmpeg", env=env) == str(local_ffmpeg)
    assert media_tools.resolve_media_tool("ffprobe", env=env) == str(roaming_ffprobe)

    roaming_only = {"APPDATA": str(roaming), "PATH": ""}
    assert media_tools.resolve_media_tool("ffmpeg", env=roaming_only) == str(roaming_ffmpeg)


def test_shutil_which_fallback_when_env_and_managed_absent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen: list[tuple[str, str | None]] = []

    def fake_which(name: str, path: str | None = None) -> str | None:
        seen.append((name, path))
        return rf"C:\from-path\{name}.exe"

    monkeypatch.setattr(media_tools.shutil, "which", fake_which)
    monkeypatch.setattr(media_tools, "_LEGACY_WINDOWS_BIN_DIRS", ())

    env = {"LOCALAPPDATA": str(tmp_path / "missing-local"), "APPDATA": str(tmp_path / "missing-roaming"), "PATH": r"C:\from-path"}
    assert media_tools.resolve_media_tool("ffmpeg", env=env) == r"C:\from-path\ffmpeg.exe"
    assert seen == [("ffmpeg", r"C:\from-path")]


def test_returns_none_when_no_source_or_legacy_candidate_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(media_tools.shutil, "which", lambda _name, path=None: None)
    monkeypatch.setattr(media_tools, "_LEGACY_WINDOWS_BIN_DIRS", (tmp_path / "legacy-c", tmp_path / "legacy-d"))

    assert media_tools.resolve_media_tool("ffmpeg", env={"PATH": ""}) is None
    assert media_tools.resolve_media_tool("ffprobe", env={"PATH": ""}) is None


def test_legacy_windows_fallback_used_only_on_windows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    legacy_c = tmp_path / "c-ffmpeg-bin"
    legacy_d = tmp_path / "d-ffmpeg-bin"
    d_ffmpeg = _touch_binary(legacy_d / "ffmpeg.exe")
    monkeypatch.setattr(media_tools.shutil, "which", lambda _name, path=None: None)
    monkeypatch.setattr(media_tools, "_LEGACY_WINDOWS_BIN_DIRS", (legacy_c, legacy_d))

    monkeypatch.setattr(media_tools.os, "name", "nt")
    assert media_tools.resolve_media_tool("ffmpeg", env={"PATH": ""}) == str(d_ffmpeg)

    c_ffmpeg = _touch_binary(legacy_c / "ffmpeg.exe")
    assert media_tools.resolve_media_tool("ffmpeg", env={"PATH": ""}) == str(c_ffmpeg)

    monkeypatch.setattr(media_tools.os, "name", "posix")
    assert media_tools.resolve_media_tool("ffmpeg", env={"PATH": ""}) is None


def test_rejects_unknown_tool_name() -> None:
    with pytest.raises(ValueError, match="Unsupported media tool"):
        media_tools.resolve_media_tool("vlc")  # type: ignore[arg-type]


def test_media_tools_import_does_not_import_numpy_or_torch() -> None:
    # Load media_tools.py directly so pre-existing eager imports in nirmal/core/__init__.py
    # (which pulls in nirmal.scanner.probe -> numpy) do not mask media_tools' own imports.
    module_path = Path(media_tools.__file__).resolve()
    env = dict(os.environ)
    script = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('media_tools_isolated', {str(module_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "assert 'numpy' not in sys.modules, 'numpy imported'; "
        "assert 'torch' not in sys.modules, 'torch imported'"
    )
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_callers_use_managed_binaries_without_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_media_env(monkeypatch, tmp_path)
    local = tmp_path / "local"
    managed_bin = local / "Nirmal Studio" / "tools" / "ffmpeg" / "bin"
    ffmpeg_exe = _touch_binary(managed_bin / "ffmpeg.exe")
    ffprobe_exe = _touch_binary(managed_bin / "ffprobe.exe")
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(media_tools.shutil, "which", lambda _name: None)
    monkeypatch.setattr(media_tools, "_LEGACY_WINDOWS_BIN_DIRS", ())

    assert encoder._tool("ffmpeg") == str(ffmpeg_exe)
    assert encoder._tool("ffprobe") == str(ffprobe_exe)
    assert planner._ffmpeg_executable(None) == str(ffmpeg_exe)
    assert planner._ffprobe_executable(None) == str(ffprobe_exe)
    assert V2JobDispatcher._muxer_ready() is True

    monkeypatch.setattr(
        capabilities,
        "_run",
        lambda cmd, timeout=capabilities.PROBE_TIMEOUT_SECONDS: SimpleNamespace(
            returncode=0,
            stdout=f"{Path(cmd[0]).name} version test\n",
        ),
    )
    ffmpeg_probe = capabilities._tool_version("ffmpeg")
    assert ffmpeg_probe["available"] is True
    assert ffmpeg_probe["path"] == str(ffmpeg_exe)

    runtime = SimpleNamespace(
        subtitle_status=lambda: SimpleNamespace(available=False, reason_code="model_missing"),
        verified_upscale_models=lambda: [],
        restoration_status=lambda: SimpleNamespace(ready=False, reason_code="worker_disabled", ltx_ready=False),
        restoration_roots=lambda: [],
    )
    facts = capabilities._readiness_inputs(runtime)
    assert facts["ffmpeg"] is True
    assert facts["ffprobe"] is True
