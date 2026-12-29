"""Truthful prerequisite probes for isolated NeMo RL Linux containers."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable, Sequence

from .constants import DEFAULT_CONTAINER_IMAGE
from .models import NeMoComponentStatus, NeMoGpuInfo, NeMoPrerequisiteReport
from .validation import validate_container_image


PROBE_TIMEOUT_SECONDS = 3.0


@dataclass(frozen=True, slots=True)
class ProbeCommandResult:
    returncode: int
    stdout: str
    stderr: str


CommandRunner = Callable[[Sequence[str], float], ProbeCommandResult | None]
WhichFn = Callable[[str], str | None]


def _decode_subprocess_output(data: bytes | str | None) -> str:
    """Decode subprocess bytes cleanly, handling Windows ``wsl.exe`` UTF-16LE output."""

    if data is None:
        return ""
    if isinstance(data, str):
        return data.replace("\x00", "")
    if not data:
        return ""
    if b"\x00" in data:
        for encoding in ("utf-16-le", "utf-16"):
            try:
                return data.decode(encoding, errors="replace").replace("\ufeff", "").replace("\x00", "")
            except UnicodeDecodeError:
                continue
    return data.decode("utf-8", errors="replace").replace("\x00", "")


def default_probe_runner(
    command: Sequence[str],
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> ProbeCommandResult | None:
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=False,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return ProbeCommandResult(
        returncode=completed.returncode,
        stdout=_decode_subprocess_output(completed.stdout),
        stderr=_decode_subprocess_output(completed.stderr),
    )


def _first_line(*texts: str) -> str | None:
    for text in texts:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    return None


def _probe_wsl(
    *,
    host_os: str,
    which: WhichFn,
    runner: CommandRunner,
    timeout: float,
) -> NeMoComponentStatus:
    if host_os != "Windows":
        return NeMoComponentStatus(
            state="not_applicable",
            available=False,
            reason="WSL is only relevant on Windows hosts.",
        )
    wsl_path = which("wsl") or which("wsl.exe")
    if not wsl_path:
        return NeMoComponentStatus(
            state="unavailable",
            available=False,
            reason="wsl.exe was not found on PATH.",
        )
    result = runner([wsl_path, "--status"], timeout)
    if result is None:
        return NeMoComponentStatus(
            state="unavailable",
            available=False,
            path=wsl_path,
            reason="wsl.exe --status failed to run or timed out.",
        )
    summary = _first_line(result.stdout, result.stderr)
    lowered = f"{result.stdout}\n{result.stderr}".casefold()
    if result.returncode != 0 or "is not installed" in lowered:
        return NeMoComponentStatus(
            state="unavailable",
            available=False,
            path=wsl_path,
            detail=summary,
            reason=summary or "WSL is not installed on this Windows host.",
        )
    return NeMoComponentStatus(
        state="available",
        available=True,
        path=wsl_path,
        detail=summary or "WSL status reported healthy.",
    )


def _probe_gpus(
    *,
    which: WhichFn,
    runner: CommandRunner,
    timeout: float,
) -> tuple[NeMoComponentStatus, tuple[NeMoGpuInfo, ...]]:
    nvidia_smi = which("nvidia-smi")
    if not nvidia_smi:
        return (
            NeMoComponentStatus(
                state="unavailable",
                available=False,
                reason="nvidia-smi was not found on PATH.",
            ),
            (),
        )
    result = runner(
        [
            nvidia_smi,
            "--query-gpu=uuid,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout,
    )
    if result is None or result.returncode != 0:
        return (
            NeMoComponentStatus(
                state="unavailable",
                available=False,
                path=nvidia_smi,
                reason=_first_line(result.stderr if result else "")
                or "nvidia-smi query failed or timed out.",
            ),
            (),
        )
    gpus: list[NeMoGpuInfo] = []
    for line in result.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 4 or not fields[0] or fields[0].casefold() == "n/a":
            continue

        def _bytes(mib_text: str) -> int | None:
            try:
                value = float(mib_text) if "." in mib_text else int(mib_text)
            except ValueError:
                return None
            return int(value * 1024 * 1024)

        gpus.append(
            NeMoGpuInfo(
                uuid=fields[0],
                name=fields[1],
                vram_total_bytes=_bytes(fields[2]),
                vram_free_bytes=_bytes(fields[3]),
            )
        )
    if not gpus:
        return (
            NeMoComponentStatus(
                state="unavailable",
                available=False,
                path=nvidia_smi,
                reason="nvidia-smi did not report any usable NVIDIA GPUs.",
            ),
            (),
        )
    return (
        NeMoComponentStatus(
            state="available",
            available=True,
            path=nvidia_smi,
            detail=f"Detected {len(gpus)} NVIDIA GPU(s).",
        ),
        tuple(gpus),
    )


def _probe_docker(
    *,
    container_image: str,
    which: WhichFn,
    runner: CommandRunner,
    timeout: float,
) -> tuple[NeMoComponentStatus, NeMoComponentStatus, NeMoComponentStatus, NeMoComponentStatus]:
    docker_path = which("docker")
    if not docker_path:
        missing = NeMoComponentStatus(
            state="unavailable",
            available=False,
            reason="Docker CLI ('docker') was not found on PATH.",
        )
        unprobed_daemon = NeMoComponentStatus(
            state="unavailable",
            available=False,
            reason="Docker daemon cannot be queried because Docker CLI is missing.",
        )
        unprobed_nvidia = NeMoComponentStatus(
            state="unavailable",
            available=False,
            reason="NVIDIA container runtime cannot be verified without Docker.",
        )
        unprobed_image = NeMoComponentStatus(
            state="unprobed",
            available=False,
            detail=container_image,
            reason="Container image presence was not checked because Docker is missing.",
        )
        return missing, unprobed_daemon, unprobed_nvidia, unprobed_image

    docker_cli = NeMoComponentStatus(
        state="available",
        available=True,
        path=docker_path,
        detail="Docker CLI found on PATH.",
    )

    version_result = runner(
        [docker_path, "version", "--format", "{{.Server.Version}}"],
        timeout,
    )
    if version_result is None or version_result.returncode != 0 or not _first_line(version_result.stdout):
        err = _first_line(version_result.stderr, version_result.stdout) if version_result else None
        daemon = NeMoComponentStatus(
            state="unavailable",
            available=False,
            path=docker_path,
            reason=err or "Docker daemon is not running or unreachable.",
        )
        runtime = NeMoComponentStatus(
            state="unavailable",
            available=False,
            reason="NVIDIA container runtime cannot be verified while Docker daemon is unavailable.",
        )
        image = NeMoComponentStatus(
            state="unprobed",
            available=False,
            detail=container_image,
            reason="Container image presence was not checked while Docker daemon is unavailable.",
        )
        return docker_cli, daemon, runtime, image

    server_version = _first_line(version_result.stdout)
    daemon = NeMoComponentStatus(
        state="available",
        available=True,
        path=docker_path,
        detail=f"Docker server {server_version}",
    )

    info_result = runner(
        [docker_path, "info", "--format", "{{json .Runtimes}}"],
        timeout,
    )
    has_nvidia_runtime = False
    runtime_reason = "Docker did not report an 'nvidia' container runtime."
    if info_result is not None and info_result.returncode == 0 and info_result.stdout.strip():
        try:
            runtimes = json.loads(info_result.stdout)
        except json.JSONDecodeError:
            runtimes = None
            runtime_reason = "Could not parse Docker runtimes JSON output."
        if isinstance(runtimes, dict):
            has_nvidia_runtime = any(name.casefold() == "nvidia" for name in runtimes)
            if has_nvidia_runtime:
                runtime_reason = None
    elif info_result is None:
        runtime_reason = "docker info timed out or failed to execute."
    else:
        runtime_reason = _first_line(info_result.stderr) or runtime_reason

    nvidia_runtime = NeMoComponentStatus(
        state="available" if has_nvidia_runtime else "unavailable",
        available=has_nvidia_runtime,
        path=docker_path,
        detail="nvidia runtime registered in Docker." if has_nvidia_runtime else None,
        reason=runtime_reason,
    )

    inspect_result = runner(
        [docker_path, "image", "inspect", container_image, "--format", "{{.Id}}"],
        timeout,
    )
    if inspect_result is not None and inspect_result.returncode == 0 and _first_line(inspect_result.stdout):
        image_status = NeMoComponentStatus(
            state="available",
            available=True,
            detail=container_image,
        )
    else:
        image_status = NeMoComponentStatus(
            state="unavailable",
            available=False,
            detail=container_image,
            reason=f"Image '{container_image}' is not present locally; pull it before running.",
        )

    return docker_cli, daemon, nvidia_runtime, image_status


def probe_nemo_prerequisites(
    *,
    container_image: str = DEFAULT_CONTAINER_IMAGE,
    runner: CommandRunner | None = None,
    which: WhichFn | None = None,
    host_os: str | None = None,
    host_platform: str | None = None,
    timeout_seconds: float = PROBE_TIMEOUT_SECONDS,
) -> NeMoPrerequisiteReport:
    """Inspect real host prerequisites without installing software or faking readiness."""

    validated_image = validate_container_image(container_image)
    run_cmd = runner or default_probe_runner
    find_exe = which or shutil.which
    resolved_os = host_os if host_os is not None else platform.system()
    resolved_platform = host_platform if host_platform is not None else platform.platform()

    wsl_status = _probe_wsl(
        host_os=resolved_os,
        which=find_exe,
        runner=run_cmd,
        timeout=timeout_seconds,
    )
    docker_cli, docker_daemon, nvidia_runtime, image_status = _probe_docker(
        container_image=validated_image,
        which=find_exe,
        runner=run_cmd,
        timeout=timeout_seconds,
    )
    nvidia_smi_status, gpus = _probe_gpus(
        which=find_exe,
        runner=run_cmd,
        timeout=timeout_seconds,
    )

    blockers: list[str] = []
    if not docker_cli.available:
        blockers.append(
            docker_cli.reason or "Docker CLI is not installed on this host."
        )
    elif not docker_daemon.available:
        blockers.append(
            docker_daemon.reason or "Docker daemon is not running or reachable."
        )
    if resolved_os == "Windows" and not wsl_status.available:
        blockers.append(
            wsl_status.reason or "WSL is not installed on this Windows host."
        )
    if not nvidia_runtime.available:
        blockers.append(
            nvidia_runtime.reason or "NVIDIA container runtime is not available in Docker."
        )
    if not nvidia_smi_status.available or not gpus:
        blockers.append(
            nvidia_smi_status.reason or "No NVIDIA GPU was detected via nvidia-smi."
        )

    container_ready = (
        docker_cli.available
        and docker_daemon.available
        and nvidia_runtime.available
        and nvidia_smi_status.available
        and bool(gpus)
        and (resolved_os != "Windows" or wsl_status.available)
    )

    return NeMoPrerequisiteReport(
        host_os=resolved_os,
        host_platform=resolved_platform,
        docker_cli=docker_cli,
        docker_daemon=docker_daemon,
        nvidia_container_runtime=nvidia_runtime,
        wsl=wsl_status,
        nvidia_smi=nvidia_smi_status,
        nemo_rl_image=image_status,
        gpus=gpus,
        container_ready=container_ready,
        blockers=tuple(blockers),
    )
