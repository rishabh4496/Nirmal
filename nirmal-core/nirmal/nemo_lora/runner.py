"""Executable Docker runner with strict validation, read-only guards, timeout, and cancel."""

from __future__ import annotations

import os
import re
import signal
import stat
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from nirmal.core.errors import PrerequisiteUnavailableError, ValidationFailure

from .models import (
    _host_paths_equal,
    _readonly_writable_mount_overlap,
    NeMoExecutionResult,
    NeMoExecutionStatus,
    NeMoMountRole,
    NeMoMountSpec,
    NeMoPrerequisiteReport,
    NeMoRLRunPlan,
)
from .planner import compute_plan_sha256
from .probe import CommandRunner, default_probe_runner, probe_nemo_prerequisites
from .validation import assert_safe_argv, validate_host_path


_CONTAINER_NAME_RE = re.compile(r"^nirmal-nemo-[0-9a-f]{12}$")
_READONLY_ROLES = frozenset(
    {
        NeMoMountRole.DATASET,
        NeMoMountRole.MODEL,
        NeMoMountRole.CONFIG,
        NeMoMountRole.ADAPTER_IN,
    }
)
_OUTPUT_TAIL_CHARS = 6000
_DEFAULT_POLL_INTERVAL = 0.05


class ProcessHandle(Protocol):
    stdout: Any
    stderr: Any

    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...


PopenFactory = Callable[[Sequence[str]], ProcessHandle]


def _default_popen_factory(argv: Sequence[str]) -> ProcessHandle:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "shell": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(list(argv), **kwargs)


def _new_container_name() -> str:
    return f"nirmal-nemo-{uuid.uuid4().hex[:12]}"


def _validate_container_name(name: str) -> str:
    if not _CONTAINER_NAME_RE.fullmatch(name):
        raise ValidationFailure(
            "container_name must match 'nirmal-nemo-<12 lowercase hex chars>'"
        )
    return name


def _validate_runtime_mounts(
    mounts: Sequence[NeMoMountSpec],
    *,
    create_output_dirs: bool,
) -> None:
    resolved_sources: list[tuple[str, bool]] = []
    for mount in mounts:
        source_text = validate_host_path(mount.source, label="mount.source")
        if mount.role in _READONLY_ROLES and not mount.readonly:
            raise ValidationFailure(
                f"mount role {mount.role.value!r} must be read-only"
            )

        path = Path(source_text)
        if _has_reparse_component(path):
            raise ValidationFailure(f"mount.source cannot contain symlinks or reparse points: {source_text}")
        if mount.role in {NeMoMountRole.OUTPUT, NeMoMountRole.CHECKPOINTS}:
            if path.exists():
                if not path.is_dir():
                    raise ValidationFailure(
                        f"writable {mount.role.value} mount must be a directory: {source_text}"
                    )
            elif create_output_dirs:
                path.mkdir(parents=True, exist_ok=True)
            else:
                raise ValidationFailure(
                    f"writable {mount.role.value} mount directory does not exist: {source_text}"
                )
        elif mount.role in _READONLY_ROLES:
            if not path.exists():
                raise ValidationFailure(
                    f"read-only {mount.role.value} mount path does not exist: {source_text}"
                )
        if _has_reparse_component(path):
            raise ValidationFailure(f"mount.source cannot contain symlinks or reparse points: {source_text}")
        resolved_text = validate_host_path(str(path.resolve(strict=False)), label="mount.source")
        resolved_sources.append((resolved_text, mount.readonly))

    overlap = _readonly_writable_mount_overlap(resolved_sources)
    if overlap is not None:
        left, right = overlap
        if _host_paths_equal(left, right):
            raise ValidationFailure(
                f"host path {left!r} cannot be mounted both read-only and writable"
            )
        raise ValidationFailure(
            f"host mount sources overlap across read-only and writable mounts: {left!r} and {right!r}"
        )


def _inject_container_name(
    docker_argv: Sequence[str],
    *,
    docker_executable: str,
    container_name: str,
) -> tuple[str, ...]:
    safe_original = assert_safe_argv(docker_argv)
    if len(safe_original) < 3 or safe_original[1] != "run":
        raise ValidationFailure("plan docker_argv must be a 'docker run ...' command")
    if "--name" in safe_original or any(tok.startswith("--name=") for tok in safe_original):
        raise ValidationFailure("plan docker_argv must not pre-specify --name")
    rebuilt = [
        docker_executable,
        "run",
        "--name",
        container_name,
        *safe_original[2:],
    ]
    return assert_safe_argv(rebuilt)


def _drain_stream(stream: Any, chunks: list[str]) -> None:
    if stream is None:
        return
    tail = ""
    while True:
        try:
            data = stream.read(4096)
        except (OSError, ValueError):
            break
        if not data:
            break
        tail = (tail + data)[-_OUTPUT_TAIL_CHARS:]
        chunks[:] = [tail]


def _terminate_process(proc: ProcessHandle) -> None:
    if os.name == "nt":
        pid = getattr(proc, "pid", None)
        terminated_tree = False
        if isinstance(pid, int):
            try:
                result = subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                    shell=False,
                )
                terminated_tree = result.returncode == 0
            except (OSError, subprocess.SubprocessError):
                pass
        if not terminated_tree:
            try:
                proc.kill()
            except (OSError, ProcessLookupError, ValueError):
                pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
        return

    try:
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int):
            os.killpg(pid, signal.SIGTERM)
        else:
            proc.terminate()
    except (OSError, ProcessLookupError, ValueError):
        pass
    try:
        proc.wait(timeout=3.0)
        return
    except Exception:
        pass
    try:
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int):
            os.killpg(pid, signal.SIGKILL)
        else:
            proc.kill()
    except (OSError, ProcessLookupError, ValueError):
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def _has_reparse_component(path: Path) -> bool:
    current = path
    while True:
        try:
            if os.path.lexists(current):
                metadata = os.lstat(current)
                if stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & 0x400):
                    return True
        except OSError:
            return True
        parent = current.parent
        if parent == current:
            return False
        current = parent


def _stop_container_best_effort(
    *,
    docker_executable: str,
    container_name: str,
    control_runner: CommandRunner,
) -> bool:
    stop_argv = assert_safe_argv(
        [docker_executable, "stop", "--time", "5", container_name]
    )
    try:
        result = control_runner(stop_argv, 10.0)
        return result is not None and result.returncode == 0
    except Exception:
        return False


def _remove_container_best_effort(
    *,
    docker_executable: str,
    container_name: str,
    control_runner: CommandRunner,
) -> None:
    remove_argv = assert_safe_argv([docker_executable, "rm", "-f", container_name])
    for _attempt in range(2):
        try:
            result = control_runner(remove_argv, 10.0)
        except Exception:
            continue
        if result is not None and result.returncode == 0:
            return


def run_nemo_rl_plan(
    plan: NeMoRLRunPlan,
    *,
    prerequisites: NeMoPrerequisiteReport | None = None,
    timeout_seconds: float = 3600.0,
    cancel_event: threading.Event | None = None,
    container_name: str | None = None,
    create_output_dirs: bool = False,
    verify_mount_paths: bool = True,
    require_local_image: bool = True,
    popen_factory: PopenFactory | None = None,
    control_runner: CommandRunner | None = None,
    poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL,
) -> NeMoExecutionResult:
    """Execute a validated NeMo RL Docker plan when prerequisites are truly met.

    Never installs Docker/WSL, never uses ``shell=True``, and never fabricates a
    training result. Raises ``PrerequisiteUnavailableError`` when the Linux
    container runtime (or required local image) is unavailable.
    """

    if timeout_seconds <= 0:
        raise ValidationFailure("timeout_seconds must be positive")
    if poll_interval_seconds <= 0:
        raise ValidationFailure("poll_interval_seconds must be positive")

    report = (
        prerequisites
        if prerequisites is not None
        else probe_nemo_prerequisites(container_image=plan.container_image)
    )
    blockers = list(report.blockers)
    if require_local_image and report.container_ready and not report.nemo_rl_image.available:
        blockers.append(
            report.nemo_rl_image.reason
            or f"Container image '{plan.container_image}' is not present locally."
        )
    if not report.container_ready or (require_local_image and not report.nemo_rl_image.available):
        detail = "; ".join(blockers) or "NeMo RL Linux container runtime is unavailable."
        prefix = (
            "Docker/WSL runtime unavailable"
            if not report.container_ready
            else "Container image unavailable locally"
        )
        raise PrerequisiteUnavailableError(
            f"Cannot execute NeMo RL plan ({prefix}): {detail}",
            details={
                "blockers": blockers,
                "workflow": plan.workflow.value,
                "backend": plan.backend.value,
                "qlora_available": False,
                "plan_sha256": plan.plan_sha256,
            },
        )

    docker_executable = report.docker_cli.path or "docker"
    resolved_name = (
        _validate_container_name(container_name)
        if container_name is not None
        else _new_container_name()
    )
    if verify_mount_paths:
        _validate_runtime_mounts(plan.mounts, create_output_dirs=create_output_dirs)

    if compute_plan_sha256(plan) != plan.plan_sha256:
        raise ValidationFailure(
            "NeMo RL run plan failed integrity verification (plan_sha256 mismatch)"
        )

    argv = _inject_container_name(
        plan.docker_argv,
        docker_executable=docker_executable,
        container_name=resolved_name,
    )

    if cancel_event is not None and cancel_event.is_set():
        return NeMoExecutionResult(
            status=NeMoExecutionStatus.CANCELLED,
            exit_code=None,
            container_name=resolved_name,
            docker_argv=argv,
            plan_sha256=plan.plan_sha256,
            duration_seconds=0.0,
            stdout_tail="",
            stderr_tail="",
            reason="Cancelled before container launch.",
        )

    spawn = popen_factory or _default_popen_factory
    ctl = control_runner or default_probe_runner
    started = time.monotonic()

    try:
        proc = spawn(argv)
    except OSError as exc:
        raise PrerequisiteUnavailableError(
            f"Failed to start Docker executable ({type(exc).__name__}).",
            details={"container_name": resolved_name, "plan_sha256": plan.plan_sha256},
        ) from exc

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    out_thread = threading.Thread(target=_drain_stream, args=(proc.stdout, stdout_chunks), daemon=True)
    err_thread = threading.Thread(target=_drain_stream, args=(proc.stderr, stderr_chunks), daemon=True)
    out_thread.start()
    err_thread.start()

    status: NeMoExecutionStatus
    exit_code: int | None
    reason: str | None = None
    try:
        while True:
            polled = proc.poll()
            if polled is not None:
                exit_code = polled
                status = (
                    NeMoExecutionStatus.COMPLETED
                    if polled == 0
                    else NeMoExecutionStatus.FAILED
                )
                if polled != 0:
                    reason = f"Docker exited with nonzero status {polled}."
                break
            if cancel_event is not None and cancel_event.is_set():
                container_stopped = _stop_container_best_effort(
                    docker_executable=docker_executable,
                    container_name=resolved_name,
                    control_runner=ctl,
                )
                _terminate_process(proc)
                if not container_stopped:
                    _remove_container_best_effort(
                        docker_executable=docker_executable,
                        container_name=resolved_name,
                        control_runner=ctl,
                    )
                status = NeMoExecutionStatus.CANCELLED
                exit_code = proc.poll()
                reason = "Cancelled by caller; container stop requested."
                break
            if time.monotonic() - started >= timeout_seconds:
                container_stopped = _stop_container_best_effort(
                    docker_executable=docker_executable,
                    container_name=resolved_name,
                    control_runner=ctl,
                )
                _terminate_process(proc)
                if not container_stopped:
                    _remove_container_best_effort(
                        docker_executable=docker_executable,
                        container_name=resolved_name,
                        control_runner=ctl,
                    )
                status = NeMoExecutionStatus.TIMED_OUT
                exit_code = proc.poll()
                reason = f"Timed out after {timeout_seconds}s; container stop requested."
                break
            time.sleep(poll_interval_seconds)
    finally:
        out_thread.join(timeout=2.0)
        err_thread.join(timeout=2.0)

    duration = round(max(0.0, time.monotonic() - started), 6)
    stdout_tail = "".join(stdout_chunks)[-_OUTPUT_TAIL_CHARS:].strip()
    stderr_tail = "".join(stderr_chunks)[-_OUTPUT_TAIL_CHARS:].strip()
    return NeMoExecutionResult(
        status=status,
        exit_code=exit_code,
        container_name=resolved_name,
        docker_argv=argv,
        plan_sha256=plan.plan_sha256,
        duration_seconds=duration,
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
        reason=reason,
    )
