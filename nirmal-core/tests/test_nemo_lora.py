from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from nirmal.core.errors import PrerequisiteUnavailableError, ValidationFailure
from nirmal.nemo_lora import (
    DEFAULT_CONTAINER_IMAGE,
    NEMO_ADAPTER_FAMILY,
    NEMO_FRAMEWORK_QLORA_GUIDE_URL,
    DropoutPosition,
    LoraAInit,
    NeMoAdapterRecord,
    NeMoBackend,
    NeMoComponentStatus,
    NeMoExecutionStatus,
    NeMoGpuInfo,
    NeMoLoraConfig,
    NeMoMountRole,
    NeMoMountSpec,
    NeMoPrerequisiteReport,
    NeMoRunRequest,
    NeMoWorkflow,
    ProbeCommandResult,
    assert_safe_argv,
    build_nemo_rl_plan,
    describe_qlora_status,
    prepare_nemo_rl_run,
    probe_nemo_prerequisites,
    run_nemo_rl_plan,
    validate_config_path,
    validate_hydra_override,
    validate_model_id,
)


def _unavailable_windows_report() -> NeMoPrerequisiteReport:
    return probe_nemo_prerequisites(
        host_os="Windows",
        host_platform="Windows-11-test",
        which=lambda name: r"C:\Windows\System32\wsl.exe" if name in {"wsl", "wsl.exe"} else None,
        runner=lambda cmd, timeout: ProbeCommandResult(
            returncode=1,
            stdout="",
            stderr="The Windows Subsystem for Linux is not installed. You can install by running 'wsl.exe --install'.",
        ),
    )


def _ready_linux_report(*, image_present: bool = True) -> NeMoPrerequisiteReport:
    def which(name: str) -> str | None:
        return {"docker": "/usr/bin/docker", "nvidia-smi": "/usr/bin/nvidia-smi"}.get(name)

    def runner(cmd: list[str] | tuple[str, ...], timeout: float) -> ProbeCommandResult:
        if cmd[1] == "version":
            return ProbeCommandResult(0, "27.5.1\n", "")
        if cmd[1] == "info":
            return ProbeCommandResult(0, json.dumps({"nvidia": {"path": "nvidia-container-runtime"}, "runc": {}}), "")
        if cmd[1:3] == ["image", "inspect"]:
            return ProbeCommandResult(0, "sha256:" + "a" * 64 + "\n", "") if image_present else ProbeCommandResult(1, "", "Error: No such image")
        if cmd[0].endswith("nvidia-smi"):
            return ProbeCommandResult(0, "GPU-1234, NVIDIA A100-SXM4-80GB, 81920, 80000\n", "")
        raise AssertionError(f"Unexpected probe command: {cmd}")

    return probe_nemo_prerequisites(
        host_os="Linux",
        host_platform="Linux-6.8-test",
        which=which,
        runner=runner,
    )


class _FakeProcess:
    def __init__(
        self,
        *,
        exit_code: int = 0,
        stdout: str = "",
        stderr: str = "",
        hang: bool = False,
    ) -> None:
        self._exit_code = exit_code
        self._hang = hang
        self._terminated = False
        self.stdout = io.StringIO(stdout)
        self.stderr = io.StringIO(stderr)
        self.pid = 424242

    def poll(self) -> int | None:
        if self._hang and not self._terminated:
            return None
        return self._exit_code

    def terminate(self) -> None:
        self._terminated = True
        self._exit_code = -15

    def kill(self) -> None:
        self._terminated = True
        self._exit_code = -9

    def wait(self, timeout: float | None = None) -> int:
        self._terminated = True
        return self._exit_code


def test_documented_config_paths_and_lora_prefixes_across_all_workflows_and_backends() -> None:
    expected = [
        (NeMoWorkflow.SFT, NeMoBackend.AUTOMODEL, "examples/run_sft.py", "examples/configs/sft.yaml", "policy.automodel_cfg.lora_cfg"),
        (NeMoWorkflow.SFT, NeMoBackend.MEGATRON, "examples/run_sft.py", "examples/configs/sft.yaml", "policy.megatron_cfg.peft"),
        (NeMoWorkflow.DPO, NeMoBackend.AUTOMODEL, "examples/run_dpo.py", "examples/configs/dpo.yaml", "policy.automodel_cfg.lora_cfg"),
        (NeMoWorkflow.DPO, NeMoBackend.MEGATRON, "examples/run_dpo.py", "examples/configs/dpo.yaml", "policy.megatron_cfg.peft"),
        (NeMoWorkflow.GRPO, NeMoBackend.AUTOMODEL, "examples/run_grpo.py", "examples/configs/grpo_math_1B.yaml", "policy.automodel_cfg.lora_cfg"),
        (NeMoWorkflow.GRPO, NeMoBackend.MEGATRON, "examples/run_grpo.py", "examples/configs/grpo_math_1B_megatron.yaml", "policy.megatron_cfg.peft"),
    ]
    report = _unavailable_windows_report()
    for workflow, backend, entrypoint, config_path, prefix in expected:
        req = NeMoRunRequest(
            workflow=workflow,
            backend=backend,
            model_id="Qwen/Qwen2.5-1.5B",
            lora=NeMoLoraConfig(
                dim=16,
                alpha=32,
                dropout=0.05,
                dropout_position=DropoutPosition.POST,
                lora_A_init=LoraAInit.XAVIER,
                target_modules=("q_proj", "v_proj") if backend is NeMoBackend.AUTOMODEL else ("linear_qkv",),
                exclude_modules=("*out_proj*",) if backend is NeMoBackend.MEGATRON else (),
                match_all_linear=False,
            ),
        )
        plan = build_nemo_rl_plan(req, prerequisites=report)
        assert plan.entrypoint == entrypoint
        assert plan.config_path == config_path
        assert plan.lora_config_prefix == prefix
        assert plan.shell_free is True
        assert plan.can_execute_locally is False
        assert plan.local_training_verified is False
        assert plan.qlora_available is False
        assert f"{prefix}.enabled=true" in plan.inner_argv
        assert f"{prefix}.dim=16" in plan.inner_argv
        assert f"{prefix}.alpha=32" in plan.inner_argv
        assert f"{prefix}.lora_A_init=xavier" in plan.inner_argv
        assert plan.inner_argv[:5] == ("uv", "run", "python", entrypoint, "--config")
        assert plan.inner_argv[5] == config_path
        if backend is NeMoBackend.AUTOMODEL:
            assert "policy.automodel_cfg.enabled=true" in plan.overrides
            assert "policy.megatron_cfg.enabled=false" in plan.overrides
            assert "policy.automodel_cfg.lora_cfg.use_triton=true" in plan.overrides
        else:
            assert "policy.automodel_cfg.enabled=false" in plan.overrides
            assert "policy.megatron_cfg.enabled=true" in plan.overrides
            assert 'policy.megatron_cfg.peft.exclude_modules=["*out_proj*"]' in plan.overrides
        if workflow is NeMoWorkflow.GRPO and backend is NeMoBackend.MEGATRON:
            assert "policy.generation.lora_refit_mode=merged" in plan.overrides
        else:
            assert not any(item.startswith("policy.generation.lora_refit_mode=") for item in plan.overrides)


def test_automodel_tp_gt_1_requires_triton_disabled() -> None:
    with pytest.raises(ValidationError, match="use_triton"):
        NeMoRunRequest(
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.AUTOMODEL,
            model_id="Qwen/Qwen2.5-1.5B",
            tensor_parallel_size=2,
            lora=NeMoLoraConfig(use_triton=True),
        )

    req = NeMoRunRequest(
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        model_id="Qwen/Qwen2.5-1.5B",
        tensor_parallel_size=2,
        lora=NeMoLoraConfig(use_triton=False),
    )
    plan = build_nemo_rl_plan(req, prerequisites=_unavailable_windows_report())
    assert "policy.automodel_cfg.tensor_parallel_size=2" in plan.overrides
    assert "policy.automodel_cfg.lora_cfg.use_triton=false" in plan.overrides


def test_megatron_warns_for_uncurated_model_family() -> None:
    req = NeMoRunRequest(
        workflow=NeMoWorkflow.GRPO,
        backend=NeMoBackend.MEGATRON,
        model_id="custom-org/custom-llm-3b",
    )
    plan = build_nemo_rl_plan(req, prerequisites=_unavailable_windows_report())
    assert any("curated NeMo RL Megatron-Bridge" in warning for warning in plan.warnings)


def test_qlora_is_distinct_and_unavailable() -> None:
    status = describe_qlora_status()
    assert status.available is False
    assert status.distinct_from_nemo_rl is True
    assert status.runtime_family == "nemo_framework"
    assert status.documentation_url == NEMO_FRAMEWORK_QLORA_GUIDE_URL

    with pytest.raises(ValidationFailure, match="QLoRA"):
        NeMoRunRequest(
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.AUTOMODEL,
            model_id="Qwen/Qwen2.5-1.5B",
            quantization="nf4",
        )
    with pytest.raises(ValidationFailure, match="QLoRA"):
        validate_config_path("examples/configs/sft_qlora.yaml")
    with pytest.raises(ValidationFailure, match="QLoRA"):
        validate_hydra_override(
            "policy.bitsandbytes_4bit=true",
            workflow="sft",
            backend="automodel",
        )


@pytest.mark.parametrize(
    "bad_model",
    [
        "kiyo-ltx-v1.2",
        "open-jasna-ltx",
        "ltx-2.5-ic-loras",
        "seedvr2-3b",
        "rfdetr-seg-medium",
        "Lightricks/LTX-2-video",
        "org/my-vsr-model",
        "org/model;rm -rf /",
        "org/model$(id)",
        "-flag/model",
        "https://huggingface.co/Qwen/Qwen2.5-1.5B",
        "org/../evil",
        "not_a_repo_id",
    ],
)
def test_rejects_video_models_and_unsafe_model_ids(bad_model: str) -> None:
    with pytest.raises(ValidationFailure):
        validate_model_id(bad_model)


@pytest.mark.parametrize(
    "bad_path",
    [
        "relative/adapter",
        "\\\\server\\share\\adapter",
        "/adapters/../etc/adapter",
        "/adapters/x;rm -rf",
        "C:\\",
    ],
)
def test_adapter_record_rejects_unsafe_adapter_paths(bad_path: str) -> None:
    # Field validators raise ValidationFailure (not ValueError), so pydantic does not wrap it.
    with pytest.raises((ValidationError, ValidationFailure)):
        NeMoAdapterRecord(
            base_model_id="Qwen/Qwen2.5-1.5B",
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.AUTOMODEL,
            lora_config_prefix="policy.automodel_cfg.lora_cfg",
            adapter_path=bad_path,
            sha256="a" * 64,
            license_id="Apache-2.0",
        )


def test_adapter_record_enforces_separation_and_backend_prefix() -> None:
    rec = NeMoAdapterRecord(
        base_model_id="Qwen/Qwen2.5-1.5B",
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        lora_config_prefix="policy.automodel_cfg.lora_cfg",
        adapter_path="/adapters/qwen-sft",
        sha256="A" * 64,
        license_id="Apache-2.0",
    )
    assert rec.adapter_family == NEMO_ADAPTER_FAMILY
    assert rec.is_video_adapter is False
    assert rec.sha256 == "a" * 64

    with pytest.raises(ValidationError, match="lora_config_prefix"):
        NeMoAdapterRecord(
            base_model_id="Qwen/Qwen2.5-1.5B",
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.MEGATRON,
            lora_config_prefix="policy.automodel_cfg.lora_cfg",
            adapter_path="/adapters/qwen-sft",
            sha256="a" * 64,
            license_id="Apache-2.0",
        )


@pytest.mark.parametrize(
    "override",
    [
        "--config=/etc/passwd",
        "+policy.evil=1",
        "++hydra.run.dir=/tmp",
        "~policy.model_name",
        "policy.model_name=Qwen/Qwen2.5-1.5B",
        "policy.automodel_cfg.enabled=true",
        "policy.automodel_cfg.lora_cfg.dim=64",
        "policy.generation.lora_refit_mode=native",
        "cluster.gpus_per_node=1;id",
        "logger.wandb.name=$(whoami)",
        "logger.wandb.name=`id`",
        "logger.log_dir=${hydra:runtime.cwd}",
        "data.train_data_path=/etc/shadow",
        "data.train_data_path=/data/../etc/passwd",
        "grpo.num_prompts_per_step=8",  # wrong workflow for sft
        "policy.megatron_cfg.tensor_model_parallel_size=2",  # wrong backend for automodel
        "sft.lr=nan",
        "sft.lr=0",
        "sft.max_num_steps=10\nrm",
        "policy.precision=fp4",
    ],
)
def test_hydra_override_injection_and_allowlist_checks(override: str) -> None:
    with pytest.raises(ValidationFailure):
        validate_hydra_override(override, workflow="sft", backend="automodel")


def test_hydra_override_accepts_safe_allowlisted_values() -> None:
    assert validate_hydra_override("sft.lr=2.0e-5", workflow="sft", backend="automodel") == "sft.lr=2.0e-5"
    assert validate_hydra_override("cluster.gpus_per_node=4", workflow="sft", backend="automodel") == "cluster.gpus_per_node=4"
    assert validate_hydra_override("data.train_data_path=/data/train.jsonl", workflow="sft", backend="automodel") == "data.train_data_path=/data/train.jsonl"
    assert validate_hydra_override("policy.precision=bfloat16", workflow="grpo", backend="megatron") == "policy.precision=bfloat16"
    assert validate_hydra_override("policy.megatron_cfg.use_fused_linear_logprobs=true", workflow="dpo", backend="megatron") == "policy.megatron_cfg.use_fused_linear_logprobs=true"


def test_mount_role_policies_and_path_injection_guards() -> None:
    ds = NeMoMountSpec(source="/srv/datasets", target="/data/train", role=NeMoMountRole.DATASET)
    assert ds.readonly is True
    out = NeMoMountSpec(source="/srv/out", target="/output/run1", role=NeMoMountRole.OUTPUT, readonly=False)
    assert out.readonly is False

    # Dataset/model/config must be read-only.
    with pytest.raises(ValidationError, match="read-only"):
        NeMoMountSpec(source="/srv/datasets", target="/data/train", role=NeMoMountRole.DATASET, readonly=False)
    with pytest.raises(ValidationError, match="read-only"):
        NeMoMountSpec(source="/srv/cfg.yaml", target="/opt/nemo-rl/examples/configs/custom.yaml", role=NeMoMountRole.CONFIG, readonly=False)
    # Output must be writable.
    with pytest.raises(ValidationError, match="writable"):
        NeMoMountSpec(source="/srv/out", target="/output/run1", role=NeMoMountRole.OUTPUT, readonly=True)
    # Role/target root mismatch rejected.
    with pytest.raises(ValidationError, match="target must be under"):
        NeMoMountSpec(source="/srv/datasets", target="/output/evil", role=NeMoMountRole.DATASET)
    win_ds = NeMoMountSpec(source=r"D:\datasets\llm", target="/data/train", role=NeMoMountRole.DATASET)
    assert win_ds.source == r"D:\datasets\llm"
    assert win_ds.readonly is True
    win_plan = build_nemo_rl_plan(
        NeMoRunRequest(
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.AUTOMODEL,
            model_id="Qwen/Qwen2.5-1.5B",
            mounts=(win_ds,),
        ),
        prerequisites=_unavailable_windows_report(),
    )
    assert "type=bind,source=D:/datasets/llm,target=/data/train,readonly" in win_plan.docker_argv

    # Comma/traversal/system paths/UNC/shell chars rejected.
    for bad_source in (
        "/srv/data,readonly=false",
        "/srv/../etc",
        "/etc",
        r"C:\Windows",
        r"C:\\",
        r"\\server\share\data",
        "/srv/data$(id)",
        "/srv/bad\\slash",
        "relative/path",
    ):
        with pytest.raises((ValidationError, ValidationFailure)):
            NeMoMountSpec(source=bad_source, target="/data/x", role=NeMoMountRole.DATASET)


def test_same_host_path_cannot_be_mounted_both_ro_and_rw() -> None:
    with pytest.raises(ValidationError, match="both read-only and writable"):
        NeMoRunRequest(
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.AUTOMODEL,
            model_id="Qwen/Qwen2.5-1.5B",
            mounts=(
                NeMoMountSpec(source="/srv/shared", target="/data/in", role=NeMoMountRole.DATASET, readonly=True),
                NeMoMountSpec(source="/srv/shared", target="/output/out", role=NeMoMountRole.OUTPUT, readonly=False),
            ),
        )


@pytest.mark.parametrize(
    "readonly_source,writable_source",
    [
        ("/srv/kukkiri-weights", "/srv/kukkiri-weights/checkpoints"),
        ("/srv/kukkiri-weights/model", "/srv/kukkiri-weights"),
        (r"D:\models\weights", r"d:\models"),
    ],
)
def test_readonly_and_writable_mount_sources_cannot_overlap_by_ancestry(
    readonly_source: str,
    writable_source: str,
) -> None:
    with pytest.raises(ValidationError, match="overlap across read-only and writable"):
        NeMoRunRequest(
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.AUTOMODEL,
            model_id="Qwen/Qwen2.5-1.5B",
            mounts=(
                NeMoMountSpec(
                    source=readonly_source,
                    target="/data/model",
                    role=NeMoMountRole.MODEL,
                    readonly=True,
                ),
                NeMoMountSpec(
                    source=writable_source,
                    target="/checkpoints/run",
                    role=NeMoMountRole.CHECKPOINTS,
                    readonly=False,
                ),
            ),
        )


def test_readonly_and_writable_sibling_sources_do_not_overlap() -> None:
    request = NeMoRunRequest(
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        model_id="Qwen/Qwen2.5-1.5B",
        mounts=(
            NeMoMountSpec(
                source="/srv/weights",
                target="/data/model",
                role=NeMoMountRole.MODEL,
                readonly=True,
            ),
            NeMoMountSpec(
                source="/srv/weights-output",
                target="/checkpoints/run",
                role=NeMoMountRole.CHECKPOINTS,
                readonly=False,
            ),
        ),
    )
    assert len(request.mounts) == 2


def test_runtime_mounts_reject_symlink_alias_overlap(tmp_path: Path) -> None:
    from nirmal.nemo_lora.runner import _validate_runtime_mounts

    actual_root = tmp_path / "actual"
    weights_dir = actual_root / "weights"
    weights_dir.mkdir(parents=True)
    writable_alias = tmp_path / "writable-alias"
    try:
        writable_alias.symlink_to(actual_root, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks are unavailable on this host: {exc}")

    mounts = (
        NeMoMountSpec(
            source=str(weights_dir),
            target="/data/model",
            role=NeMoMountRole.MODEL,
            readonly=True,
        ),
        NeMoMountSpec(
            source=str(writable_alias),
            target="/checkpoints/run",
            role=NeMoMountRole.CHECKPOINTS,
            readonly=False,
        ),
    )
    with pytest.raises(ValidationFailure, match="overlap across read-only and writable"):
        _validate_runtime_mounts(mounts, create_output_dirs=False)


def test_env_var_allowlist_and_secret_name_only_forwarding() -> None:
    with pytest.raises(ValidationFailure, match="not allowlisted"):
        NeMoRunRequest(
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.AUTOMODEL,
            model_id="Qwen/Qwen2.5-1.5B",
            env_vars=("HF_TOKEN=sk-secret",),
        )

    req = NeMoRunRequest(
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        model_id="Qwen/Qwen2.5-1.5B",
        env_vars=("HF_HOME", "HF_TOKEN", "WANDB_API_KEY"),
    )
    plan = build_nemo_rl_plan(req, prerequisites=_unavailable_windows_report())
    assert "-e" in plan.docker_argv
    for secret in ("HF_TOKEN", "WANDB_API_KEY"):
        idx = plan.docker_argv.index(secret)
        assert plan.docker_argv[idx - 1] == "-e"
        assert "=" not in plan.docker_argv[idx]


def test_assert_safe_argv_blocks_shells_and_control_bytes() -> None:
    for bad in (
        ["bash", "-c", "echo hi"],
        ["/bin/sh", "-c", "ls"],
        ["powershell.exe", "-Command", "dir"],
        ["docker", "run\n--privileged"],
        ["docker", "bad\x00arg"],
        [],
    ):
        with pytest.raises(ValidationFailure):
            assert_safe_argv(bad)


def test_windows_probe_parses_utf16_wsl_output_and_reports_missing_docker() -> None:
    utf16_err = "The Windows Subsystem for Linux is not installed.".encode("utf-16-le")
    from nirmal.nemo_lora.probe import _decode_subprocess_output

    decoded = _decode_subprocess_output(utf16_err)
    assert "Windows Subsystem for Linux is not installed" in decoded

    report = _unavailable_windows_report()
    assert report.docker_cli.available is False
    assert report.docker_daemon.available is False
    assert report.nvidia_container_runtime.available is False
    assert report.wsl.available is False
    assert report.container_ready is False
    assert report.local_training_verified is False
    assert report.qlora.available is False
    assert len(report.blockers) >= 3


def test_live_host_probe_never_fakes_readiness() -> None:
    report = probe_nemo_prerequisites()
    assert report.local_training_verified is False
    assert report.qlora.available is False
    # On this Windows host Docker and WSL are absent; assert truthful failure if unavailable.
    if not report.docker_cli.available or not report.wsl.available:
        assert report.container_ready is False
        assert report.blockers
        req = NeMoRunRequest(
            workflow=NeMoWorkflow.SFT,
            backend=NeMoBackend.AUTOMODEL,
            model_id="Qwen/Qwen2.5-1.5B",
        )
        with pytest.raises(PrerequisiteUnavailableError):
            prepare_nemo_rl_run(req, prerequisites=report, require_ready=True)


def test_linux_probe_detects_ready_runtime_and_missing_image() -> None:
    ready = _ready_linux_report(image_present=True)
    assert ready.container_ready is True
    assert ready.wsl.state == "not_applicable"
    assert ready.nemo_rl_image.available is True
    assert ready.local_training_verified is False
    assert len(ready.gpus) == 1

    missing_img = _ready_linux_report(image_present=False)
    assert missing_img.container_ready is True
    assert missing_img.nemo_rl_image.available is False


def test_plan_is_not_executable_when_runtime_ready_but_image_missing() -> None:
    req = NeMoRunRequest(
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        model_id="Qwen/Qwen2.5-1.5B",
    )
    missing_img_report = _ready_linux_report(image_present=False)
    assert missing_img_report.container_ready is True

    plan = build_nemo_rl_plan(req, prerequisites=missing_img_report)
    assert plan.can_execute_locally is False
    assert any("not present locally" in item for item in plan.execution_blockers)
    with pytest.raises(PrerequisiteUnavailableError, match="not present locally"):
        prepare_nemo_rl_run(req, prerequisites=missing_img_report, require_ready=True)

    ready_plan = build_nemo_rl_plan(req, prerequisites=_ready_linux_report(image_present=True))
    assert ready_plan.can_execute_locally is True
    assert ready_plan.execution_blockers == ()
    assert not any("cached locally" in item for item in ready_plan.warnings)


def test_runner_refuses_when_prerequisites_missing_or_image_absent() -> None:
    req = NeMoRunRequest(
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        model_id="Qwen/Qwen2.5-1.5B",
    )
    win_report = _unavailable_windows_report()
    plan = build_nemo_rl_plan(req, prerequisites=win_report)
    with pytest.raises(PrerequisiteUnavailableError, match="Docker/WSL runtime unavailable"):
        run_nemo_rl_plan(plan, prerequisites=win_report)

    missing_img_report = _ready_linux_report(image_present=False)
    plan_linux = build_nemo_rl_plan(req, prerequisites=missing_img_report, docker_executable="/usr/bin/docker")
    with pytest.raises(PrerequisiteUnavailableError, match="not present locally"):
        run_nemo_rl_plan(plan_linux, prerequisites=missing_img_report)


def test_runner_executes_verified_argv_with_ro_and_rw_mounts_and_no_shell(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    output_dir = tmp_path / "output"
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text("sft: {}\n", encoding="utf-8")

    report = _ready_linux_report(image_present=True)
    req = NeMoRunRequest(
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        model_id="Qwen/Qwen2.5-1.5B",
        config_path="examples/configs/custom.yaml",
        container_image=DEFAULT_CONTAINER_IMAGE,
        mounts=(
            NeMoMountSpec(source=str(dataset_dir), target="/data/train", role=NeMoMountRole.DATASET, readonly=True),
            NeMoMountSpec(source=str(cfg_file), target="/opt/nemo-rl/examples/configs/custom.yaml", role=NeMoMountRole.CONFIG, readonly=True),
            NeMoMountSpec(source=str(output_dir), target="/output/run1", role=NeMoMountRole.OUTPUT, readonly=False),
        ),
    )
    plan = build_nemo_rl_plan(req, prerequisites=report, docker_executable="/usr/bin/docker")
    seen_argv: list[tuple[str, ...]] = []

    def fake_popen(argv):
        seen_argv.append(tuple(argv))
        return _FakeProcess(exit_code=0, stdout="ok line\n", stderr="")

    result = run_nemo_rl_plan(
        plan,
        prerequisites=report,
        create_output_dirs=True,
        container_name="nirmal-nemo-0123456789ab",
        popen_factory=fake_popen,
        poll_interval_seconds=0.005,
    )
    assert result.status is NeMoExecutionStatus.COMPLETED
    assert result.exit_code == 0
    assert result.stdout_tail == "ok line"
    assert result.live_execution_verified_in_repo is False
    assert output_dir.is_dir()
    assert len(seen_argv) == 1
    argv = seen_argv[0]
    assert argv[:4] == ("/usr/bin/docker", "run", "--name", "nirmal-nemo-0123456789ab")
    mount_args = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--mount"]
    assert any("target=/data/train,readonly" in m for m in mount_args)
    assert any("target=/opt/nemo-rl/examples/configs/custom.yaml,readonly" in m for m in mount_args)
    assert any("target=/output/run1" in m and "readonly" not in m for m in mount_args)


def test_runner_detects_tampered_plan_and_missing_readonly_mount(tmp_path: Path) -> None:
    report = _ready_linux_report(image_present=True)
    req = NeMoRunRequest(
        workflow=NeMoWorkflow.DPO,
        backend=NeMoBackend.MEGATRON,
        model_id="Qwen/Qwen2.5-1.5B",
        mounts=(
            NeMoMountSpec(source=str(tmp_path / "missing_data"), target="/data/dpo", role=NeMoMountRole.DATASET, readonly=True),
        ),
    )
    plan = build_nemo_rl_plan(req, prerequisites=report, docker_executable="/usr/bin/docker")
    with pytest.raises(ValidationFailure, match="does not exist"):
        run_nemo_rl_plan(plan, prerequisites=report, verify_mount_paths=True)

    tampered = plan.model_copy(update={"docker_argv": (*plan.docker_argv[:2], "--privileged", *plan.docker_argv[2:])})
    with pytest.raises(ValidationFailure, match="plan_sha256 mismatch"):
        run_nemo_rl_plan(tampered, prerequisites=report, verify_mount_paths=False)


def test_runner_handles_timeout_and_cancel_with_container_stop() -> None:
    report = _ready_linux_report(image_present=True)
    req = NeMoRunRequest(
        workflow=NeMoWorkflow.GRPO,
        backend=NeMoBackend.MEGATRON,
        model_id="Qwen/Qwen2.5-1.5B",
    )
    plan = build_nemo_rl_plan(req, prerequisites=report, docker_executable="/usr/bin/docker")
    stopped: list[tuple[str, ...]] = []

    def fake_ctl(cmd, timeout):
        stopped.append(tuple(cmd))
        return ProbeCommandResult(0, "nirmal-nemo-abcdef012345\n", "")

    timed = run_nemo_rl_plan(
        plan,
        prerequisites=report,
        timeout_seconds=0.05,
        container_name="nirmal-nemo-abcdef012345",
        verify_mount_paths=False,
        popen_factory=lambda argv: _FakeProcess(hang=True),
        control_runner=fake_ctl,
        poll_interval_seconds=0.005,
    )
    assert timed.status is NeMoExecutionStatus.TIMED_OUT
    assert stopped == [("/usr/bin/docker", "stop", "--time", "5", "nirmal-nemo-abcdef012345")]

    stopped.clear()
    cancel = threading.Event()

    def cancel_soon() -> None:
        time.sleep(0.02)
        cancel.set()

    thread = threading.Thread(target=cancel_soon)
    thread.start()
    try:
        cancelled = run_nemo_rl_plan(
            plan,
            prerequisites=report,
            timeout_seconds=5.0,
            cancel_event=cancel,
            container_name="nirmal-nemo-111122223333",
            verify_mount_paths=False,
            popen_factory=lambda argv: _FakeProcess(hang=True),
            control_runner=fake_ctl,
            poll_interval_seconds=0.005,
        )
    finally:
        thread.join(timeout=2.0)

    assert cancelled.status is NeMoExecutionStatus.CANCELLED
    assert stopped == [("/usr/bin/docker", "stop", "--time", "5", "nirmal-nemo-111122223333")]
