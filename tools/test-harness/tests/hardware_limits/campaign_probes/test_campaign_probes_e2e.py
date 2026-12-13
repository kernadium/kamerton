"""End-to-end real load_device_limits, rung substitution checks, and GPU memory probe tests."""

from __future__ import annotations

import copy
import json
import statistics
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

import pytest
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probe_state import atomic_write_canonical_json
from kamerton_benchmark.hardware_limits.campaign_probes import (
    COPY_BYTES,
    CPU_LADDER,
    GPU_FORMATS,
    GPU_LADDER,
    CampaignProbeHooks,
    CampaignProbeOptions,
    CommandRunner,
    run_or_resume_campaign_probes,
    run_or_reuse_gpu_memory_probe,
)
from kamerton_benchmark.hardware_limits.context import context_binding, observe_power_policy
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_report import (
    _source_byte,
    _source_sha256,
    load_verified_cpu_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.probe_reports.output_witness import (
    uniform_copy_sha256,
    uniform_output_sha256,
)
from kamerton_benchmark.hardware_limits.probe_reports.roof_probe_report import (
    load_verified_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.task_limits import load_device_limits
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue, require_object
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease

from hardware_limits.campaign_probes_test_support import (
    add_discovery_files,
    advance_git_commit,
    build_verified_receipt,
    copy_envelope_schema,
    init_git_repo,
    make_fake_builder,
    make_fake_gnu_cxx,
    make_gpu_memory_envelope,
)
from hardware_limits.hardware_limits_cpu_support import (
    create_cpu_roof_probe_fixture,
    recompute_execution_binding_sha256,
)
from hardware_limits.hardware_limits_cpu_support import (
    recompute_measurement_binding_sha256 as recompute_cpu_measurement_binding,
)
from hardware_limits.hardware_limits_e2e_support import (
    STRIX_CPU,
    copy_hardware_config,
    stage_fake_sys_and_proc,
)
from hardware_limits.hardware_limits_rocm_support import (
    create_roof_probe_fixture,
    recompute_binding_sha256,
)
from hardware_limits.hardware_limits_rocm_support import (
    recompute_measurement_binding_sha256 as recompute_rocm_measurement_binding,
)

_COPY_BYTES_INT = int(COPY_BYTES)
_CPU_COPY_SHA256 = _source_sha256(_COPY_BYTES_INT)
_GPU_COPY_SHA256 = uniform_copy_sha256(_COPY_BYTES_INT)
_ALLOC_BYTES = 3072 << 20
_CPU_LARGEST_SIZE = CPU_LADDER[-1]
_CPU_MIDDLE_SIZE = CPU_LADDER[1]


def _recompute_raw_samples(raw_samples: JsonObject, work: int) -> None:
    durations = [
        int(str(val)) for val in cast(list[object], raw_samples["sample_durations_nanoseconds"])
    ]
    iters = int(str(raw_samples["iterations_per_sample"]))
    rates = [work * iters * 1_000_000_000.0 / dur for dur in durations]
    raw_samples["samples_per_second"] = list(rates)
    raw_samples["median_per_second"] = float(statistics.median(rates))


def _customize_report(
    template: JsonObject,
    size: int,
    *,
    target: Literal["cpu", "gpu"],
    formats: tuple[str, str] = ("fp32", "fp32"),
) -> JsonObject:
    doc = copy.deepcopy(template)
    operand, output = formats
    compute = require_object(doc["compute"], "compute")
    compute["datatype"] = operand
    compute["output_datatype"] = output
    compute["dimensions"] = {"rows": str(size), "columns": str(size), "contraction": str(size)}
    operations = 2 * size * size * size
    compute["operations_per_iteration"] = str(operations)
    raw_compute = require_object(compute["raw_samples"], "raw")
    sample_count = len(cast(list[object], raw_compute["sample_durations_nanoseconds"]))
    output_sha = uniform_output_sha256(float(size), size * size, output, "little")
    witness = require_object(compute["correctness_witness"], "witness")
    witness["expected_output_sha256"] = output_sha
    witness["observed_output_sha256"] = [output_sha] * sample_count
    if target == "cpu":
        witness["expected_value"] = size
        witness["observed_values"] = [size] * sample_count
    _recompute_raw_samples(raw_compute, operations)

    bw = require_object(doc["memory_bandwidth"], "bw")
    transferred = 2 * _COPY_BYTES_INT
    bw.update(
        buffer_bytes=COPY_BYTES,
        read_bytes_per_iteration=COPY_BYTES,
        written_bytes_per_iteration=COPY_BYTES,
        transferred_bytes_per_iteration=str(transferred),
    )
    bw_witness = require_object(bw["correctness_witness"], "bw witness")
    if target == "cpu":
        bw["working_set_bytes"] = str(transferred)
        offsets = (0, _COPY_BYTES_INT // 2, _COPY_BYTES_INT - 1)
        boundaries: list[JsonValue] = [_source_byte(offset) for offset in offsets]
        bw_witness.update(
            poison_offsets=[str(offset) for offset in offsets],
            expected_boundary_bytes=boundaries,
            poison_bytes=[int(str(val)) ^ 0xFF for val in boundaries],
            observed_boundary_bytes=[list(boundaries) for _ in range(sample_count)],
            source_sha256=_CPU_COPY_SHA256,
            observed_destination_sha256=[_CPU_COPY_SHA256] * sample_count,
        )
        recompute_meas = recompute_cpu_measurement_binding
    else:
        bw_witness["expected_output_sha256"] = _GPU_COPY_SHA256
        bw_witness["observed_output_sha256"] = [_GPU_COPY_SHA256] * sample_count
        recompute_meas = recompute_rocm_measurement_binding
    _recompute_raw_samples(require_object(bw["raw_samples"], "raw"), transferred)

    new_meas = recompute_meas(doc)
    require_object(doc["measurement_binding"], "meas")["sha256"] = new_meas
    compute["measurement_binding_sha256"] = new_meas
    bw["measurement_binding_sha256"] = new_meas
    return doc


def test_should_pass_matching_and_reject_substituted_when_verifying_cpu_rungs(
    tmp_path: Path,
) -> None:
    # Given: a staged Strix CPU probe fixture repo with verified report generation hooks.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    blas = add_discovery_files(sys_root, gpu_device, tmp_path)
    fixture = create_cpu_roof_probe_fixture(tmp_path / "e2e-cpu")
    repo_root = fixture.repository_root
    copy_hardware_config(repo_root)
    binding = require_object(fixture.document["execution_binding"], "binding")
    require_object(binding["cpu"], "cpu")["model_name"] = STRIX_CPU
    new_bind = recompute_execution_binding_sha256(binding)
    binding["sha256"] = new_bind
    for role in ("compute", "memory_bandwidth"):
        require_object(fixture.document[role], role)["execution_binding_sha256"] = new_bind
    power = observe_power_policy(sys_root, gpu_pci_bus_id=None, proc_root=proc_root)
    substitute_4096 = [False]

    def _acquire(plan: Acquisition, _gpu_lock: Path | None) -> JsonObject:
        size = int(plan.native_arguments[plan.native_arguments.index("--matrix-rows") + 1])
        actual_size = _CPU_MIDDLE_SIZE if substitute_4096[0] and size == _CPU_LARGEST_SIZE else size
        doc = _customize_report(fixture.document, actual_size, target="cpu")
        plan.report.parent.mkdir(parents=True, exist_ok=True)
        plan.report.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        verified = load_verified_cpu_roof_probe_report(plan.report, repository_root=repo_root)
        ctx = context_binding(verified.artifact, power, power, {})
        return build_verified_receipt(
            repo_root,
            fixture.executable_path,
            plan.report,
            cast(JsonObject, binding["source"]),
            ctx,
        )

    hooks = CampaignProbeHooks(
        command_runner=make_fake_builder(repo_root, []),
        acquire_fn=_acquire,
        blas_search_paths=(blas,),
        gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
        cpu_runtime_verifier=lambda _build, _bin: None,
    )
    opts = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    # When: running matching CPU rungs and then substituting a 2048 report for 4096.
    outcome = run_or_resume_campaign_probes(
        repo_root, repo_root / "build/campaign-e2e-cpu", opts, hooks=hooks
    )
    # Then: matching rungs pass load_device_limits while substituted 4096 fails closed.
    assert len(outcome.succeeded_rungs) == len(CPU_LADDER)
    assert outcome.selection_path is not None
    loaded = load_device_limits(repo_root, outcome.selection_path)
    assert sorted(rung.matrix_shape for rung in loaded["CPU"].rungs) == [
        (size, size, size) for size in CPU_LADDER
    ]

    # Substituting an otherwise-valid 2048 report into the 4096 slot MUST fail closed
    substitute_4096[0] = True
    mismatched = run_or_resume_campaign_probes(
        repo_root, repo_root / "build/campaign-e2e-cpu-sub", opts, hooks=hooks
    )
    assert mismatched.failed_rungs == ("cpu-fp32-4096",)
    assert mismatched.succeeded_rungs == ("cpu-fp32-1024", "cpu-fp32-2048")


def test_should_pass_load_device_limits_when_gpu_probe_rungs_match(tmp_path: Path) -> None:
    # Given: a staged gfx1151 GPU probe fixture repo with verified report acquisition hooks.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    add_discovery_files(sys_root, gpu_device, tmp_path)
    fixture = create_roof_probe_fixture(tmp_path / "e2e-gpu")
    repo_root = fixture.repository_root
    copy_hardware_config(repo_root)
    binding = require_object(fixture.document["execution_binding"], "binding")
    device = require_object(binding["device"], "device")
    device["name"] = "AMD Radeon Graphics"
    device["architecture"] = "gfx1151"
    device["pci_bus_id"] = "0000:c3:00.0"
    new_bind = recompute_binding_sha256(binding)
    binding["sha256"] = new_bind
    for role in ("compute", "memory_bandwidth"):
        require_object(fixture.document[role], role)["execution_binding_sha256"] = new_bind
    gpu_lock = tmp_path / "probe-gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("e2e-gpu-probe", lock_path=gpu_lock):
        power = observe_power_policy(sys_root, gpu_pci_bus_id="0000:c3:00.0", proc_root=proc_root)

    def _acquire(plan: Acquisition, lock: Path | None) -> JsonObject:
        assert lock == gpu_lock
        args = plan.native_arguments
        size = int(args[args.index("--compute-rows") + 1])
        operand = args[args.index("--operand-format") + 1]
        output = args[args.index("--output-format") + 1]
        doc = _customize_report(fixture.document, size, target="gpu", formats=(operand, output))
        plan.report.parent.mkdir(parents=True, exist_ok=True)
        plan.report.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        verified = load_verified_roof_probe_report(plan.report, repository_root=repo_root)
        ctx = context_binding(verified.artifact, power, power, {})
        return build_verified_receipt(
            repo_root,
            fixture.executable_path,
            plan.report,
            cast(JsonObject, binding["source"]),
            ctx,
        )

    # When: running all GPU campaign probe rungs and loading device limits.
    outcome = run_or_resume_campaign_probes(
        repo_root,
        repo_root / "build/campaign-e2e-gpu",
        CampaignProbeOptions(
            selected_devices=frozenset({"gpu"}),
            common_lock=tmp_path / "common.lock",
            gpu_lock=gpu_lock,
            gpu_device_path=gpu_device,
            sys_root=sys_root,
        ),
        hooks=CampaignProbeHooks(
            command_runner=make_fake_builder(repo_root, []), acquire_fn=_acquire
        ),
    )
    expected_gpu_count = len(GPU_FORMATS) * len(GPU_LADDER)
    # Then: every GPU rung succeeds and passes real load_device_limits validation.
    assert len(outcome.succeeded_rungs) == expected_gpu_count
    assert outcome.selection_path is not None
    loaded = load_device_limits(repo_root, outcome.selection_path)
    assert len(loaded["GPU"].rungs) == expected_gpu_count


def _valid_gpu_memory_envelope(*, verified: bool = True, delta: int = _ALLOC_BYTES) -> JsonObject:
    return make_gpu_memory_envelope(
        alloc_bytes=_ALLOC_BYTES,
        before=64 << 20,
        after=(64 << 20) + delta,
        delta=delta,
        verified=verified,
    )


def _make_gpu_memory_runner(
    repo_root: Path,
    mode: list[Literal["fail", "pass", "unverified"]],
    calls: list[tuple[str, ...]],
) -> CommandRunner:
    def _runner(argv: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        assert cwd == repo_root.resolve()
        cmd = tuple(argv)
        calls.append(cmd)
        if mode[0] == "fail":
            err_env = {
                "schema": "kamerton.benchmark-command-envelope/v1",
                "command": "probe-gpu-memory",
                "status": "error",
                "data": None,
                "errors": [{"code": "BENCH_MEMORY_PROBE", "message": "gpu_delta_below_expected"}],
            }
            return subprocess.CompletedProcess(cmd, 1, json.dumps(err_env), "")
        if mode[0] == "unverified":
            return subprocess.CompletedProcess(
                cmd, 0, json.dumps(_valid_gpu_memory_envelope(verified=False)), ""
            )
        return subprocess.CompletedProcess(
            cmd, 0, json.dumps(_valid_gpu_memory_envelope(verified=True)), ""
        )

    return _runner


def test_should_skip_cpu_and_record_failures_when_probing_gpu_memory(tmp_path: Path) -> None:
    # Given: a fixture repo and GPU memory runner configured for failing and unverified runs.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    copy_envelope_schema(repo_root)
    state_root = repo_root / "build/state-mem-fail"
    calls: list[tuple[str, ...]] = []
    mode: list[Literal["fail", "pass", "unverified"]] = ["fail"]
    runner = _make_gpu_memory_runner(repo_root, mode, calls)

    # When: running the probe for CPU-only, failing GPU, and unverified GPU modes.
    skipped = run_or_reuse_gpu_memory_probe(
        repo_root, state_root, frozenset({"cpu"}), command_runner=runner
    )
    # Then: CPU is not_applicable while failing and unverified GPU envelopes record failed.
    assert skipped.status == "not_applicable" and skipped.receipt_path is None and calls == []

    failed = run_or_reuse_gpu_memory_probe(
        repo_root, state_root, frozenset({"gpu"}), command_runner=runner
    )
    assert failed.status == "failed" and failed.exit_code == 1
    assert failed.reason == "gpu_delta_below_expected"

    mode[0] = "unverified"
    unverified = run_or_reuse_gpu_memory_probe(
        repo_root, state_root, frozenset({"gpu"}), command_runner=runner
    )
    assert unverified.status == "failed"


def test_should_reuse_valid_receipt_and_fail_closed_when_gpu_probe_cache_drifts(
    tmp_path: Path,
) -> None:
    # Given: a fixture repo and GPU memory runner returning a verified passing envelope.
    repo_root = tmp_path / "repo"
    head = init_git_repo(repo_root)
    copy_envelope_schema(repo_root)
    state_root = repo_root / "build/state-mem-pass"
    calls: list[tuple[str, ...]] = []
    mode: list[Literal["fail", "pass", "unverified"]] = ["pass"]
    runner = _make_gpu_memory_runner(repo_root, mode, calls)

    # When: running, reusing, tampering with cached delta bytes, and advancing git HEAD.
    passed = run_or_reuse_gpu_memory_probe(
        repo_root, state_root, frozenset({"gpu"}), command_runner=runner
    )
    # Then: valid receipts reuse once while tampered receipts and commit drift fail closed.
    assert passed.status == "passed" and passed.reused is False and passed.source_commit == head
    assert passed.receipt_path is not None and passed.receipt_path.is_file()

    reused = run_or_reuse_gpu_memory_probe(
        repo_root, state_root, frozenset({"gpu"}), command_runner=runner
    )
    assert reused.status == "passed" and reused.reused is True and len(calls) == 1

    cached_doc = json.loads(passed.receipt_path.read_text(encoding="utf-8"))
    cached_doc["envelope"]["data"]["gpu_delta_bytes"] = 100
    atomic_write_canonical_json(passed.receipt_path, cached_doc)
    with pytest.raises(BenchmarkError, match="failed verification"):
        run_or_reuse_gpu_memory_probe(
            repo_root, state_root, frozenset({"gpu"}), command_runner=runner
        )
    cached_doc["envelope"]["data"]["gpu_delta_bytes"] = _ALLOC_BYTES
    atomic_write_canonical_json(passed.receipt_path, cached_doc)

    advance_git_commit(repo_root, "new.txt")
    with pytest.raises(BenchmarkError, match="source_commit differs"):
        run_or_reuse_gpu_memory_probe(
            repo_root, state_root, frozenset({"gpu"}), command_runner=runner
        )
