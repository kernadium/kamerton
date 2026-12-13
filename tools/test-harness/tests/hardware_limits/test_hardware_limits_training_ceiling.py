"""Tests for phase-specific training-step machine ceilings, disclosures, and public export."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import jsonschema
import pytest
from kamerton_benchmark.hardware_limits.ceiling_math import achieved_tflops
from kamerton_benchmark.hardware_limits.hardware_device_specs import (
    theoretical_bandwidth_for_device,
    theoretical_compute_for_device,
)
from kamerton_benchmark.hardware_limits.task_limits import (
    COMPUTE_PLUS_OPTIMIZER_BOUND,
    DeviceLimits,
    forward_work,
    point_is_compute,
    training_task_limit,
    training_work,
)
from kamerton_benchmark.hardware_limits.theoretical_limits import (
    CACHE_CEILING_REASON,
    WORK_BASIS_LOWER_BOUND,
    WORK_BASIS_TRAINING_MODEL,
    CeilingPayloadOptions,
    TheoreticalSpec,
    assemble_ceiling_payload,
    available_theoretical,
    ceiling_disclosure_summary,
    evaluate_forward_ceiling,
    fp16_context_payload,
    load_theoretical_device,
    not_measured_reference,
)
from kamerton_benchmark.hardware_limits.training_ceiling import (
    combined_training_formula,
    evaluate_training_ceiling,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.publication.public_rows.bundle_ceiling import (
    BundleExportContext,
    CeilingInputs,
    forward_machine_reference_from_bundle,
    hardware_limits_disclosure,
)
from kamerton_benchmark.publication.public_rows.export import (
    TrainingResultRequest,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.machine_reference import (
    MachineReferenceBinding,
    validate_machine_reference,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route
from kamerton_benchmark.publication.public_rows.validation import validate_public_result
from publication.test_public_result_bundle_export import (
    _controlled_bundle_documents,
    _install_bundle_fixture,
)

from hardware_limits.hardware_limits_e2e_support import (
    NETWORK_2,
    ROOT,
    STRIX_REL,
    observe_real_session_start,
    stage_exportable_repo,
    stage_fake_sys_and_proc,
    stage_verified_cpu_selection,
    stage_verified_gpu_selection,
)
from hardware_limits.test_hardware_limits_ceiling import _cpu_fp32_rung, _gpu_rung

_NETWORK_2_PARAMS = 75_535_872
# 2 * 16384 * (2 * (32 * 768) + 3 * (16 * 3 * 768 * 2048 + 768 * 1))
_NETWORK_2_BATCH16K_GRAPH_OPS = 7_423_389_597_696
_NETWORK_2_BATCH16K_BF16_GRAPH_BYTES = _NETWORK_2_PARAMS * 6 + 16384 * (32 * 4 + 1 * 4)
_NETWORK_2_BF16_ADAMW32_BYTES = 30 * _NETWORK_2_PARAMS
_NETWORK_2_FP32_ADAMW32_BYTES = 28 * _NETWORK_2_PARAMS


def test_should_compute_training_work_and_leave_q8_optimizer_unmodeled_when_counted() -> None:
    # Given: frozen Network 2 dimensions at batch 16,384 and batch 1 across AdamW32 and Q8.
    # When: computing training work and compute-point classification for both optimizers.
    bf16 = training_work(NETWORK_2, 16384, "bf16", optimizer="adamw32")
    fp32 = training_work(NETWORK_2, 16384, "fp32", optimizer="adamw32")
    q8_16k = training_work(NETWORK_2, 16384, "bf16", optimizer="hybrid_blockwise_adamw8bit")
    q8_b1 = training_work(NETWORK_2, 1, "bf16", optimizer="hybrid_blockwise_adamw8bit")
    # Then: AdamW32 models both phases; Q8 keeps exact graph work and compute-point status with
    # optimizer_moved_bytes left None.
    assert bf16.graph_operations == _NETWORK_2_BATCH16K_GRAPH_OPS
    assert bf16.graph_moved_bytes == _NETWORK_2_BATCH16K_BF16_GRAPH_BYTES
    assert bf16.optimizer_moved_bytes == _NETWORK_2_BF16_ADAMW32_BYTES and bf16.optimizer_modeled
    assert fp32.optimizer_moved_bytes == _NETWORK_2_FP32_ADAMW32_BYTES
    assert q8_16k.graph_operations == _NETWORK_2_BATCH16K_GRAPH_OPS
    assert q8_16k.graph_moved_bytes == _NETWORK_2_BATCH16K_BF16_GRAPH_BYTES
    assert q8_16k.optimizer_moved_bytes is None and not q8_16k.optimizer_modeled
    assert point_is_compute(q8_16k) is True and point_is_compute(q8_b1) is False


def test_should_sum_serial_graph_and_optimizer_phases_when_measured_training_limit_runs() -> None:
    # Given: GPU probes (30 TFLOPS BF16, 195 GB/s copy) and CPU FP32/copy probe (100.7 GB/s copy).
    gpu_limits = DeviceLimits("GPU", (_gpu_rung(3.0e13, 1.95e11),))
    cpu_limits = DeviceLimits("CPU", (_cpu_fp32_rung(2.0e12, 1.007e11),))
    work_16k = training_work(NETWORK_2, 16384, "bf16", optimizer="adamw32")
    work_b1 = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
    # When: deriving measured training-step limits for GPU batch 16,384, GPU batch 1, and CPU.
    gpu_16k = training_task_limit(work_16k, gpu_limits)
    gpu_b1 = training_task_limit(work_b1, gpu_limits)
    cpu_b1 = training_task_limit(work_b1, cpu_limits)
    # Then: batch 16,384 sums graph compute + optimizer bandwidth; batch 1 sums memory phases;
    # CPU without BF16 GEMM reports a partial lower bound from memory bandwidth alone.
    expected_gpu_16k = Decimal(_NETWORK_2_BATCH16K_GRAPH_OPS) / Decimal("3.0e13") + Decimal(
        _NETWORK_2_BF16_ADAMW32_BYTES
    ) / Decimal("1.95e11")
    assert gpu_16k["status"] == "measured" and gpu_16k["bound_by"] == COMPUTE_PLUS_OPTIMIZER_BOUND
    assert abs(Decimal(str(gpu_16k["seconds"])) - expected_gpu_16k) < Decimal("1e-12")
    assert gpu_b1["status"] == "measured" and gpu_b1["bound_by"] == "memory bandwidth"
    assert cpu_b1["status"] == "partial" and cpu_b1["bound_by"] == "memory bandwidth"


def test_should_keep_strix_halo_bf16_training_theoretical_empty_at_batch16384_when_evaluated() -> (
    None
):
    # Given: real strix-halo.json (derived 256 GB/s, 60 TFLOPS FP16, unpublished BF16).
    device = load_theoretical_device(ROOT, STRIX_REL)
    assert device.fp16_gpu_context is not None and device.fp16_gpu_context.note is not None
    limits = {
        "GPU": DeviceLimits("GPU", (_gpu_rung(3.0e13, 1.95e11),)),
        "CPU": DeviceLimits("CPU", (_cpu_fp32_rung(2.0e12, 1.007e11),)),
    }
    work_16k = training_work(NETWORK_2, 16384, "bf16", optimizer="adamw32")
    work_b1 = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
    q8_work = training_work(NETWORK_2, 16384, "bf16", optimizer="hybrid_blockwise_adamw8bit")
    # When: evaluating batch 16,384 GPU, batch 1 GPU/CPU, and unmodeled Q8 training ceilings.
    gpu_16k = evaluate_training_ceiling(
        work_16k, "GPU", limits=limits, device=device, observed_ns=Decimal("720000000")
    )
    gpu_b1 = evaluate_training_ceiling(
        work_b1, "GPU", limits=limits, device=device, observed_ns=Decimal("35000000")
    )
    cpu_b1 = evaluate_training_ceiling(
        work_b1, "CPU", limits=limits, device=device, observed_ns=Decimal("90000000")
    )
    cpu_16k = evaluate_training_ceiling(
        work_16k, "CPU", limits=limits, device=device, observed_ns=Decimal("46424442671.5")
    )
    unmodeled = evaluate_training_ceiling(
        q8_work, "GPU", limits=limits, device=device, observed_ns=Decimal("720000000")
    )
    # Then: batch 16,384 GPU leaves BF16 theoretical empty with FP16 context from strix-halo.json;
    # batch 1 GPU activates derived 256 GB/s; Q8 keeps graph TFLOPS with not_measured references.
    theo_16k = require_object(gpu_16k["theoretical"], "theo 16k")
    meas_16k = require_object(gpu_16k["measured_reference"], "meas 16k")
    fp16_16k = require_object(gpu_16k["fp16_context"], "fp16 16k")
    assert gpu_16k["work_basis"] == WORK_BASIS_TRAINING_MODEL
    assert theo_16k["status"] == "not_measured" and theo_16k["utilization_share"] is None
    assert meas_16k["status"] == "measured" and meas_16k["bound_by"] == COMPUTE_PLUS_OPTIMIZER_BOUND
    assert fp16_16k["peak_tflops"] == "60" and fp16_16k["note"] == device.fp16_gpu_context.note
    assert fp16_16k["source_is_archive_capture"] is True
    assert gpu_16k["matrix_operations"] == _NETWORK_2_BATCH16K_GRAPH_OPS
    assert gpu_16k["achieved_matrix_tflops"] == achieved_tflops(
        _NETWORK_2_BATCH16K_GRAPH_OPS, Decimal("720000000")
    )
    theo_b1_gpu = require_object(gpu_b1["theoretical"], "theo b1 gpu")
    assert theo_b1_gpu["status"] == "available" and theo_b1_gpu["bound_by"] == "memory bandwidth"
    assert Decimal("0.29") < Decimal(str(theo_b1_gpu["utilization_share"])) < Decimal("0.32")
    assert require_object(cpu_b1["theoretical"], "theo b1 cpu")["status"] == "not_measured"
    assert require_object(cpu_b1["measured_reference"], "meas b1 cpu")["status"] == "partial"
    assert require_object(cpu_16k["theoretical"], "theo 16k cpu")["status"] == "not_measured"
    assert require_object(cpu_16k["measured_reference"], "meas 16k cpu")["status"] == "partial"
    assert cpu_b1["fp16_context"] is None
    assert require_object(unmodeled["theoretical"], "q8 theo")["status"] == "not_measured"
    assert require_object(unmodeled["measured_reference"], "q8 meas")["status"] == "not_measured"
    assert unmodeled["matrix_operations"] == _NETWORK_2_BATCH16K_GRAPH_OPS
    assert unmodeled["achieved_matrix_tflops"] == achieved_tflops(
        _NETWORK_2_BATCH16K_GRAPH_OPS, Decimal("720000000")
    )


def test_should_evaluate_published_training_ceiling_and_audits_when_both_rates_published() -> None:
    # Given: real h100-sxm.json (dense BF16 derived peak + 3.35 TB/s bandwidth) and a
    # faster-than-theoretical synthetic probe/engine to trigger all three mismatch audit flags.
    device = load_theoretical_device(ROOT, Path("benchmarks/hardware/devices/h100-sxm.json"))
    limits = {"GPU": DeviceLimits("GPU", (_gpu_rung(1.2e15, 4.0e12),))}
    work = training_work(NETWORK_2, 16384, "bf16", optimizer="adamw32")
    # When: evaluating an unrealistically fast 5 ms training step.
    ceiling = evaluate_training_ceiling(
        work, "GPU", limits=limits, device=device, observed_ns=Decimal("5000000")
    )
    disclosure = ceiling_disclosure_summary(ceiling, "GPU")
    # Then: theoretical uses compute + optimizer bandwidth, ratios stay > 1.0 unclipped, all three
    # mismatch audit flags fire, and publication-assessment schema validates the disclosure.
    theo = require_object(ceiling["theoretical"], "theo")
    audit = require_object(ceiling["audit"], "audit")
    assert theo["status"] == "available" and theo["bound_by"] == COMPUTE_PLUS_OPTIMIZER_BOUND
    assert Decimal(str(theo["utilization_share"])) > Decimal("1.5")
    assert audit == {
        "measured_reference_exceeds_theoretical": True,
        "engine_exceeds_theoretical": True,
        "engine_exceeds_measured_reference": True,
    }
    pub_schema = json.loads(
        (ROOT / "benchmarks/schemas/publication-assessment.schema.json").read_bytes()
    )
    hw_schema = pub_schema["properties"]["disclosures"]["properties"]["hardware_limits"]
    jsonschema.Draft202012Validator(hw_schema).validate(disclosure)


def _stage_gpu_training_bundle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile_id: str,
    *,
    optimizer_variant: str = "adamw32",
) -> tuple[Path, Path, Path, JsonObject, JsonObject]:
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, selection_path = stage_verified_gpu_selection(
        tmp_path, sys_root, proc_root, datatype="bf16"
    )
    commit = stage_exportable_repo(repo_root)
    bundle = tmp_path / "train-bundle"
    bundle.mkdir()
    _plan_id, _default_profile, raw, report = _controlled_bundle_documents(
        root=repo_root, training=True, commit=commit
    )
    session_start, machine = observe_real_session_start(
        tmp_path,
        sys_root,
        proc_root,
        execution={"target_id": "gpu", "engine_id": "cpp_hip"},
        gpu_device=gpu_device,
    )
    report["plan_id"] = f"cpp-hip-training-{profile_id}"
    report["machine"] = machine
    raw["train_session"] = {}
    raw["session_start"] = session_start
    (bundle / "profile.json").write_text(
        json.dumps(
            {
                "model_configuration": NETWORK_2,
                "workload_configuration": {"batch_size": 16384},
                "optimizer_configuration": {"optimizer_variant": optimizer_variant},
            }
        ),
        encoding="utf-8",
    )
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    return repo_root, selection_path, bundle, raw, report


def test_should_export_training_machine_reference_and_refuse_missing_profile_when_projected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a controlled GPU training bundle for network_2_batch16384_adamw32 with real verified
    # probe selection on disk and real observe_fitness session_start (no load_ceiling_inputs mock).
    profile_id = "network_2_batch16384_adamw32"
    repo_root, selection_path, bundle, raw, report = _stage_gpu_training_bundle(
        monkeypatch, tmp_path, profile_id
    )
    inputs = CeilingInputs(selection_path, STRIX_REL)
    # When: exporting the training row, deriving the disclosure, and deleting profile.json.
    row = public_training_result_row(
        TrainingResultRequest(
            root=repo_root,
            bundle=bundle,
            route_id="cpp-hip",
            profile_id=profile_id,
            hardware_limits=selection_path,
            hardware_device=STRIX_REL,
        )
    )
    disclosure = hardware_limits_disclosure(repo_root, bundle, raw, report, inputs=inputs)
    (bundle / "profile.json").unlink()
    with pytest.raises(BenchmarkError, match=r"training bundle profile\.json is absent") as absent:
        hardware_limits_disclosure(repo_root, bundle, raw, report, inputs=inputs)
    # Then: exported public row validates with real bound probes; missing profile.json refuses.
    assert absent.value.code == "BENCH_PUBLIC_RESULT"
    machine_ref = require_object(row["machine_reference"], "machine_reference")
    meas = require_object(machine_ref["measured_reference"], "measured")
    raw_cache = meas["cache_bytes"]
    assert type(raw_cache) is int
    hw_binding = MachineReferenceBinding(device_id="strix-halo", cache_bytes=raw_cache)
    assert validate_public_result(row, root=repo_root, hardware_binding=hw_binding) == row
    theo = require_object(machine_ref["theoretical"], "theoretical")
    assert meas["status"] == "measured" and meas["bound_by"] == COMPUTE_PLUS_OPTIMIZER_BOUND
    assert theo["status"] == "not_measured"
    assert machine_ref["matrix_operations"] == _NETWORK_2_BATCH16K_GRAPH_OPS
    assert isinstance(machine_ref["achieved_matrix_tflops"], str)
    assert require_object(machine_ref["fp16_context"], "fp16")["peak_tflops"] == "60"
    assert machine_ref["device_id"] == "strix-halo"
    fp16 = require_object(machine_ref["fp16_context"], "fp16")
    fp16["peak_tflops"] = "999"
    with pytest.raises(BenchmarkError, match="fp16_context contradicts hardware device"):
        validate_public_result(row, root=repo_root, hardware_binding=hw_binding)
    machine_ref["device_id"] = None
    with pytest.raises(BenchmarkError, match="machine reference requires a bound device"):
        validate_public_result(row, root=repo_root, hardware_binding=hw_binding)
    assert disclosure is not None and disclosure["status"] == "measured"
    pub_schema = json.loads(
        (ROOT / "benchmarks/schemas/publication-assessment.schema.json").read_bytes()
    )
    hw_schema = pub_schema["properties"]["disclosures"]["properties"]["hardware_limits"]
    jsonschema.Draft202012Validator(hw_schema).validate(disclosure)


def test_should_export_hybrid_q8_batch16384_reached_tflops_when_training_row_is_projected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a verified GPU training bundle for network_2_batch16384_hybrid_blockwise_adamw8bit.
    profile_id = "network_2_batch16384_hybrid_blockwise_adamw8bit"
    repo_root, selection_path, bundle, _raw, _report = _stage_gpu_training_bundle(
        monkeypatch, tmp_path, profile_id, optimizer_variant="hybrid_blockwise_adamw8bit"
    )
    # When: exporting the hybrid 8-bit training row through the real production loader.
    row = public_training_result_row(
        TrainingResultRequest(
            root=repo_root,
            bundle=bundle,
            route_id="cpp-hip",
            profile_id=profile_id,
            hardware_limits=selection_path,
            hardware_device=STRIX_REL,
        )
    )
    # Then: matrix_operations and achieved_matrix_tflops are populated and validated while both
    # theoretical and measured references stay not_measured.
    assert validate_public_result(row, root=repo_root) == row
    machine_ref = require_object(row["machine_reference"], "machine_reference")
    assert machine_ref["matrix_operations"] == _NETWORK_2_BATCH16K_GRAPH_OPS
    median_ns = Decimal(str(require_object(row["measurements"], "meas")["median"]))
    assert machine_ref["achieved_matrix_tflops"] == achieved_tflops(
        _NETWORK_2_BATCH16K_GRAPH_OPS, median_ns
    )
    assert require_object(machine_ref["theoretical"], "theo")["status"] == "not_measured"
    assert require_object(machine_ref["measured_reference"], "meas")["status"] == "not_measured"


def test_should_refuse_cache_resident_training_and_wrong_cpu_probe_when_bound(
    tmp_path: Path,
) -> None:
    # Given: a cache-resident small network and a real Xeon CPU probe selection on disk whose
    # power_policy matches the AMD Strix Halo bundle so ONLY the CPU model differs.
    tiny_net: JsonObject = {
        "input_width": 32,
        "model_width": 64,
        "intermediate_width": 128,
        "block_count": 1,
        "output_width": 1,
        "output_bias": False,
    }
    strix_spec = load_theoretical_device(ROOT, STRIX_REL)
    cache_cpu = _cpu_fp32_rung(2.0e12, 4.0e11)
    sys_root, proc_root, _gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, xeon_selection = stage_verified_cpu_selection(
        tmp_path, sys_root, proc_root, cpu_model="Intel(R) Xeon(R) Gold 6430"
    )
    session_start, amd_machine = observe_real_session_start(
        tmp_path,
        sys_root,
        proc_root,
        execution={"target_id": "cpu", "engine_id": "rust_educational"},
        gpu_device=None,
    )
    bundle = tmp_path / "cpu-bundle"
    bundle.mkdir()
    (bundle / "profile.json").write_text(
        json.dumps({"model_configuration": NETWORK_2, "workload_configuration": {"batch_size": 1}}),
        encoding="utf-8",
    )
    cpu_route = resolve_public_route(ROOT, "rust-educational-forward-session")
    amd_report: JsonObject = {
        "report_kind": "benchmark",
        "requested_execution": {"device_id": "cpu"},
        "machine": amd_machine,
    }
    raw_amd: JsonObject = {"binding": {}, "session_start": session_start}
    inputs = CeilingInputs(xeon_selection, STRIX_REL)
    # When: evaluating cache-resident training, wrong-CPU probe, and missing-machine bundle.
    tiny_ceiling = evaluate_training_ceiling(
        training_work(tiny_net, 1, "bf16", optimizer="adamw32"),
        "CPU",
        limits={"CPU": DeviceLimits("CPU", (cache_cpu,))},
        device=strix_spec,
        observed_ns=Decimal("50000"),
    )
    wrong_cpu = forward_machine_reference_from_bundle(
        BundleExportContext(repo_root, bundle, raw_amd, amd_report, cpu_route),
        median_ns="18500000",
        inputs=inputs,
    )
    missing_machine = forward_machine_reference_from_bundle(
        BundleExportContext(repo_root, bundle, raw_amd, {"report_kind": "benchmark"}, cpu_route),
        median_ns="18500000",
        inputs=inputs,
    )
    # Then: cache-resident training refuses LPDDR, Xeon probe refuses specifically for CPU model
    # mismatch (not missing power_policy), and empty machine metadata refuses both references.
    assert require_object(tiny_ceiling["theoretical"], "tiny")["reason"] == CACHE_CEILING_REASON
    assert wrong_cpu is not None and missing_machine is not None
    wrong_meas = require_object(wrong_cpu["measured_reference"], "xeon")
    assert wrong_meas["status"] == "not_measured"
    assert wrong_meas["reason"] == "probe CPU model identity differs from measured bundle"
    assert (
        require_object(missing_machine["theoretical"], "no mach theo")["status"] == "not_measured"
    )
    assert (
        require_object(missing_machine["measured_reference"], "no mach meas")["status"]
        == "not_measured"
    )


def _preview_row(profile_id: str, operation: str, median_ns: str) -> JsonObject:
    return {
        "profile_id": profile_id,
        "operation": operation,
        "outcome": "preview",
        "measurements": {"median": median_ns},
    }


def _training_payload_for_theoretical(
    theoretical: JsonObject,
    *,
    matrix_ops: int,
    observed_ns: Decimal,
    fp16_context: JsonObject | None,
    measured: JsonObject | None = None,
) -> JsonObject:
    return assemble_ceiling_payload(
        theoretical,
        measured or not_measured_reference("no verified probe selection for this device"),
        CeilingPayloadOptions(
            device_id=str(theoretical["device_id"]),
            observed_ns=observed_ns,
            fp16_context=fp16_context,
            matrix_operations=matrix_ops,
            work_basis=WORK_BASIS_TRAINING_MODEL,
        ),
    )


def test_should_refuse_non_limiting_training_branch_when_both_rates_exist() -> None:
    # Given: H100 SXM publishes both BF16 compute peak and HBM3 bandwidth; batch 1 training is
    # memory-limited, while batch 16,384 training is compute-limited.
    h100 = load_theoretical_device(ROOT, Path("benchmarks/hardware/devices/h100-sxm.json"))
    comp = theoretical_compute_for_device(h100, "GPU", "bf16")
    mem = theoretical_bandwidth_for_device(h100, "GPU")
    assert comp is not None and mem is not None
    train_route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
    op = "ordinary_train_session_completed_work_v1"
    # When: each row claims the faster non-limiting branch with matching arithmetic, citations,
    # utilization, and audit flags (concealing an escalation on batch 1).
    b1_work = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
    b16k_work = training_work(NETWORK_2, 16384, "bf16", optimizer="adamw32")
    assert b1_work.optimizer_moved_bytes is not None and b16k_work.optimizer_moved_bytes is not None
    b1_obs, b16k_obs = Decimal("750000"), Decimal("5000000")
    b1_row = _preview_row("network_2_batch1_adamw32", op, str(b1_obs))
    b16k_row = _preview_row("network_2_batch16384_adamw32", op, str(b16k_obs))
    b1_valid = evaluate_training_ceiling(b1_work, "GPU", device=h100, observed_ns=b1_obs)
    b16k_valid = evaluate_training_ceiling(b16k_work, "GPU", device=h100, observed_ns=b16k_obs)
    b1_comp_s = Decimal(b1_work.graph_operations) / Decimal(comp.rate_per_second) + Decimal(
        b1_work.optimizer_moved_bytes
    ) / Decimal(mem.rate_per_second)
    b1_formula = combined_training_formula(comp, mem)
    b1_losing = _training_payload_for_theoretical(
        available_theoretical(
            COMPUTE_PLUS_OPTIMIZER_BOUND,
            b1_comp_s,
            comp,
            TheoreticalSpec(
                device_id=h100.device_id,
                operand_format="bf16",
                source_kind="derived" if b1_formula is not None else "published",
                formula=b1_formula,
                extra_citations=mem.citations,
            ),
        ),
        matrix_ops=b1_work.graph_operations,
        observed_ns=b1_obs,
        fp16_context=None,
    )
    b16k_mem_s = Decimal(b16k_work.graph_moved_bytes + b16k_work.optimizer_moved_bytes) / Decimal(
        mem.rate_per_second
    )
    b16k_losing = _training_payload_for_theoretical(
        available_theoretical(
            "memory bandwidth", b16k_mem_s, mem, TheoreticalSpec(device_id=h100.device_id)
        ),
        matrix_ops=b16k_work.graph_operations,
        observed_ns=b16k_obs,
        fp16_context=None,
    )
    # Then: winning branches validate while both internally consistent losing branches fail closed.
    assert require_object(b1_valid["audit"], "b1 valid")["engine_exceeds_theoretical"] is True
    assert require_object(b1_losing["audit"], "b1 losing")["engine_exceeds_theoretical"] is False
    validate_machine_reference(b1_valid, row=b1_row, route=train_route, root=ROOT)
    validate_machine_reference(b16k_valid, row=b16k_row, route=train_route, root=ROOT)
    with pytest.raises(BenchmarkError, match="training theoretical bound_by contradicts"):
        validate_machine_reference(b1_losing, row=b1_row, route=train_route, root=ROOT)
    with pytest.raises(BenchmarkError, match="training theoretical bound_by contradicts"):
        validate_machine_reference(b16k_losing, row=b16k_row, route=train_route, root=ROOT)


def test_should_keep_one_rate_training_valid_when_forward_refuses_non_limiting_branch() -> None:
    # Given: Strix Halo GPU BF16 publishes bandwidth only (requires complete measured memory
    # bound), while H100 publishes both BF16 rates.
    h100 = load_theoretical_device(ROOT, Path("benchmarks/hardware/devices/h100-sxm.json"))
    strix = load_theoretical_device(ROOT, STRIX_REL)
    h100_mem = theoretical_bandwidth_for_device(h100, "GPU")
    strix_mem = theoretical_bandwidth_for_device(strix, "GPU")
    assert h100_mem is not None and strix_mem is not None
    train_route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
    fwd_route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    # When: validating a one-rate Strix Halo training row with complete measured memory bound and a
    # compute-limited H100 forward row.
    b1_work = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
    assert b1_work.optimizer_moved_bytes is not None
    b1_obs, fwd_obs = Decimal("750000"), Decimal("2000000")
    b1_row = _preview_row(
        "network_2_batch1_adamw32", "ordinary_train_session_completed_work_v1", str(b1_obs)
    )
    one_rate_ok = _training_payload_for_theoretical(
        available_theoretical(
            "memory bandwidth",
            Decimal(b1_work.graph_moved_bytes + b1_work.optimizer_moved_bytes)
            / Decimal(strix_mem.rate_per_second),
            strix_mem,
            TheoreticalSpec(device_id=strix.device_id),
        ),
        matrix_ops=b1_work.graph_operations,
        observed_ns=b1_obs,
        fp16_context=fp16_context_payload(strix, "GPU", "bf16"),
        measured={
            "status": "measured",
            "bound_by": "memory bandwidth",
            "reference_seconds": "0.01394",
            "probe": "copy of 1073741824 bytes",
            "cache_bytes": 2 << 20,
            "reason": None,
        },
    )
    fwd_work = forward_work(NETWORK_2, 16384, "bf16")
    fwd_row = _preview_row(
        "diagnostic_network_2_batch16384_existing_2a_streams", "forward", str(fwd_obs)
    )
    fwd_valid = evaluate_forward_ceiling(fwd_work, "GPU", device=h100, observed_ns=fwd_obs)
    fwd_losing = assemble_ceiling_payload(
        available_theoretical(
            "memory bandwidth",
            Decimal(fwd_work.moved_bytes) / Decimal(h100_mem.rate_per_second),
            h100_mem,
            TheoreticalSpec(device_id=h100.device_id),
        ),
        not_measured_reference("no verified probe selection for this device"),
        CeilingPayloadOptions(
            device_id=h100.device_id,
            observed_ns=fwd_obs,
            fp16_context=None,
            matrix_operations=fwd_work.operations,
            work_basis=WORK_BASIS_LOWER_BOUND,
        ),
    )
    # Then: one-rate training with complete measured bound and winning forward pass; losing fails.
    strix_binding = MachineReferenceBinding(device_id=strix.device_id, cache_bytes=2 << 20)
    validate_machine_reference(
        one_rate_ok, row=b1_row, route=train_route, root=ROOT, binding=strix_binding
    )
    validate_machine_reference(fwd_valid, row=fwd_row, route=fwd_route, root=ROOT)
    with pytest.raises(BenchmarkError, match="forward theoretical bound_by contradicts"):
        validate_machine_reference(fwd_losing, row=fwd_row, route=fwd_route, root=ROOT)
