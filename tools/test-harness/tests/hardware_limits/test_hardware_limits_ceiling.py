"""Tests for theoretical limits, unclipped utilization, mismatch audits, and validation."""

from __future__ import annotations

import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import jsonschema
import pytest
from kamerton_benchmark.hardware_limits.ceiling_math import (
    exceeds_reference_time,
    utilization_share,
)
from kamerton_benchmark.hardware_limits.task_limits import DeviceLimits, forward_work
from kamerton_benchmark.hardware_limits.theoretical_limits import (
    CACHE_CEILING_REASON,
    WORK_BASIS_LOWER_BOUND,
    MeasuredBasis,
    ceiling_disclosure_summary,
    evaluate_forward_ceiling,
    load_theoretical_device,
    theoretical_forward_summary,
)
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.hardware_limits.work_model.model_types import MatrixFormat
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.publication.public_rows.bundle_ceiling import resolve_target_device
from kamerton_benchmark.publication.public_rows.export import PublicResultValues, public_result_row
from kamerton_benchmark.publication.public_rows.machine_reference import (
    MachineReferenceBinding,
    validate_machine_reference,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    OUTPUT_CHECK_DISTINCT_EXAMPLES,
    SMOKE_LIMIT_SHARE,
    SmokeMetrics,
    forward_output_check,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route
from kamerton_benchmark.publication.public_rows.validation import validate_public_result

ROOT = Path(__file__).resolve().parents[4]
_VERSION = (ROOT / "VERSION").read_text(encoding="ascii").strip()
_STRIX_REL = Path("benchmarks/hardware/devices/strix-halo.json")
_NETWORK_2: JsonObject = {
    "input_width": 32,
    "model_width": 768,
    "intermediate_width": 2048,
    "block_count": 16,
    "output_width": 1,
    "output_bias": False,
}
_STRIX_HALO_THEORETICAL_BW = 256_000_000_000


def test_should_require_a_note_when_fp16_matrix_context_is_published() -> None:
    # Given: a device with a schema-valid published matrix rate.
    strix = load_json(ROOT / _STRIX_REL, "Strix Halo device")
    validate_public_document(ROOT, "hardware-device.schema.json", strix)
    peaks = require_object(strix["peaks_mops_per_second"], "peaks")
    fp16 = require_object(peaks["fp16"], "FP16 peak")
    matrix = require_array(fp16["matrix"], "FP16 matrix entries")
    published = require_object(require_object(matrix[0], "row")["published"], "published peak")
    # When: only its explanatory note is removed.
    del published["note"]
    # Then: the public device schema refuses the incomplete context.
    with pytest.raises(BenchmarkError, match="'note' is a required property"):
        validate_public_document(ROOT, "hardware-device.schema.json", strix)


def _gpu_rung(bf16_ops_s: float, copy_bytes_s: float) -> MeasuredRung:
    return MeasuredRung(
        "a" * 64,
        "rocblas",
        "b" * 64,
        MatrixFormat("bf16", "fp32", "bf16"),
        (4096, 4096, 4096),
        bf16_ops_s,
        copy_bytes_s,
        1 << 30,
        "AMD Radeon Graphics [gfx1151] pci=0000:c3:00.0",
        power_profile="performance",
        power_policy_sha256="1" * 64,
        cache_bytes=2 << 20,
        gpu_architecture="gfx1151",
        gpu_pci_bus_id="0000:c3:00.0",
    )


def _cpu_fp32_rung(fp32_ops_s: float, copy_bytes_s: float) -> MeasuredRung:
    return MeasuredRung(
        "c" * 64,
        "openblas",
        "d" * 64,
        MatrixFormat("fp32", "fp32", "fp32"),
        (4096, 4096, 4096),
        fp32_ops_s,
        copy_bytes_s,
        256 << 20,
        "AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S [x86_64] cpus=0-15",
        power_profile="performance",
        power_policy_sha256="2" * 64,
        cache_bytes=32 << 20,
        cpu_model_name="AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S",
    )


def test_should_leave_bf16_theoretical_empty_when_unpublished_or_measured_is_partial() -> None:
    # Given: the real committed Strix Halo spec (256 GB/s LPDDR, 60 TFLOPS FP16 context, no BF16),
    # a complete GPU BF16+copy probe, and a partial CPU FP32+copy probe (no CPU BF16 GEMM).
    device = load_theoretical_device(ROOT, _STRIX_REL)
    limits = {
        "GPU": DeviceLimits("GPU", (_gpu_rung(3.0e13, 1.95e11),)),
        "CPU": DeviceLimits("CPU", (_cpu_fp32_rung(2.0e12, 1.007e11),)),
    }
    # When: evaluating batch 16,384 GPU/CPU and batch 1 GPU/CPU points.
    b16384_gpu = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 16384, "bf16"),
        "GPU",
        limits=limits,
        device=device,
        observed_ns=Decimal("230900000"),
    )
    b1_gpu = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 1, "bf16"),
        "GPU",
        limits=limits,
        device=device,
        observed_ns=Decimal("1950000"),
    )
    b1_cpu = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 1, "bf16"),
        "CPU",
        limits=limits,
        device=device,
        observed_ns=Decimal("5410000"),
    )
    b16384_cpu = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 16384, "bf16"),
        "CPU",
        limits=limits,
        device=device,
        observed_ns=Decimal("9000000000"),
    )
    # Then: complete GPU batch 1 activates derived 256 GB/s; GPU batch 16,384 keeps theoretical
    # empty with FP16 archive context; partial CPU NEVER selects memory bandwidth for theoretical.
    theo_16k = require_object(b16384_gpu["theoretical"], "theo")
    meas_16k = require_object(b16384_gpu["measured_reference"], "meas")
    fp16_16k = require_object(b16384_gpu["fp16_context"], "fp16")
    assert theo_16k["status"] == "not_measured" and theo_16k["utilization_share"] is None
    assert meas_16k["status"] == "measured" and meas_16k["bound_by"] == "compute"
    assert device.fp16_gpu_context is not None and device.fp16_gpu_context.note is not None
    assert fp16_16k["peak_tflops"] == "60" and fp16_16k["note"] == device.fp16_gpu_context.note
    assert fp16_16k["source_is_archive_capture"] is True
    assert "web.archive.org/web/20261202182213/" in str(fp16_16k["source_url"])
    assert fp16_16k["source_retrieved"] == "2026-12-02"
    assert "these two AMD pages give no BF16 figure" in str(fp16_16k["note"])
    assert "395" in str(fp16_16k["note"]) and "PRO 395" in str(fp16_16k["note"])

    theo_b1_gpu = require_object(b1_gpu["theoretical"], "theo b1 gpu")
    assert theo_b1_gpu["status"] == "available" and theo_b1_gpu["source_kind"] == "derived"
    assert theo_b1_gpu["device_id"] == "strix-halo" and theo_b1_gpu["operand_format"] is None
    sources = require_array(theo_b1_gpu["sources"], "derived sources")
    expected_dates = {"2026-08-19", "2026-12-02"}
    assert len(sources) == len(expected_dates)
    assert {require_object(src, "src")["date"] for src in sources} == expected_dates
    assert all(require_object(src, "src")["is_archive_capture"] is True for src in sources)
    assert Decimal("0.29") < Decimal(str(theo_b1_gpu["utilization_share"])) < Decimal("0.32")

    for cpu_result in (b1_cpu, b16384_cpu):
        assert require_object(cpu_result["theoretical"], "theo cpu")["status"] == "not_measured"
        assert require_object(cpu_result["measured_reference"], "meas cpu")["status"] == "partial"
        assert cpu_result["fp16_context"] is None


def test_should_keep_unclipped_utilization_and_flag_ceiling_mismatches_when_exceeded() -> None:
    # Given: committed Strix Halo spec (256 GB/s) and a probe reporting 280 GB/s (exceeds
    # theoretical), plus an engine faster than both theoretical and measured reference.
    device = load_theoretical_device(ROOT, _STRIX_REL)
    limits = {"GPU": DeviceLimits("GPU", (_gpu_rung(3.0e13, 2.80e11),))}
    # When: evaluating a 0.40 ms batch-1 run (faster than 0.59 ms theoretical and 0.54 ms probe).
    ceiling = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 1, "bf16"),
        "GPU",
        limits=limits,
        device=device,
        observed_ns=Decimal("400000"),
    )
    # Then: utilization ratios remain > 1.0 unclipped and all three mismatch audit flags fire.
    theo = require_object(ceiling["theoretical"], "theo")
    meas = require_object(ceiling["measured_reference"], "meas")
    audit = require_object(ceiling["audit"], "audit")
    assert Decimal(str(theo["utilization_share"])) > Decimal("1.4")
    assert Decimal(str(meas["utilization_share"])) > Decimal("1.3")
    assert audit == {
        "measured_reference_exceeds_theoretical": True,
        "engine_exceeds_theoretical": True,
        "engine_exceeds_measured_reference": True,
    }
    disclosure = ceiling_disclosure_summary(ceiling, "GPU")
    assert disclosure["status"] == "measured" and disclosure["work_basis"] == WORK_BASIS_LOWER_BOUND


def test_should_report_partial_disclosure_when_only_theoretical_is_available() -> None:
    # Given: a committed H100 spec with published BF16 compute + bandwidth and NO measured probes.
    device = load_theoretical_device(ROOT, Path("benchmarks/hardware/devices/h100-sxm.json"))
    # When: evaluating forward ceiling with theoretical only and summarizing the disclosure.
    ceiling = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 16384, "bf16"),
        "GPU",
        limits=None,
        device=device,
        observed_ns=Decimal("10000000"),
    )
    disclosure = ceiling_disclosure_summary(ceiling, "GPU")
    # Then: disclosure status is "partial" (never "measured") when no probe ran.
    assert require_object(ceiling["theoretical"], "theo")["status"] == "available"
    assert require_object(ceiling["measured_reference"], "meas")["status"] == "not_measured"
    assert disclosure["status"] == "partial"


def test_should_validate_machine_reference_and_refuse_tampering_when_checked() -> None:
    # Given: a valid public forward preview row carrying a verified machine_reference object.
    device = load_theoretical_device(ROOT, _STRIX_REL)
    limits = {"GPU": DeviceLimits("GPU", (_gpu_rung(3.0e13, 1.95e11),))}
    machine_ref = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 1, "bf16"),
        "GPU",
        limits=limits,
        device=device,
        observed_ns=Decimal("400000"),
    )
    binding = MachineReferenceBinding(
        device_id=device.device_id, cache_bytes=limits["GPU"].cache_bytes
    )
    row = public_result_row(
        PublicResultValues(
            kamerton_version=_VERSION,
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            route_plan_id="cpp-hip-forward-session",
            operation="forward",
            median="400000",
            spread_range_over_median="0.01",
            repeat_count=8,
            output_check=forward_output_check(
                outcome="passed",
                metrics=SmokeMetrics(
                    "0.032", SMOKE_LIMIT_SHARE, OUTPUT_CHECK_DISTINCT_EXAMPLES, False
                ),
                tolerance_status="no_evidence",
                tolerance_reason="bf16_nondiscriminating_at_extent",
            ),
            machine_reference=machine_ref,
        ),
        root=ROOT,
        hardware_binding=binding,
    )
    # When: validating the clean row and planted mutations (ops, seconds, format, audits, extras).
    validated = validate_public_result(row, root=ROOT, hardware_binding=binding)
    serialized = canonical_json_bytes(row).decode("utf-8").casefold()
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    cpu_route = resolve_public_route(ROOT, "rust-educational-forward-session")
    # Then: clean row validates; wrong ops, seconds, format, audits, or route fail closed.
    assert validated == row
    assert "unqualified" not in serialized and "not eligible for publication" not in serialized

    wrong_ops = deepcopy(machine_ref)
    wrong_ops["matrix_operations"] = 151_071_744
    with pytest.raises(BenchmarkError, match="contradicts registered profile work count"):
        validate_machine_reference(wrong_ops, row=row, route=route, root=ROOT, binding=binding)

    wrong_seconds = deepcopy(machine_ref)
    require_object(wrong_seconds["theoretical"], "theo")["reference_seconds"] = "0.001"
    with pytest.raises(BenchmarkError, match="contradicts hardware device specification"):
        validate_machine_reference(wrong_seconds, row=row, route=route, root=ROOT, binding=binding)

    wrong_format = deepcopy(machine_ref)
    require_object(wrong_format["theoretical"], "theo")["operand_format"] = "fp16"
    with pytest.raises(BenchmarkError, match="operand_format differs from route"):
        validate_machine_reference(wrong_format, row=row, route=route, root=ROOT, binding=binding)

    suppressed = deepcopy(machine_ref)
    require_object(suppressed["audit"], "audit")["engine_exceeds_theoretical"] = False
    with pytest.raises(BenchmarkError, match="contradicts underlying times"):
        validate_machine_reference(suppressed, row=row, route=route, root=ROOT, binding=binding)

    paired_tamper = deepcopy(machine_ref)
    require_object(paired_tamper["theoretical"], "theo")["utilization_share"] = "0.5"
    require_object(paired_tamper["audit"], "audit")["engine_exceeds_theoretical"] = False
    with pytest.raises(BenchmarkError, match="contradicts reference_seconds and observed median"):
        validate_machine_reference(paired_tamper, row=row, route=route, root=ROOT, binding=binding)

    tflops_tamper = deepcopy(machine_ref)
    tflops_tamper["achieved_matrix_tflops"] = "99.9"
    with pytest.raises(BenchmarkError, match="contradicts matrix_operations and observed median"):
        validate_machine_reference(tflops_tamper, row=row, route=route, root=ROOT, binding=binding)

    extra_key: JsonObject = {**machine_ref, "undeclared": True}
    with pytest.raises(BenchmarkError):
        validate_machine_reference(extra_key, row=row, route=route, root=ROOT, binding=binding)

    with pytest.raises(BenchmarkError, match="GPU BF16 routes"):
        validate_machine_reference(
            machine_ref, row=row, route=cpu_route, root=ROOT, binding=binding
        )


def test_should_refuse_external_hardware_device_file_when_outside_registered_devices(
    tmp_path: Path,
) -> None:
    # Given: a copy of strix-halo.json placed outside benchmarks/hardware/devices/.
    external = tmp_path / "strix-halo.json"
    external.write_bytes((ROOT / _STRIX_REL).read_bytes())
    # When: load_theoretical_device tries to load the external file.
    with pytest.raises(BenchmarkError, match="file under benchmarks/hardware/devices") as err:
        load_theoretical_device(ROOT, external)
    # Then: external hardware device files are refused fail-closed.
    assert err.value.code == "BENCH_HARDWARE_LIMIT"


def test_should_keep_boundary_rounding_consistent_around_100_percent_when_near_one() -> None:
    # Given: reference times just above, equal to, and just below a 1 ms observed duration.
    observed_ns = Decimal("1000000")
    just_above = Decimal("0.0010000000000004")
    exact_equal = Decimal("0.001")
    just_below = Decimal("0.0009999999999996")
    # When: computing exact threshold exceedance and utilization shares around 100%.
    # Then: > 1 never rounds down to "1" and < 1 never rounds up to "1".
    assert exceeds_reference_time(just_above, observed_ns) is True
    assert Decimal(utilization_share(just_above, observed_ns)) > Decimal("1")
    assert exceeds_reference_time(exact_equal, observed_ns) is False
    assert utilization_share(exact_equal, observed_ns) == "1"
    assert exceeds_reference_time(just_below, observed_ns) is False
    assert Decimal(utilization_share(just_below, observed_ns)) < Decimal("1")


def test_should_trigger_each_cache_guard_clause_independently_when_evaluated() -> None:
    # Given: Network 1 batch 1 (16.9 MB < 32 MiB L3) and real strix-halo.json (256 GB/s LPDDR).
    network_1: JsonObject = {
        "input_width": 32,
        "model_width": 512,
        "intermediate_width": 1376,
        "block_count": 4,
        "output_width": 1,
        "output_bias": False,
    }
    work = forward_work(network_1, 1, "bf16")
    device = load_theoretical_device(ROOT, _STRIX_REL)
    # When: testing clause 1 (cache_bound=True, cache_bytes=None) and clause 2
    # (cache_bound=False, work.moved_bytes <= cache_bytes) one at a time.
    clause_one = theoretical_forward_summary(
        work,
        device,
        "CPU",
        MeasuredBasis(complete_bound=None, cache_bound=True, cache_bytes=None),
    )
    clause_two = theoretical_forward_summary(
        work,
        device,
        "CPU",
        MeasuredBasis(complete_bound="memory bandwidth", cache_bound=False, cache_bytes=32 << 20),
    )
    # Then: each cache-guard clause independently refuses off-chip LPDDR bandwidth.
    assert clause_one["status"] == "not_measured" and clause_one["reason"] == CACHE_CEILING_REASON
    assert clause_two["status"] == "not_measured" and clause_two["reason"] == CACHE_CEILING_REASON


def test_should_load_real_strix_halo_retained_sources_and_validate_schemas_when_evaluated() -> None:
    # Given: the real committed benchmarks/hardware/devices/strix-halo.json carrying retained AMD
    # sources (derived 256 GB/s bandwidth, 60 TFLOPS FP16 context, unpublished BF16 peak).
    device = load_theoretical_device(ROOT, _STRIX_REL)
    limits = {"GPU": DeviceLimits("GPU", (_gpu_rung(3.0e13, 1.95e11),))}
    # When: evaluating Network 2 batch 1 without probes (not_measured) and with probes (measured).
    unprobed = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 1, "bf16"),
        "GPU",
        device=device,
        observed_ns=Decimal("1950000"),
    )
    probed = evaluate_forward_ceiling(
        forward_work(_NETWORK_2, 1, "bf16"),
        "GPU",
        limits=limits,
        device=device,
        observed_ns=Decimal("1950000"),
    )
    disclosure = ceiling_disclosure_summary(unprobed, "GPU")
    measured_disclosure = ceiling_disclosure_summary(probed, "GPU")
    # Then: FP16 stays strictly context (never in gpu_matrix_peaks), BF16 peak stays unpublished,
    # derived 256 GB/s activates on probed memory-bound rows, and both disclosure schemas match.
    assert device.bandwidth is not None
    assert device.bandwidth.rate_per_second == _STRIX_HALO_THEORETICAL_BW
    assert device.gpu_matrix_peaks == {}
    assert device.fp16_gpu_context is not None
    assert require_object(unprobed["theoretical"], "theo")["status"] == "not_measured"
    assert require_object(unprobed["measured_reference"], "meas")["status"] == "not_measured"
    assert require_object(unprobed["fp16_context"], "fp16")["peak_tflops"] == "60"
    assert require_object(probed["theoretical"], "theo probed")["status"] == "available"
    assert disclosure == {
        "status": "not_measured",
        "reason": "same_session_roof_observer_not_retained",
    }
    pub_schema = json.loads(
        (ROOT / "benchmarks/schemas/publication-assessment.schema.json").read_bytes()
    )
    env_schema = json.loads((ROOT / "benchmarks/schemas/command-envelope.schema.json").read_bytes())
    hw_schema = pub_schema["properties"]["disclosures"]["properties"]["hardware_limits"]
    assert env_schema["$defs"]["publicationAssessment"] == {
        "$ref": "publication-assessment.schema.json"
    }
    validator = jsonschema.Draft202012Validator(hw_schema)
    validator.validate(disclosure)
    validator.validate(measured_disclosure)


@pytest.mark.parametrize(
    ("plan_path", "expected_device"),
    [
        pytest.param("benchmarks/plans/julia-gpu-forward-session.json", "GPU", id="julia-gpu"),
        pytest.param("benchmarks/plans/julia-cpu-forward-session.json", "CPU", id="julia-cpu"),
        pytest.param(
            "benchmarks/plans/comparison-anchors/pytorch_rocm_bf16.json", "GPU", id="pytorch-gpu"
        ),
        pytest.param(
            "benchmarks/plans/comparison-anchors/pytorch_cpu_bf16.json", "CPU", id="pytorch-cpu"
        ),
    ],
)
def test_should_resolve_authoritative_device_from_registered_route_when_disclosing(
    plan_path: str, expected_device: str
) -> None:
    # Given: registered GPU and CPU execution descriptors whose backend_id has no gpu/hip token.
    plan = load_json(ROOT / plan_path, "registered plan")
    execution = require_object(plan["requested_execution"], "requested execution")
    # When: resolving the target device for hardware-limits disclosure.
    resolved = resolve_target_device(ROOT, execution)
    # Then: the authoritative roster target (GPU vs CPU) is returned without backend heuristics.
    assert resolved == expected_device
