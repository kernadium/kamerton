"""Cross-language binding/default guards for the unreleased standalone diagnostic."""

import re
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.hardware_limits.errors import ConfigurationError
from kamerton_benchmark.hardware_limits.probe_reports import cpu_roof_probe_fitness as fitness
from kamerton_benchmark.hardware_limits.probe_reports import cpu_roof_probe_report as cpu_report
from kamerton_benchmark.hardware_limits.probe_reports import roof_probe_report as rocm_report
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_binding import (
    verify_execution_binding,
)
from kamerton_benchmark.hardware_limits.probe_reports.roof_probe_report import (
    load_verified_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.probe_reports.roof_probe_types import (
    RoofProbeDevice,
    RoofProbeExecutable,
    RoofProbeRuntime,
    VerifiedRawRoofSamples,
)
from kamerton_benchmark.hardware_limits.probe_reports.roofline import (
    MAXIMUM_ROOF_SAMPLE_COUNT,
    MINIMUM_ROOF_SAMPLE_COUNT,
)
from kamerton_benchmark.hardware_limits.schemas import JsonObject
from kamerton_benchmark.hardware_limits.semantic_types import ByteCount, Sha256Digest
from kamerton_benchmark.hardware_limits.work_model.probe_extent import native_probe_extent

from hardware_limits.hardware_limits_cpu_support import create_cpu_roof_probe_fixture
from hardware_limits.hardware_limits_rocm_support import (
    create_roof_probe_fixture,
    recompute_binding_sha256,
    recompute_measurement_binding_sha256,
)

_ROOT = Path(__file__).resolve().parents[4]
_PROBES = _ROOT / "tools/test-harness/probes/hardware_limits"


def _constant(source: str, name: str) -> int | float:
    match = re.search(r"\b" + name + r"\s*=\s*(0[xX][0-9a-fA-F]+|[0-9'.]+)[Uu]?\s*;", source)
    assert match is not None, name
    text = match[1].replace("'", "")
    return float(text) if "." in text else int(text, 0)


def test_should_bind_copy_witness_when_native_and_neutral_patterns_are_declared() -> None:
    # Given: native source is the independently owned producer declaration.
    source = (_PROBES / "cpu/src/measure_bandwidth.cpp").read_text()
    # When: the source binding reads the exact multiplier, increment and byte mask.
    observed = tuple(
        int(_constant(source, name))
        for name in ("witness_multiplier", "witness_increment", "witness_byte_mask")
    )
    # Then: either side changing the witness must invalidate this cross-language binding.
    assert observed == (
        cpu_report.COPY_WITNESS_MULTIPLIER,
        cpu_report.COPY_WITNESS_INCREMENT,
        cpu_report.COPY_WITNESS_BYTE_MASK,
    )


def test_should_bind_sample_bounds_when_shared_native_policy_is_declared() -> None:
    # Given: the actual shared native sample policy and verifier contract.
    source = (_PROBES / "common/common.hpp").read_text()
    # When: the source binding reads the common producer's finite sample bounds.
    minimum = _constant(source, "minimum_sample_count")
    maximum = _constant(source, "maximum_sample_count")
    # Then: both producers and their verifier share the same closed interval.
    assert minimum == MINIMUM_ROOF_SAMPLE_COUNT and maximum == MAXIMUM_ROOF_SAMPLE_COUNT


@pytest.mark.parametrize(
    "native,expected",
    [
        pytest.param(
            "fitness_preflight_sample_count", fitness.PREFLIGHT_SAMPLE_COUNT, id="preflight-count"
        ),
        pytest.param(
            "fitness_preflight_interval_nanoseconds",
            fitness.PREFLIGHT_INTERVAL_NANOSECONDS,
            id="preflight-interval",
        ),
        pytest.param(
            "maximum_preflight_cpu_busy_percent",
            fitness.MAXIMUM_CPU_BUSY_PERCENT,
            id="cpu-busy-threshold",
        ),
        pytest.param(
            "maximum_cpu_temperature_millicelsius",
            fitness.MAXIMUM_CPU_TEMPERATURE_MILLICELSIUS,
            id="temperature-threshold",
        ),
        pytest.param(
            "maximum_cpu_temperature_drift_millicelsius",
            fitness.MAXIMUM_CPU_TEMPERATURE_DRIFT_MILLICELSIUS,
            id="temperature-drift",
        ),
        pytest.param(
            "minimum_available_memory_ratio_numerator",
            fitness.MINIMUM_AVAILABLE_MEMORY_RATIO_NUMERATOR,
            id="memory-numerator",
        ),
        pytest.param(
            "minimum_available_memory_ratio_denominator",
            fitness.MINIMUM_AVAILABLE_MEMORY_RATIO_DENOMINATOR,
            id="memory-denominator",
        ),
    ],
)
def test_should_bind_fitness_mirrors_when_native_policy_constants_are_declared(
    native: str, expected: int | float
) -> None:
    # Given: the actual native policy source, not a copied fixture declaration.
    source = (_PROBES / "cpu/include/cpu_roof_probe/types.hpp").read_text()
    # When: the focused cross-language contract reads the declaration's numeric literal.
    observed = _constant(source, native)
    # Then: verifier policy and native measurement policy cannot drift independently.
    assert observed == expected


def test_should_bind_gpu_default_extents_when_native_cli_defaults_are_used() -> None:
    # Given: the actual unchanged native defaults used by its finite CLI option ranges.
    source = (_PROBES / "rocm/src/command_line.cpp").read_text()
    dimension = int(_constant(source, "default_matrix_dimension"))
    buffer_bytes = int(_constant(source, "default_bandwidth_buffer_bytes"))
    # When: the host admission mirror plans the same default FP32 allocation.
    extent = native_probe_extent("gpu", ())
    # Then: both native defaults and physical byte widths constrain admission.
    assert extent.device_compute_bytes == 3 * 4 * dimension * dimension
    assert extent.device_copy_bytes == 2 * buffer_bytes
    assert ".default_value = default_matrix_dimension" in source
    assert ".default_value = default_bandwidth_buffer_bytes" in source


def test_should_reject_unbound_openmp_when_runtime_observation_is_false(tmp_path: Path) -> None:
    # Given: authentic executable/library fixture bytes with an explicit unbound runtime.
    fixture = create_cpu_roof_probe_fixture(tmp_path)
    binding = cast(JsonObject, fixture.document["execution_binding"])
    cast(JsonObject, binding["runtime"])["openmp_proc_bind"] = "false"
    # When: the real runtime verifier checks binding before accepting an identity digest.
    with pytest.raises(ConfigurationError, match="observed OpenMP thread binding") as failure:
        verify_execution_binding(binding, fixture.repository_root)
    # Then: no environment string alone substitutes for observed native OpenMP binding.
    assert str(failure.value) == "CPU roof requires observed OpenMP thread binding"


def test_should_reject_cache_sized_gpu_copy_when_the_bound_l2_exceeds_working_set(
    tmp_path: Path,
) -> None:
    # Given: complete valid output samples and a reauthenticated larger queried L2 capacity.
    fixture = create_roof_probe_fixture(tmp_path)
    binding = cast(JsonObject, fixture.document["execution_binding"])
    cast(JsonObject, binding["device"])["l2_cache_bytes"] = "4096"
    identity = recompute_binding_sha256(binding)
    binding["sha256"] = identity
    for role in ("compute", "memory_bandwidth"):
        cast(JsonObject, fixture.document[role])["execution_binding_sha256"] = identity
    measurement = recompute_measurement_binding_sha256(fixture.document)
    cast(JsonObject, fixture.document["measurement_binding"])["sha256"] = measurement
    for role in ("compute", "memory_bandwidth"):
        cast(JsonObject, fixture.document[role])["measurement_binding_sha256"] = measurement
    # When: full report verification reaches memory-roof scope admission, not a stale-hash check.
    with pytest.raises(ConfigurationError, match="four times queried L2"):
        load_verified_roof_probe_report(fixture.write(), repository_root=fixture.repository_root)
    # Then: this two-buffer copy cannot masquerade as a cache-exceeding device-memory roof.
    assert fixture.report_path.is_file()


def test_should_bind_the_native_host_execution_known_answer_when_v1_domain_is_selected() -> None:
    # Given: the exact native probe_fixture tuple, with no runtime/file acquisition claim.
    image = "16f18392d0872d4f6240c6d9c8843c764e6fda3d2211cd0a370861b1671d3c9b"
    executable = RoofProbeExecutable(
        Path("/unused-evidence"),
        "benchmarks/rocm-roof-probe/build/rocm-roof-probe",
        "benchmark-results/roofs/evidence/rocm-roof-probe/" + image,
        Sha256Digest(image),
        ByteCount(39),
    )
    device = RoofProbeDevice(
        0, "AMD Radeon Test Device", "gfx1201", "0000:03:00.0", 34_342_961_152, 4_194_304
    )
    runtime = RoofProbeRuntime(
        70_200_000,
        70_200_000,
        "5.2.0.70204-test",
        "Clang",
        "22.1.8",
        "Release",
        "test-kernel",
        "little",
        ("/fixture/libamdhip64.so", "a" * 64, 1),
        ("/fixture/librocblas.so", "b" * 64, 2),
    )
    # When: the independent neutral owner serializes the current domain and exact source bytes.
    observed = rocm_report._binding_sha256(executable, device, runtime, "{}")
    # Then: the pinned native expectation agrees with the current v1 binding.
    expected = "4c0b47fe6125f6417d46ca02ccd16d3b8174f65a1305f603c963565f0c6e24c6"
    assert observed == expected
    assert expected in (_PROBES / "rocm/tests/host_tests.cpp").read_text()


@pytest.mark.parametrize(
    ("execution", "expected", "source"),
    [
        pytest.param(
            "3fff93eb8ac9d8afd7a67c6776b8676008e61c02483f75359c60b5f609f9e2f0",
            "20d1fc8ea9678c52e7660ce7a55ba766b11f93a3ebfdeebd49a9bb9381c2708b",
            "host_tests.cpp",
            id="fixed-execution-kat",
        ),
        pytest.param(
            "4c0b47fe6125f6417d46ca02ccd16d3b8174f65a1305f603c963565f0c6e24c6",
            "fe03e57a66e3e4429ac9736789d4e3b2cb09d24046bc12c928ea4d0ce97d1c4d",
            "probe_fixture.hpp",
            id="complete-report-fixture",
        ),
    ],
)
def test_should_bind_native_measurement_when_v1_domain_and_exact_settings_are_selected(
    execution: str, expected: str, source: str
) -> None:
    # Given: native100-cubed/2MB/FP32 settings, one warm-up/iteration and eight samples.
    durations = (1_000_000,) * 8
    compute = VerifiedRawRoofSamples(
        1, 1, 2_000_000, durations, (2_000_000_000.0,) * 8, 2_000_000_000.0
    )
    bandwidth = VerifiedRawRoofSamples(
        1, 1, 4_000_000, durations, (4_000_000_000.0,) * 8, 4_000_000_000.0
    )
    context = rocm_report._MeasurementBindingContext(
        {"measurement_binding": {"sha256": expected}},
        "host-test",
        execution,
        {
            "dimensions": {"rows": "100", "columns": "100", "contraction": "100"},
            "datatype": "fp32",
            "accumulation_datatype": "fp32",
            "output_datatype": "fp32",
            "measurement_binding_sha256": expected,
        },
        {"buffer_bytes": "2000000", "measurement_binding_sha256": expected},
        compute,
        bandwidth,
    )
    # When: the independent neutral owner reconstructs and authenticates every binding field.
    observed = rocm_report._verify_measurement_binding(context)
    # Then: the host KAT and complete report fixture each retain their own exact v1 binding.
    assert observed == expected
    assert expected in (_PROBES / "rocm/tests" / source).read_text()
