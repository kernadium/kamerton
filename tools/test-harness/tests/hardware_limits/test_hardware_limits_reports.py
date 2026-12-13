"""Synthetic native-report controls; none is measured hardware evidence."""

import hashlib
import struct
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.hardware_limits.errors import ConfigurationError
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_report import (
    load_verified_cpu_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_types import (
    VerifiedCpuRoofProbeReport,
)
from kamerton_benchmark.hardware_limits.probe_reports.output_witness import uniform_output_sha256
from kamerton_benchmark.hardware_limits.probe_reports.roof_probe_report import (
    load_verified_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.probe_reports.roof_probe_types import (
    VerifiedRoofProbeReport,
)
from kamerton_benchmark.hardware_limits.schemas import JsonObject

from hardware_limits.hardware_limits_cpu_support import (
    CpuRoofProbeFixture,
    create_cpu_roof_probe_fixture,
)
from hardware_limits.hardware_limits_cpu_support import (
    recompute_measurement_binding_sha256 as cpu_measurement,
)
from hardware_limits.hardware_limits_rocm_support import (
    RoofProbeFixture,
    create_roof_probe_fixture,
)
from hardware_limits.hardware_limits_rocm_support import (
    recompute_measurement_binding_sha256 as gpu_measurement,
)


def test_should_package_both_schemas_when_harness_package_data_is_declared() -> None:
    # Given: the actual harness packaging declaration and two independently named schemas.
    harness = Path(__file__).resolve().parents[2]
    expected = {
        "probe_schemas/cpu-roof-probe-report.schema.json",
        "probe_schemas/roof-probe-report.schema.json",
    }
    configuration = tomllib.loads((harness / "pyproject.toml").read_text(encoding="utf-8"))
    # When: setuptools selects package data for the private diagnostic package.
    declared = configuration["tool"]["setuptools"]["package-data"][
        "kamerton_benchmark.hardware_limits"
    ]
    # Then: neither private report schema is omitted or replaced by a broad file glob.
    assert len(declared) == len(expected)
    assert set(declared) == expected
    package = harness / "src/kamerton_benchmark/hardware_limits"
    assert all((package / name).is_file() for name in expected)


def _report(
    tmp_path: Path, target: str, operand: str, output: str
) -> tuple[
    CpuRoofProbeFixture | RoofProbeFixture,
    Callable[..., VerifiedCpuRoofProbeReport | VerifiedRoofProbeReport],
]:
    fixture = (
        create_cpu_roof_probe_fixture(tmp_path)
        if target == "cpu"
        else create_roof_probe_fixture(tmp_path)
    )
    compute = cast(JsonObject, fixture.document["compute"])
    compute.update({"datatype": operand, "output_datatype": output})
    if target == "gpu" and output == "bf16":
        digest = hashlib.sha256(struct.pack("<H", 0x4380) * (512 * 384)).hexdigest()
        witness = cast(JsonObject, compute["correctness_witness"])
        witness.update({"expected_output_sha256": digest, "observed_output_sha256": [digest] * 8})
    binding = (
        cpu_measurement(fixture.document) if target == "cpu" else gpu_measurement(fixture.document)
    )
    cast(JsonObject, fixture.document["measurement_binding"])["sha256"] = binding
    for name in ("compute", "memory_bandwidth"):
        cast(JsonObject, fixture.document[name])["measurement_binding_sha256"] = binding
    verify = (
        load_verified_cpu_roof_probe_report if target == "cpu" else load_verified_roof_probe_report
    )
    return fixture, verify


class TestWhenStandaloneNativeReportsAreAuthenticated:
    def test_should_refuse_an_incompatible_integer_abi_when_openblas_reports_ilp64(
        self, tmp_path: Path
    ) -> None:
        # Given: a library identity advertising the incompatible 64-bit CBLAS integer ABI.
        fixture, verify = _report(tmp_path, "cpu", "bf16", "fp32")
        binding = cast(JsonObject, fixture.document["execution_binding"])
        cast(JsonObject, binding["runtime"])["blas_config"] = "OpenBLAS USE_OPENMP USE64BITINT"
        # When: the verifier admits the actual loaded runtime before accepting sample evidence.
        with pytest.raises(ConfigurationError) as failure:
            verify(fixture.write(), repository_root=fixture.repository_root)
        # Then: an ABI mismatch refuses, even if scalar output assertions happen to match.
        failure.match("LP64")

    @pytest.mark.parametrize(
        ("target", "operand", "output"),
        [
            pytest.param("cpu", "fp32", "fp32", id="cpu-fp32"),
            pytest.param("cpu", "bf16", "fp32", id="cpu-real-bf16"),
            pytest.param("gpu", "fp32", "fp32", id="gpu-fp32"),
            pytest.param("gpu", "bf16", "fp32", id="gpu-bf16-wide-store"),
            pytest.param("gpu", "bf16", "bf16", id="gpu-bf16-store"),
        ],
    )
    def test_should_reproduce_every_sample_when_actual_formats_are_bound(
        self, tmp_path: Path, target: str, operand: str, output: str
    ) -> None:
        # Given: real retained fixture bytes and independently derived complete-output hashes.
        fixture, verify = _report(tmp_path, target, operand, output)
        expected_samples = 8
        # When: the complete standalone verifier authenticates the report.
        result = verify(fixture.write(), repository_root=fixture.repository_root)
        # Then: all eight synchronized samples and the exact report bytes remain identified.
        assert len(result.compute.durations_nanoseconds) == expected_samples
        assert len(result.memory_bandwidth.durations_nanoseconds) == expected_samples
        assert (
            result.artifact.sha256 == hashlib.sha256(fixture.report_path.read_bytes()).hexdigest()
        )

    @pytest.mark.parametrize(
        "target", [pytest.param("cpu", id="cpu"), pytest.param("gpu", id="gpu")]
    )
    def test_should_refuse_a_bad_full_output_when_only_one_sample_is_corrupted(
        self, tmp_path: Path, target: str
    ) -> None:
        # Given: valid sentinel values but one mismatched complete-output hash.
        fixture, verify = _report(tmp_path, target, "bf16", "fp32")
        witness = cast(
            JsonObject, cast(JsonObject, fixture.document["compute"])["correctness_witness"]
        )
        cast(list[str], witness["observed_output_sha256"])[4] = "f" * 64
        # When: verification reaches the independently derived output witness.
        with pytest.raises(ConfigurationError) as failure:
            verify(fixture.write(), repository_root=fixture.repository_root)
        # Then: no scalar sentinel can admit the corrupted measured sample.
        failure.match("SHA-256")

    @pytest.mark.parametrize(
        "target", [pytest.param("cpu", id="cpu"), pytest.param("gpu", id="gpu")]
    )
    def test_should_refuse_changed_formats_when_the_measurement_binding_is_not_changed(
        self, tmp_path: Path, target: str
    ) -> None:
        # Given: an otherwise valid report relabelled after capture.
        fixture, verify = _report(tmp_path, target, "fp32", "fp32")
        cast(JsonObject, fixture.document["compute"])["datatype"] = "bf16"
        # When: the neutral verifier recomputes its versioned measurement binding.
        with pytest.raises(ConfigurationError) as failure:
            verify(fixture.write(), repository_root=fixture.repository_root)
        # Then: relabelling FP32 timing never creates BF16 evidence.
        failure.match(r"measurement.*binding")

    def test_should_refuse_missing_samples_when_a_gpu_copy_witness_is_shortened(
        self, tmp_path: Path
    ) -> None:
        # Given: an eight-sample report with only seven full copy-output hashes.
        fixture, verify = _report(tmp_path, "gpu", "bf16", "bf16")
        bandwidth = cast(JsonObject, fixture.document["memory_bandwidth"])
        witness = cast(JsonObject, bandwidth["correctness_witness"])
        cast(list[str], witness["observed_output_sha256"]).pop()
        # When: the closed schema checks the full-sample witness extent.
        with pytest.raises(ConfigurationError) as failure:
            verify(fixture.write(), repository_root=fixture.repository_root)
        # Then: an endpoint-only or incomplete witness cannot become a roof.
        failure.match("schema")

    @pytest.mark.parametrize(
        "target", [pytest.param("cpu", id="cpu"), pytest.param("gpu", id="gpu")]
    )
    def test_should_refuse_altered_producer_bytes_when_retained_evidence_is_tampered(
        self, tmp_path: Path, target: str
    ) -> None:
        # Given: a captured identity whose retained executable bytes have been overwritten.
        fixture, verify = _report(tmp_path, target, "fp32", "fp32")
        fixture.executable_evidence_path.write_bytes(b"foreign bytes")
        # When: the verifier authenticates the retained producer, not its report assertion.
        with pytest.raises(ConfigurationError) as failure:
            verify(fixture.write(), repository_root=fixture.repository_root)
        # Then: the corrupt producer identity is rejected before any comparison.
        failure.match(r"byte count|SHA-256")


class TestWhenBfloat16ExpectedOutputIsDerived:
    @pytest.mark.parametrize(
        ("byte_order", "word"),
        [
            pytest.param("little", b"\x80C", id="little-endian"),
            pytest.param("big", b"C\x80", id="big-endian"),
        ],
    )
    def test_should_round_ties_to_even_when_a_contraction_sum_is_not_bf16_exact(
        self, byte_order: str, word: bytes
    ) -> None:
        # Given: 257 is FP32-exact and halfway between BF16 stores 256 and 258.
        expected = hashlib.sha256(word * 17).hexdigest()
        # When: the independent complete-output oracle derives BF16 stored bytes.
        observed = uniform_output_sha256(257.0, 17, "bf16", byte_order)
        # Then: every stored value is the independently specified even tie, not FP32 bytes.
        assert observed == expected
        assert observed != hashlib.sha256(struct.pack("<f", 257.0) * 17).hexdigest()
