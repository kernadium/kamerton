"""CPU-only custody/denominator controls, never device-capability qualification."""

import hashlib
from pathlib import Path

import jax
import numpy as np
import pytest
import rfc8785
from jaxlib.version import __version__ as jaxlib_version
from kamerton_python_shared.capability.compiler_emission import EmittedCapabilityFile

from kamerton_jax._internal import capability_runtime, jax_backend
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine.capability.capability_assessment import (
    CAPABILITY_DTYPES,
    ExecutedDTypeObservation,
    assess_native_capabilities,
    assess_native_matrix_operations,
)
from kamerton_jax.engine.capability.capability_library import observe_executed_library_route
from kamerton_jax.engine.capability.capability_observation import (
    JAX_COMPUTE_CAPABILITY_SCHEME,
    CapabilityRuntimeDevice,
    CapabilityTargetNotObservedError,
)


class _ObservationPort:
    """Explicit physical-property double; stored outputs are structural fixture data."""

    def __init__(self) -> None:
        self.calls: list[ElementDataType] = []
        self.changed_device = False

    def reauthenticate_view(self, anchor: TensorView) -> None:
        jax_backend.reauthenticate_view(anchor)

    def is_executable_route_device(self, anchor: TensorView) -> bool:
        jax_backend.reauthenticate_view(anchor)
        return True

    def observe_runtime_device(self, anchor: TensorView) -> CapabilityRuntimeDevice:
        jax_backend.reauthenticate_view(anchor)
        target = (
            "gfx1151:changed-double" if self.changed_device and self.calls else "gfx1151:double"
        )
        return CapabilityRuntimeDevice(
            target, 0, 0, "synthetic-test", JAX_COMPUTE_CAPABILITY_SCHEME
        )

    def execute_dtype_probe(
        self, anchor: TensorView, dtype: ElementDataType
    ) -> ExecutedDTypeObservation:
        jax_backend.reauthenticate_view(anchor)
        self.calls.append(dtype)
        return ExecutedDTypeObservation(
            dtype,
            (0,),
            "structural-only compiler text",
            dtype,
            (EmittedCapabilityFile("synthetic.txt", b"structural-only"),),
            (("xla_dump_to", "/synthetic-only-stage"),),
        )


class WhenPrivateCapabilityAssessmentCollectsNativeObservations:
    def should_execute_every_dtype_in_order_without_advertising_other_predicates(self) -> None:
        # Given: a real host view and an explicitly synthetic physical observation port.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        operations = _ObservationPort()
        # When: the actual assessment orchestrator collects its two required records.
        assessment = assess_native_capabilities(anchor, operations)
        # Then: full ordered custody exists, with no provider/library/matrix truth invented.
        assert tuple(operations.calls) == CAPABILITY_DTYPES
        assert tuple(value.dtype for value in assessment.dtypes) == CAPABILITY_DTYPES
        assert not hasattr(assessment, "predicate_rows")
        assert not hasattr(assessment, "capabilities")

    def should_refuse_when_the_selected_device_changes_during_assessment(self) -> None:
        # Given: the same explicit boundary double changes its token only after probe work.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        operations = _ObservationPort()
        operations.changed_device = True
        # When: actual reauthentication compares the final observation with the first.
        with pytest.raises(ValueError, match="device changed"):
            assess_native_capabilities(anchor, operations)
        # Then: no partial or crossed native assessment escapes.
        assert tuple(operations.calls) == CAPABILITY_DTYPES

    def should_refuse_real_host_storage_before_compiling_any_device_probe(self) -> None:
        # Given: actual CPU storage, not a physical-boundary double.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        operations = capability_runtime.JaxCapabilityObservationOperations()
        # When: the native adapter is asked to compile the BF16 capability probe.
        with pytest.raises(CapabilityTargetNotObservedError, match="physical ROCm"):
            operations.execute_dtype_probe(anchor, ElementDataType.BF16)
        # Then: the host view remains CPU storage and is not a substituted success.
        assert not jax_backend.is_rocm_device(anchor)

    def should_refuse_a_crossed_dtype_when_the_probe_returns_a_native_record(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a structural port returns FP32 where the required first probe is BF16.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        operations = _ObservationPort()

        def crossed_probe(_anchor: TensorView, _dtype: ElementDataType) -> ExecutedDTypeObservation:
            return ExecutedDTypeObservation(
                ElementDataType.FP32,
                (0,),
                "structural-only text",
                ElementDataType.FP32,
                (EmittedCapabilityFile("synthetic.txt", b"structural-only"),),
                (("xla_dump_to", "/synthetic-only-stage"),),
            )

        monkeypatch.setattr(operations, "execute_dtype_probe", crossed_probe)
        # When: the engine joins the returned record to its exact requested dtype.
        with pytest.raises(ValueError, match="foreign or crossed dtype"):
            assess_native_capabilities(anchor, operations)
        # Then: no completed denominator or registered predicate escapes.
        assert operations.calls == []

    def should_refuse_missing_compiler_text_when_the_native_probe_finishes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: real CPU storage with only the physical predicate explicitly doubled.
        # This is a compiler-result refusal control, never physical dtype evidence.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        monkeypatch.setattr(jax.stages.Compiled, "as_text", lambda _compiled: None)
        operations = capability_runtime.JaxCapabilityObservationOperations()
        # When: actual tiny CPU compilation/execution finishes but its text record is absent.
        with pytest.raises(RuntimeError, match="did not expose native compiler text"):
            operations.execute_dtype_probe(anchor, ElementDataType.BF16)
        # Then: no complete dtype observation is returned and storage remains CPU-owned.
        device = next(iter(jax_backend.logical_array(anchor).devices()))
        assert device.platform == "cpu"

    @pytest.mark.parametrize(
        "dtype,words,text,expected_message",
        (
            pytest.param(
                ElementDataType.FP64,
                (0,),
                "text",
                "capability dtype observation is outside the closed denominator",
                id="extra-dtype",
            ),
            pytest.param(
                ElementDataType.BF16,
                (True,),
                "text",
                "capability dtype observation has incomplete native execution bytes",
                id="boolean-word",
            ),
            pytest.param(
                ElementDataType.BF16,
                (65536,),
                "text",
                "capability dtype observation has incomplete native execution bytes",
                id="oversized-word",
            ),
            pytest.param(
                ElementDataType.BF16,
                (),
                "text",
                "capability dtype observation has incomplete native execution bytes",
                id="missing-output",
            ),
            pytest.param(
                ElementDataType.BF16,
                (0,),
                "",
                "capability dtype observation has incomplete native execution bytes",
                id="missing-compiler-text",
            ),
        ),
    )
    def should_refuse_incomplete_or_foreign_native_probe_fields(
        self, dtype: ElementDataType, words: tuple[int, ...], text: str, expected_message: str
    ) -> None:
        # Given: one discriminating malformed raw-observation field per case.
        # When: the actual private observation constructor authenticates its fields.
        with pytest.raises(ValueError, match=expected_message):
            ExecutedDTypeObservation(
                dtype,
                words,
                text,
                dtype,
                (EmittedCapabilityFile("synthetic.txt", b"structural-only"),),
                (("xla_dump_to", "/synthetic-only-stage"),),
            )
        # Then: construction never supplies a record usable by the closed assessment.
        assert (
            dtype not in CAPABILITY_DTYPES
            or not words
            or not text
            or any(type(word) is not int or word >= 1 << (8 * dtype.byte_count) for word in words)
        )


class WhenPrivateMatrixProbesExecuteOwnedDtypeOperations:
    @pytest.mark.parametrize(
        "dtype",
        (
            pytest.param(ElementDataType.BF16, id="bf16-operands-fp32-result"),
            pytest.param(ElementDataType.FP32, id="fp32-operands-fp32-result"),
        ),
    )
    def should_retain_actual_cpu_dot_words_and_text_without_claiming_a_gpu_route(
        self, monkeypatch: pytest.MonkeyPatch, dtype: ElementDataType, tmp_path: Path
    ) -> None:
        # Given: real CPU storage with only the physical predicate explicitly doubled.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        operations = capability_runtime.JaxCapabilityObservationOperations()
        # When: the actual native dot is compiled, executed, synchronized and read back.
        observation = operations.execute_matrix_probe(anchor, dtype)
        # Then: exact integer-dot outputs are FP32; compiler text is not matrix/ISA proof.
        assert observation.dtype is dtype
        assert observation.result_dtype is ElementDataType.FP32
        assert observation.output_words == (0x40000000, 0x40800000, 0x40C00000, 0x41000000)
        assert observation.compiler_text
        assert observation.emitted_files
        assert any(file.name.endswith(".txt") for file in observation.emitted_files)
        assert observation.compiler_options[0][0] == "xla_dump_to"
        assert next(iter(jax_backend.logical_array(anchor).devices())).platform == "cpu"
        library = observe_executed_library_route(observation)
        assert library.vendor_custom_call_targets == ()
        assert library.library_accelerated is False
        assert (
            library.unclaimed_reason
            == "library_acceleration_not_claimed_by_shape_limited_2x2_probe"
        )
        # Retain executed CPU preparation bytes, not a HIP target/predicate claim.
        emitted_records = []
        for file in observation.emitted_files:
            retained_path = tmp_path / file.name
            retained_path.parent.mkdir(parents=True, exist_ok=True)
            retained_path.write_bytes(file.payload)
            emitted_records.append(
                {"name": file.name, "byte_count": str(len(file.payload)), "sha256": file.sha256}
            )
        (tmp_path / "compiler-text.txt").write_text(observation.compiler_text, encoding="utf-8")
        (tmp_path / "CPU-PREPARATION.json").write_bytes(
            rfc8785.dumps(
                {
                    "scope": "actual_cpu_compilation_with_explicit_physical_predicate_double",
                    "jax_version": jax.__version__,
                    "jaxlib_version": jaxlib_version,
                    "actual_device_platform": "cpu",
                    "compute_dtype": dtype.value,
                    "result_dtype": observation.result_dtype.value,
                    "output_words": list(observation.output_words),
                    "compiler_options": [list(item) for item in observation.compiler_options],
                    "compiler_text_sha256": hashlib.sha256(
                        observation.compiler_text.encode("utf-8")
                    ).hexdigest(),
                    "emitted_files": emitted_records,
                    "library_accelerated_by_shape_limited_probe": library.library_accelerated,
                    "library_unclaimed_reason": library.unclaimed_reason,
                    "library_program_sha256": library.executed_program_sha256,
                }
            )
        )

    def should_refuse_genuine_host_storage_before_matrix_compilation(self) -> None:
        # Given: genuine CPU storage with no physical predicate double.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        operations = capability_runtime.JaxCapabilityObservationOperations()
        # When: a physical matrix probe is requested.
        with pytest.raises(CapabilityTargetNotObservedError, match="physical ROCm"):
            operations.execute_matrix_probe(anchor, ElementDataType.BF16)
        # Then: the original view remains a host allocation, not a substituted device route.
        assert not jax_backend.is_rocm_device(anchor)

    def should_refuse_missing_compiler_text_after_actual_matrix_execution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: CPU storage, a physical predicate double, and an absent compiled text record.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        monkeypatch.setattr(jax.stages.Compiled, "as_text", lambda _compiled: None)
        # When: actual CPU dot execution finishes but its observation is incomplete.
        with pytest.raises(RuntimeError, match="did not expose native compiler text"):
            capability_runtime.JaxCapabilityObservationOperations().execute_matrix_probe(
                anchor, ElementDataType.BF16
            )
        # Then: no completed physical observation record escapes.
        assert next(iter(jax_backend.logical_array(anchor).devices())).platform == "cpu"

    def should_reject_matrix_result_words_narrowed_to_operand_dtype(self) -> None:
        # Given: a synthetic matrix port returns BF16 output instead of required FP32 storage.
        class MatrixPort(_ObservationPort):
            def execute_matrix_probe(
                self, anchor: TensorView, dtype: ElementDataType
            ) -> ExecutedDTypeObservation:
                return self.execute_dtype_probe(anchor, dtype)

        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        operations = MatrixPort()
        # When: the existing closed assessment joins every returned store dtype.
        with pytest.raises(ValueError, match="did not retain FP32 result storage"):
            assess_native_matrix_operations(anchor, operations)
        # Then: all required records were visited, without replacing a missing store.
        assert tuple(operations.calls) == CAPABILITY_DTYPES

    def should_refuse_absent_emission_after_actual_cpu_compilation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: actual CPU compilation and an explicit failing file-custody boundary double.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)

        def missing_files(_stage: object, _byte_count: int) -> None:
            raise RuntimeError("capability compiler retained no emitted files")

        monkeypatch.setattr(capability_runtime, "capture_emitted_files", missing_files)
        # When: the native matrix probe reaches capture after compile, execution and sync.
        with pytest.raises(RuntimeError, match="retained no emitted files"):
            capability_runtime.JaxCapabilityObservationOperations().execute_matrix_probe(
                anchor, ElementDataType.BF16
            )
        # Then: execution without retained emission is never a completed observation.
        assert next(iter(jax_backend.logical_array(anchor).devices())).platform == "cpu"
