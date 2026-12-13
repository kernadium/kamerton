"""Executed-HLO projection controls, not physical vendor-route evidence."""

import hashlib
from dataclasses import replace

import pytest
from kamerton_python_shared.capability.compiler_emission import EmittedCapabilityFile

from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine.capability.capability_assessment import ExecutedDTypeObservation
from kamerton_jax.engine.capability.capability_library import (
    LIBRARY_PROBE_NOT_CLAIMED,
    observe_executed_library_route,
)


def _matrix_record(text: str) -> ExecutedDTypeObservation:
    """Explicit synthetic matrix custody; no compilation or hardware claim."""
    return ExecutedDTypeObservation(
        ElementDataType.BF16,
        (0x40000000, 0x40800000, 0x40C00000, 0x41000000),
        text,
        ElementDataType.FP32,
        (EmittedCapabilityFile("synthetic-only.txt", b"structural-only"),),
        (("xla_dump_to", "/synthetic-only-stage"),),
    )


class WhenExecutedLibraryProgramEvidenceIsProjected:
    @pytest.mark.parametrize(
        "target",
        (
            pytest.param("__cublas$gemm", id="pinned-rocm-gemm-identifier"),
            pytest.param("__cublas$lt$matmul", id="pinned-rocm-lt-identifier"),
        ),
    )
    def should_bind_recognized_target_to_the_exact_retained_program(self, target: str) -> None:
        # Given: explicit synthetic HLO uses one identifier verified in the pinned ROCm image.
        record = _matrix_record(
            "HloModule structural_only\nROOT product = custom-call(), "
            f'custom_call_target="{target}"'
        )
        # When: the actual projection reads only this exact retained program.
        observation = observe_executed_library_route(record)
        # Then: the scoped result joins its program digest, never native-matrix evidence.
        assert observation.vendor_custom_call_targets == (target,)
        assert observation.library_accelerated is True
        assert observation.unclaimed_reason is None
        assert (
            observation.executed_program_sha256
            == hashlib.sha256(record.compiler_text.encode("utf-8")).hexdigest()
        )
        assert not hasattr(observation, "native_matrix_core_on_this_device")

    @pytest.mark.parametrize(
        "text",
        (
            pytest.param(
                "HloModule structural_only\nROOT product = dot()", id="small-dot-not-claimed"
            ),
            pytest.param(
                'HloModule structural_only\ncustom_call_target="__hipblas$gemm"',
                id="invented-hip-prefix-not-recognized",
            ),
            pytest.param(
                'HloModule structural_only\ncustom_call_target="__cublas$lt$matmul$f8"',
                id="other-dtype-target-not-recognized",
            ),
        ),
    )
    def should_report_only_shape_limited_nonclaim_when_the_program_has_no_matching_target(
        self, text: str
    ) -> None:
        # Given: a synthetic program lacks the exact GEMM targets for this dtype probe.
        # When: its retained program is projected without another lowering or architecture table.
        observation = observe_executed_library_route(_matrix_record(text))
        # Then: false is narrowly not-claimed, never hardware not-supported.
        assert observation.vendor_custom_call_targets == ()
        assert observation.library_accelerated is False
        assert observation.unclaimed_reason == LIBRARY_PROBE_NOT_CLAIMED

    @pytest.mark.parametrize(
        ("record", "expected_message"),
        (
            pytest.param(
                _matrix_record('not HLO custom_call_target="__cublas$gemm"'),
                "library probe requires retained executed-program HLO",
                id="missing-executed-program-hlo",
            ),
            pytest.param(
                replace(
                    _matrix_record("HloModule structural_only"),
                    result_dtype=ElementDataType.BF16,
                    output_words=(0,),
                ),
                "library probe requires its actual FP32 matrix result storage",
                id="crossed-result-storage",
            ),
        ),
    )
    def should_refuse_an_incomplete_matrix_record_instead_of_emitting_false(
        self, record: ExecutedDTypeObservation, expected_message: str
    ) -> None:
        # Given: the probe record lacks a required executed-program or result-storage field.
        # When: the actual library projection receives the incomplete record.
        with pytest.raises(ValueError, match=expected_message):
            observe_executed_library_route(record)
        # Then: its supplied fields remain unchanged and no route verdict escaped.
        assert record.dtype is ElementDataType.BF16
