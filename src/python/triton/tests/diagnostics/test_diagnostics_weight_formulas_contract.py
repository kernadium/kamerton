"""Given/When/Then contracts for per-weight-block diagnostics over partial and q8 evidence."""

from __future__ import annotations

import dataclasses

import pytest
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticError,
    DiagnosticInspectionRequest,
    DiagnosticLevel,
    DiagnosticNumericSeries,
)
from kamerton_python_shared.diagnostics.raw.contracts import (
    DiagnosticProvenanceClass,
    DiagnosticSubjectId,
)
from kamerton_python_shared.diagnostics.raw.weight_formulas import evaluate as evaluate_weights

from kamerton_triton.diagnostics import inspect
from tests.diagnostics.diagnostics_formula_test_support import (
    Q8_CODEBOOK,
    binary32,
    binary64_bits,
    complete_request,
    formula_request,
    hybrid_configuration,
    series,
    subject_numbers,
    subject_outcomes,
)


def _withheld(source: str) -> DiagnosticInspectionRequest:
    request, engine, optimizer = complete_request()
    if source == "optimizer-snapshot":
        return DiagnosticInspectionRequest(request.configuration, engine, None)
    if source == "optimizer-state":
        return dataclasses.replace(
            request, optimizer_snapshot=dataclasses.replace(optimizer, states=())
        )
    if source == "gradients":
        return dataclasses.replace(
            request, engine_snapshot=dataclasses.replace(engine, gradients=())
        )
    return dataclasses.replace(request, engine_snapshot=dataclasses.replace(engine, parameters=()))


def _reshaped(source: str) -> DiagnosticInspectionRequest:
    request, engine, optimizer = complete_request()
    short = series(1.0, 2.0, 3.0)
    if source == "parameter":
        engine = dataclasses.replace(engine, parameters=(short, *engine.parameters[1:]))
    elif source == "gradient":
        engine = dataclasses.replace(engine, gradients=(short, *engine.gradients[1:]))
    else:
        state = dataclasses.replace(
            optimizer.states[0],
            first_moment=short,
            second_moment=short,
            first_beta_product=series(1.0, 1.0, 1.0),
            second_beta_product=series(1.0, 1.0, 1.0),
        )
        optimizer = dataclasses.replace(optimizer, states=(state, *optimizer.states[1:]))
    return DiagnosticInspectionRequest(request.configuration, engine, optimizer)


def _q8_request(
    first_gradient: tuple[float, ...] | None,
    codebook_size: int | None,
) -> DiagnosticInspectionRequest:
    """Every parameter q8-backed under the hybrid variant, with one chosen first gradient."""

    request, engine, optimizer = complete_request()
    configuration, configuration_sha256 = hybrid_configuration(request.configuration)
    gradients = () if first_gradient is None else (series(*first_gradient), *engine.gradients[1:])
    codebook = (
        None
        if codebook_size is None
        else DiagnosticNumericSeries(Q8_CODEBOOK.values[:codebook_size])
    )
    return DiagnosticInspectionRequest(
        configuration,
        dataclasses.replace(engine, configuration_sha256=configuration_sha256, gradients=gradients),
        dataclasses.replace(
            optimizer,
            configuration_sha256=configuration_sha256,
            states=tuple(
                dataclasses.replace(state, uses_blockwise_q8=True) for state in optimizer.states
            ),
            codebook=codebook,
            optimizer_variant_id="hybrid_blockwise_adamw8bit",
        ),
    )


class WhenWeightBlockEvidenceIsWithheld:
    @pytest.mark.parametrize(
        ("source", "expected"),
        (
            pytest.param(
                "optimizer-snapshot",
                {
                    "absolute_mean": "observed",
                    "absolute_max": "observed",
                    "update_to_weight_ratio": "update_source_unavailable",
                    "moment_norms": "optimizer_moment_source_unavailable",
                    "quantization_error": "quantization_source_unavailable",
                },
                id="no-optimizer-snapshot",
            ),
            pytest.param(
                "optimizer-state",
                {
                    "absolute_mean": "observed",
                    "absolute_max": "observed",
                    "update_to_weight_ratio": "update_source_unavailable",
                    "moment_norms": "optimizer_moment_source_unavailable",
                    "quantization_error": "quantization_source_unavailable",
                },
                id="no-parameter-state",
            ),
            pytest.param(
                "gradients",
                {
                    "absolute_mean": "gradient_source_unavailable",
                    "absolute_max": "gradient_source_unavailable",
                    "update_to_weight_ratio": "update_source_unavailable",
                    "moment_norms": "observed",
                    "quantization_error": "quantization_source_unavailable",
                },
                id="no-gradients",
            ),
            pytest.param(
                "parameters",
                {
                    "absolute_mean": "parameter_source_unavailable",
                    "absolute_max": "parameter_source_unavailable",
                    "update_to_weight_ratio": "parameter_source_unavailable",
                    "moment_norms": "observed",
                    "quantization_error": "quantization_source_unavailable",
                },
                id="no-parameters",
            ),
        ),
    )
    def should_publish_the_exact_unavailable_reason_per_field(
        self, source: str, expected: dict[str, str]
    ) -> None:
        # Given: the complete asymmetric fixture with exactly one evidence source withheld
        request = _withheld(source)

        # When: the full registry is inspected
        inspection = inspect(request)

        # Then: every first-weight-block cell is observed or names its exact missing source
        assert subject_outcomes(inspection, "per_weight_block:0:0") == expected


class WhenWeightBlockEvidenceDisagreesWithItsGraphShape:
    @pytest.mark.parametrize(
        "source",
        (
            pytest.param("parameter", id="parameter-values"),
            pytest.param("gradient", id="parameter-gradient"),
            pytest.param("moments", id="optimizer-moments"),
        ),
    )
    def should_refuse_the_inspection_before_reducing_a_foreign_extent(self, source: str) -> None:
        # Given: first-parameter evidence with three values where the 2x2 graph plan needs four
        request = _reshaped(source)

        # When: the weight-block formulas read that evidence
        with pytest.raises(DiagnosticError) as error:
            inspect(request)

        # Then: the extent disagreement is refused instead of reduced
        assert str(error.value) == "diagnostic parameter evidence disagrees with its graph shape"


class WhenAWeightFormulaReceivesAForeignCell:
    @pytest.mark.parametrize(
        ("subject", "field_suffix", "message"),
        (
            pytest.param(
                DiagnosticSubjectId(DiagnosticLevel.PER_LAYER, 0, None),
                "per_weight_block.absolute_mean",
                "weight-block subject has no block coordinate",
                id="layer-subject",
            ),
            pytest.param(
                DiagnosticSubjectId(DiagnosticLevel.PER_WEIGHT_BLOCK, 0, 1),
                "per_weight_block.absolute_max",
                "diagnostic weight-block ordinal is outside the parameter",
                id="second-block-of-one-block-matrix",
            ),
            pytest.param(
                DiagnosticSubjectId(DiagnosticLevel.PER_WEIGHT_BLOCK, 0, 0),
                "per_layer.weight_norm",
                "per-weight-block formula identity is outside the closed registry",
                id="per-layer-field",
            ),
        ),
    )
    def should_refuse_the_cell_without_reducing(
        self, subject: DiagnosticSubjectId, field_suffix: str, message: str
    ) -> None:
        # Given: one formula cell whose subject or field is outside the weight-block registry
        request, _engine, _optimizer = complete_request()
        cell = formula_request(request, subject, field_suffix)

        # When: the weight-block formula module evaluates that cell directly
        with pytest.raises(DiagnosticError) as error:
            evaluate_weights(cell)

        # Then: the exact coordinate or registry refusal is raised
        assert str(error.value) == message


class WhenDiagnosticReductionOverflowsBinary64:
    def should_refuse_nonfinite_result_when_a_formula_overflows(self) -> None:
        # Given: actual finite snapshot values whose ordered squared norm overflows binary64.
        request, engine, _optimizer = complete_request()
        block, signal, matrix = engine.neuron_signals[0]
        overflowing = dataclasses.replace(
            matrix, values=DiagnosticNumericSeries((1.0e308,) * len(matrix.values))
        )
        engine = dataclasses.replace(
            engine, neuron_signals=((block, signal, overflowing), *engine.neuron_signals[1:])
        )
        # When: inspection executes the single family formula owner.
        with pytest.raises(DiagnosticError) as caught:
            inspect(dataclasses.replace(request, engine_snapshot=engine))
        # Then: overflow is refused as a nonfinite raw numeric value.
        assert str(caught.value) == "diagnostic raw value does not match its numeric kind"


class WhenQ8MomentsAreInspected:
    def should_bind_the_hand_derived_round_trip_error(self) -> None:
        # Given: q8 states, a uniform 1/128 codebook, and first-block moments (2, 0.6, -0.6, 0)
        request = _q8_request((2.0, 0.6, -0.6, 0.0), 256)

        # When: the full registry is inspected
        inspection = inspect(request)

        # Then: codes 255, 166, 90, 128 give the exact normalized mean round-trip error
        rounded = binary32(0.6) - 0.59375
        expected = (0.015625 + rounded + rounded) / 4 / (2.0 + 1.0e-12)
        assert subject_numbers(inspection, "per_weight_block:0:0", "quantization_error") == (
            binary64_bits(expected),
        )
        assert subject_numbers(inspection, "per_weight_block:1:0", "quantization_error") == (0,)
        metric = next(
            item
            for item in inspection.metrics
            if item.subject_id.canonical_identity == "per_weight_block:0:0"
            and item.field.field_id.endswith(".quantization_error")
        )
        assert metric.provenance is not None
        assert metric.provenance.provenance_class is (
            DiagnosticProvenanceClass.ENGINE_AND_OPTIMIZER_SNAPSHOTS
        )
        assert metric.provenance.identity_sha256 == inspection.snapshot_identity_sha256

    @pytest.mark.parametrize(
        ("first_gradient", "codebook_size"),
        (
            pytest.param((2.0, 0.6, -0.6, 0.0), None, id="no-codebook"),
            pytest.param(None, 256, id="no-hypothetical-update"),
        ),
    )
    def should_publish_no_evidence_when_a_q8_input_is_absent(
        self, first_gradient: tuple[float, ...] | None, codebook_size: int | None
    ) -> None:
        # Given: q8-backed states missing either the codebook or the gradient behind the update
        request = _q8_request(first_gradient, codebook_size)

        # When: the full registry is inspected
        inspection = inspect(request)

        # Then: the quantization cell names the q8 source as unavailable
        outcomes = subject_outcomes(inspection, "per_weight_block:0:0")
        assert outcomes["quantization_error"] == "quantization_source_unavailable"

    @pytest.mark.parametrize(
        ("first_gradient", "codebook_size", "message"),
        (
            pytest.param(
                (2.0, 0.6, -0.6, 0.0),
                255,
                "diagnostic q8 codebook must contain 256 values",
                id="short-codebook",
            ),
            pytest.param(
                (1.0e39, 0.0, 0.0, 0.0),
                256,
                "diagnostic q8 candidate is not finite binary32",
                id="moment-beyond-binary32",
            ),
        ),
    )
    def should_refuse_q8_inputs_outside_the_codec(
        self, first_gradient: tuple[float, ...], codebook_size: int, message: str
    ) -> None:
        # Given: a q8 request whose codebook or hypothetical first moment leaves the codec domain
        request = _q8_request(first_gradient, codebook_size)

        # When: the full registry is inspected
        with pytest.raises(DiagnosticError) as error:
            inspect(request)

        # Then: the q8 refusal is raised instead of a quantization number
        assert str(error.value) == message
