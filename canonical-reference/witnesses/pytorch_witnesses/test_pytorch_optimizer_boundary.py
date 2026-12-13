"""Explicit identity boundary for the pinned AdamW baseline used by Hybrid testimony."""

from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.optimizer.state_persistence import codec, storage
from witnesses.pytorch_witnesses import pytorch_optimizer, pytorch_optimizer_provenance
from witnesses.pytorch_witnesses.pytorch_optimizer import (
    _build_diagnostic_delta_record,
    _canonical_optimizer_steps,
    diagnostic_optimizer_delta_record,
    pytorch_adamw_steps,
)
from witnesses.pytorch_witnesses.pytorch_optimizer_provenance import optimizer_source_identity

type Registry = dict[str, FloatTensor]

_MATRIX_ELEMENT_COUNT = 4096
_COMPARISON_INPUT_SHA256 = {
    1: "78acd3bbf66a1fe0fdb691debf615fda45956109828032da0bf2a3a1a3c0e63a",
    2: "3e021ab6b29ece9979a942b3455363030de8cca181c09886223f87d9f3e14028",
}
_DELTA_HEX = {
    1: (
        *("0x0.0p+0", "0x1.2492492000000p-26", "0x1.2492492000000p-26"),
        *("0x1.b000000000000p-9", "0x1.b000000000000p-9", "0x0.0p+0"),
        *("0x1.2841000000000p-9", "0x1.2841000000000p-9", "0x0.0p+0"),
    ),
    2: (
        *("0x1.92b8000000000p-11", "0x1.92b7af69b5800p-11", "0x1.40ebe89800000p-25"),
        *("0x1.6836000000000p-8", "0x1.6836000000000p-8", "0x0.0p+0"),
        *("0x1.87b0000000000p-9", "0x1.87b0000000000p-9", "0x0.0p+0"),
    ),
}


def _configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=64,
        model_width=64,
        intermediate_width=64,
        block_count=1,
        output_width=64,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _optimizer_configuration() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="hybrid_blockwise_adamw8bit",
        learning_rate=0.125,
        beta_one=0.5,
        beta_two=0.25,
        optimizer_epsilon=0.125,
        weight_decay=0.0,
        variant_payload=OptimizerVariantPayload(),
    )


def _parameters(graph: ModelConfiguration) -> Registry:
    return {
        spec.name: np.full(spec.shape, 0.25, dtype=np.float32) for spec in parameter_specs(graph)
    }


def _gradients(graph: ModelConfiguration, step_number: int) -> Registry:
    gradients: Registry = {}
    for spec_number, spec in enumerate(parameter_specs(graph)):
        ordinal = np.arange(prod(spec.shape), dtype=np.float32).reshape(spec.shape)
        gradients[spec.name] = (
            np.remainder(ordinal + np.float32(spec_number + step_number), np.float32(31.0))
            - np.float32(15.0)
        ) / np.float32(16.0)
    return gradients


class WhenHybridUsesThePinnedPlainAdamWComparisonLegs:
    def should_read_stored_moments_without_calling_the_canonical_decoder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: completed canonical and witness steps before canonical decoding is poisoned
        graph = _configuration()
        optimizer = _optimizer_configuration()
        parameters = _parameters(graph)
        gradients = (_gradients(graph, 1),)
        canonical = _canonical_optimizer_steps(graph, optimizer, parameters, gradients)
        snapshots = tuple(
            pytorch_adamw_steps(
                configuration=graph,
                optimizer_configuration=optimizer,
                parameter_registry=parameters,
                gradient_registries=gradients,
                dtype_identity=dtype,
            )
            for dtype in ("float32", "float64")
        )

        def readback() -> pytorch_optimizer.OptimizerDiagnosticDeltaRecord:
            return _build_diagnostic_delta_record(
                configuration=graph,
                canonical_result=canonical,
                pytorch_float32=snapshots[0],
                pytorch_float64=snapshots[1],
                comparison_identity=(snapshots[0].comparison_input_sha256, 1),
            )

        expected = readback()

        def forbidden_decoder(*_arguments: object, **_keywords: object) -> None:
            raise AssertionError("canonical numerical decoder reached by witness readback")

        monkeypatch.setattr(storage, "validate_and_decode_payload", forbidden_decoder)
        monkeypatch.setattr(storage, "decode_moment", forbidden_decoder)
        monkeypatch.setattr(codec, "decode_moment", forbidden_decoder)
        # The old readback imported this alias; poisoning only storage would miss that call.
        monkeypatch.setattr(
            pytorch_optimizer, "validate_and_decode_payload", forbidden_decoder, raising=False
        )

        # When: only readback/report assembly runs, not a legitimate canonical optimizer step
        observed = readback()

        # Then: every numerical and provenance field is unchanged without the shared decoder
        assert observed == expected

    @pytest.mark.parametrize("step_count", (1, 2), ids=("one-step", "two-steps"))
    def should_bind_variant_provenance_and_measure_storage_loss_without_a_verdict(
        self, step_count: int
    ) -> None:
        # Given: five q8-eligible matrices and one or two fixed-gradient Hybrid steps
        graph = _configuration()
        parameters = _parameters(graph)
        gradients = tuple(_gradients(graph, step) for step in range(1, step_count + 1))
        optimizer = _optimizer_configuration()
        assert all(
            prod(spec.shape) == _MATRIX_ELEMENT_COUNT
            for spec in parameter_specs(graph)
            if spec.kind == "matrix_weight"
        )

        # When: plain Torch AdamW and the three-leg Hybrid reporter consume one bound request
        snapshot = pytorch_adamw_steps(
            configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
            gradient_registries=gradients,
            dtype_identity="float32",
        )
        record = diagnostic_optimizer_delta_record(
            configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
            gradient_registries=gradients,
        )

        # Then: identities say Hybrid-vs-plain-AdamW and distances expose q8 loss without judging it
        assert snapshot.optimizer_variant == "hybrid_blockwise_adamw8bit"
        assert record.optimizer_variant == "hybrid_blockwise_adamw8bit"
        assert record.comparison_input_sha256 == snapshot.comparison_input_sha256
        assert record.comparison_input_sha256 == _COMPARISON_INPUT_SHA256[step_count]
        expected_commit, expected_dirty = optimizer_source_identity()
        assert (record.source_commit, record.source_dirty) == (expected_commit, expected_dirty)
        assert not hasattr(record, "canonical_adamw32_reference_commit")
        assert not hasattr(record, "canonical_hybrid_reference_commit")
        observed_delta_hex = tuple(
            value.hex()
            for deltas in (
                record.parameter_registry_deltas,
                record.first_moment_deltas,
                record.second_moment_deltas,
            )
            for value in (
                deltas.canonical_to_pytorch_float32,
                deltas.canonical_to_pytorch_float64,
                deltas.pytorch_float32_to_float64,
            )
        )
        assert observed_delta_hex == _DELTA_HEX[step_count]
        assert not any(hasattr(record, name) for name in ("passed", "tolerance", "verdict"))


class WhenOneComparisonLegClaimsAnotherOptimizerVariant:
    def should_refuse_to_assemble_one_diagnostic_identity(self) -> None:
        # Given: genuine Hybrid canonical/fp32 legs but an fp64 snapshot relabeled AdamW32
        graph = _configuration()
        optimizer = _optimizer_configuration()
        parameters = _parameters(graph)
        gradients = (_gradients(graph, 1),)
        canonical = _canonical_optimizer_steps(graph, optimizer, parameters, gradients)
        fp32 = pytorch_adamw_steps(
            configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
            gradient_registries=gradients,
            dtype_identity="float32",
        )
        fp64 = pytorch_adamw_steps(
            configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
            gradient_registries=gradients,
            dtype_identity="float64",
        )

        # When: record assembly receives the cross-variant substitution
        with pytest.raises(RuntimeError, match="do not share one input identity") as refusal:
            _build_diagnostic_delta_record(
                configuration=graph,
                canonical_result=canonical,
                pytorch_float32=fp32,
                pytorch_float64=replace(fp64, optimizer_variant="adamw32"),
                comparison_identity=(fp32.comparison_input_sha256, 1),
            )

        # Then: the typed refusal identifies the inconsistent diagnostic input
        assert refusal.type is RuntimeError


class WhenTheWitnessStepCountLeavesItsBoundedScope:
    @pytest.mark.parametrize("step_count", (0, 3), ids=("zero", "three"))
    def should_refuse_before_constructing_a_torch_optimizer(self, step_count: int) -> None:
        # Given: a fixed-gradient sequence outside the one-or-two-step witness boundary
        graph = _configuration()
        gradients = tuple(_gradients(graph, step) for step in range(1, step_count + 1))

        # When: the bounded witness validates the complete request
        # Then: it refuses scope expansion before any optimizer step can run
        with pytest.raises(ValueError, match="exactly one or two steps"):
            pytorch_adamw_steps(
                configuration=graph,
                optimizer_configuration=_optimizer_configuration(),
                parameter_registry=_parameters(graph),
                gradient_registries=gradients,
                dtype_identity="float32",
            )


class WhenOptimizerDiagnosticProvenanceIsMeasured:
    def should_record_actual_checkout_facts_without_a_static_source_inventory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the imported canonical and witness modules share their actual checkout.
        source_root = Path(__file__).resolve().parents[3]
        facts = {"source_commit": "1" * 40, "source_dirty": True}
        observed: list[Path] = []

        def capture(root: Path) -> dict[str, object]:
            observed.append(root)
            return facts

        monkeypatch.setattr(pytorch_optimizer_provenance, "generation_source_record", capture)
        # When: a diagnostic records its source facts.
        assert optimizer_source_identity() == (facts["source_commit"], facts["source_dirty"])
        # Then: the actual imported checkout, not a supplied digest or closed file list, is used.
        assert observed == [source_root]

    def should_refuse_another_checkout_as_the_imported_canonical_source(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: the witness is located outside the checkout providing imported canonical code
        monkeypatch.setattr(
            pytorch_optimizer_provenance,
            "__file__",
            str(
                tmp_path
                / "canonical-reference/witnesses/pytorch_witnesses/pytorch_optimizer_provenance.py"
            ),
        )

        # When: fresh provenance is requested from the inconsistent source roots
        # Then: it refuses instead of binding an unrelated checkout's source and decisions
        with pytest.raises(RuntimeError, match="must share one source root"):
            optimizer_source_identity()
