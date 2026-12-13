"""Diagnostics snapshots whose evidence sources can be withheld or reshaped one at a time.

The complete values are the asymmetric fixture of ``diagnostic_inspection_test_support``; the
ports here only let a test drop or replace one source, attach a q8 codebook, or build the formula
request exactly as ``diagnostics.inspect`` builds it for one registered cell.
"""

from __future__ import annotations

import dataclasses
import hashlib
import struct
from dataclasses import dataclass

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ParameterShapePlan,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticEvidenceDisposition,
    DiagnosticInspection,
    DiagnosticInspectionRequest,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
)
from kamerton_python_shared.diagnostics.raw.contracts import (
    DiagnosticFieldDefinition,
    DiagnosticSubjectId,
)
from kamerton_python_shared.diagnostics.raw.identities import snapshot_identity
from kamerton_python_shared.diagnostics.raw.registry import DIAGNOSTIC_FIELDS
from kamerton_python_shared.diagnostics.raw.snapshots import DiagnosticFormulaRequest

from kamerton_triton.configuration import LossIdentity
from tests.diagnostics.diagnostic_inspection_test_support import (
    ENGINE_SNAPSHOT_SHA256,
    OPTIMIZER_SNAPSHOT_SHA256,
    PARAMETER_GENERATION_ID,
    inspection_request,
)

type NeuronSignals = tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...]
type LayerSignals = tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...]

Q8_CODEBOOK = DiagnosticNumericSeries(tuple((code - 128) / 128 for code in range(256)))


@dataclass(frozen=True, slots=True)
class PartialEngineSnapshot:
    """Read-only engine port; every source is independently present, absent, or reshaped."""

    configuration_sha256: str
    parameters: tuple[DiagnosticNumericSeries, ...]
    gradients: tuple[DiagnosticNumericSeries, ...]
    losses: DiagnosticNumericSeries | None
    neuron_signals: NeuronSignals
    layer_signals: LayerSignals
    parameter_generation_id: str = PARAMETER_GENERATION_ID
    snapshot_identity_sha256: str = ENGINE_SNAPSHOT_SHA256

    def parameter(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        present = 0 <= parameter_index < len(self.parameters)
        return self.parameters[parameter_index] if present else None

    def parameter_gradient(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        present = 0 <= parameter_index < len(self.gradients)
        return self.gradients[parameter_index] if present else None

    def per_sample_losses(self) -> DiagnosticNumericSeries | None:
        return self.losses

    def neuron_signal(
        self, block_number: int, signal: DiagnosticNeuronSignal
    ) -> DiagnosticNumericMatrix | None:
        return next(
            (
                matrix
                for block, kind, matrix in self.neuron_signals
                if (block, kind) == (block_number, signal)
            ),
            None,
        )

    def layer_signal(
        self, layer_ordinal: int, signal: DiagnosticLayerSignal
    ) -> DiagnosticNumericMatrix | None:
        return next(
            (
                matrix
                for layer, kind, matrix in self.layer_signals
                if (layer, kind) == (layer_ordinal, signal)
            ),
            None,
        )


@dataclass(frozen=True, slots=True)
class CodebookOptimizerSnapshot:
    """Read-only optimizer port with an optional decoded first-moment q8 codebook."""

    configuration_sha256: str
    states: tuple[DiagnosticOptimizerParameterSnapshot, ...]
    codebook: DiagnosticNumericSeries | None = None
    optimizer_variant_id: str = "adamw32"
    parameter_generation_id: str = PARAMETER_GENERATION_ID
    snapshot_identity_sha256: str = OPTIMIZER_SNAPSHOT_SHA256

    def first_moment_codebook(self) -> DiagnosticNumericSeries | None:
        return self.codebook

    def parameter_state(self, parameter_index: int) -> DiagnosticOptimizerParameterSnapshot | None:
        present = 0 <= parameter_index < len(self.states)
        return self.states[parameter_index] if present else None


def series(*values: float) -> DiagnosticNumericSeries:
    return DiagnosticNumericSeries(tuple(values))


def matrix(row_count: int, column_count: int, value: float) -> DiagnosticNumericMatrix:
    """One uniform matrix of the given logical extents."""

    return DiagnosticNumericMatrix(
        row_count, column_count, series(*(value,) * (row_count * column_count))
    )


def binary64_bits(value: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", value))[0])


def binary32(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def complete_request(
    loss_identity: LossIdentity = LossIdentity.MEAN_SQUARED_ERROR,
) -> tuple[DiagnosticInspectionRequest, PartialEngineSnapshot, CodebookOptimizerSnapshot]:
    """Re-express the complete asymmetric fixture through the partial ports."""

    fixture = inspection_request(loss_identity)
    engine = fixture.engine_snapshot
    losses = engine.per_sample_losses()
    optimizer = fixture.optimizer_snapshot
    assert optimizer is not None
    plan = plan_parameter_shapes(fixture.configuration.model_configuration)
    partial = PartialEngineSnapshot(
        engine.configuration_sha256,
        tuple(_required(engine.parameter(index)) for index in range(len(plan))),
        tuple(_required(engine.parameter_gradient(index)) for index in range(len(plan))),
        losses,
        tuple(
            (0, signal, _required(engine.neuron_signal(0, signal)))
            for signal in DiagnosticNeuronSignal
        ),
        tuple(
            (layer, signal, _required(engine.layer_signal(layer, signal)))
            for layer in (0, 1)
            for signal in DiagnosticLayerSignal
        ),
    )
    states = tuple(_required(optimizer.parameter_state(index)) for index in range(len(plan)))
    codebook_optimizer = CodebookOptimizerSnapshot(optimizer.configuration_sha256, states)
    return (
        DiagnosticInspectionRequest(fixture.configuration, partial, codebook_optimizer),
        partial,
        codebook_optimizer,
    )


def _required[Value](value: Value | None) -> Value:
    assert value is not None
    return value


def hybrid_configuration(configuration: ConfigurationRecord) -> tuple[ConfigurationRecord, str]:
    """The same authenticated model and workload under the hybrid q8 optimizer variant."""

    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    record = dataclasses.replace(
        configuration,
        optimizer_configuration=dataclasses.replace(
            optimizer, optimizer_variant="hybrid_blockwise_adamw8bit"
        ),
    )
    payload = serialize_configuration(record)
    return record, hashlib.sha256(payload).hexdigest()


def registered_field(field_suffix: str) -> DiagnosticFieldDefinition:
    field_id = f"diagnostics.raw.v1.{field_suffix}"
    return next(field for field in DIAGNOSTIC_FIELDS if field.field_id == field_id)


def formula_request(
    request: DiagnosticInspectionRequest,
    subject: DiagnosticSubjectId,
    field_suffix: str,
    plan: ParameterShapePlan | None = None,
) -> DiagnosticFormulaRequest:
    """Build one formula cell the way ``diagnostics.inspect`` builds it."""

    configuration = request.configuration
    configuration_sha256 = hashlib.sha256(serialize_configuration(configuration)).hexdigest()
    optimizer = request.optimizer_snapshot
    return DiagnosticFormulaRequest(
        configuration,
        configuration_sha256,
        plan_parameter_shapes(configuration.model_configuration) if plan is None else plan,
        snapshot_identity(
            configuration_sha256,
            request.engine_snapshot.snapshot_identity_sha256,
            None if optimizer is None else optimizer.snapshot_identity_sha256,
        ),
        request.engine_snapshot,
        optimizer,
        subject,
        registered_field(field_suffix),
    )


def subject_outcomes(inspection: DiagnosticInspection, canonical_identity: str) -> dict[str, str]:
    """Field suffix -> ``observed`` or the unavailable reason code, for one subject."""

    outcomes: dict[str, str] = {}
    for metric in inspection.metrics:
        if metric.subject_id.canonical_identity != canonical_identity:
            continue
        suffix = metric.field.field_id.rsplit(".", 1)[-1]
        if metric.disposition is DiagnosticEvidenceDisposition.OBSERVED:
            outcomes[suffix] = "observed"
        else:
            assert metric.unavailable_reason is not None
            outcomes[suffix] = metric.unavailable_reason.reason_code
    return outcomes


def subject_numbers(
    inspection: DiagnosticInspection, canonical_identity: str, field_suffix: str
) -> tuple[int, ...]:
    """Exact binary64 bits (or unsigned counts) of one observed cell."""

    for metric in inspection.metrics:
        if (
            metric.subject_id.canonical_identity == canonical_identity
            and metric.field.field_id.rsplit(".", 1)[-1] == field_suffix
        ):
            assert metric.raw_numbers is not None
            return tuple(
                value.count
                if value.numeric_kind.value == "unsigned_count"
                else binary64_bits(value.number)
                for value in metric.raw_numbers.values
            )
    raise AssertionError(f"no {field_suffix} cell for {canonical_identity}")
