"""Completed reset cohort, ledger, and event snapshot adapters."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    ModelConfiguration,
)
from kamerton_mojo.cryptography.sha256 import (
    _sha256_hex,
)
from kamerton_mojo.diagnostics import (
    CompletedResetCohortSnapshot,
    CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot,
    CompletedResetLedgerEntrySnapshot,
    CompletedResetLedgerSnapshot,
)
from kamerton_mojo.optimizer import (
    OptimizerMomentKind,
    OptimizerResetEvent,
    OptimizerStateAndLedger,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_ledger,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from tests.optimizer.reset.optimizer_reset_action_support import (
    _CpuResetOutcome,
)
from tests.diagnostic.diagnostic_reset_parameter_support import (
    _binary_payload,
)


def _cohort_payloads_before(
    current: OptimizerStateAndLedger,
) raises -> CompletedResetCohortSnapshot:
    var first = List[UInt32](capacity=Int(current.cohort_count()))
    var second = List[UInt32](capacity=Int(current.cohort_count()))
    for ordinal in range(Int(current.cohort_count())):
        try:
            first.append(
                current.cohort_product_bits_at(
                    OptimizerMomentKind.first, UInt64(ordinal)
                )
            )
            second.append(
                current.cohort_product_bits_at(
                    OptimizerMomentKind.second, UInt64(ordinal)
                )
            )
        except error:
            raise Error(
                "unexpected_completed_cohort_refusal:" + error.identifier()
            )
    var first_payload = _binary_payload(first)
    var second_payload = _binary_payload(second)
    return CompletedResetCohortSnapshot(
        first_payload^, second_payload^, current.update_count()
    )


def _cohort_payloads_after(
    outcome: _CpuResetOutcome, fault: UInt8
) raises -> CompletedResetCohortSnapshot:
    ref step = outcome.state_and_ledger
    var first = List[UInt32](capacity=Int(step.cohort_count()))
    var second = List[UInt32](capacity=Int(step.cohort_count()))
    for ordinal in range(Int(step.cohort_count())):
        try:
            first.append(
                step.cohort_product_bits_at(
                    OptimizerMomentKind.first, UInt64(ordinal)
                )
            )
            second.append(
                step.cohort_product_bits_at(
                    OptimizerMomentKind.second, UInt64(ordinal)
                )
            )
        except error:
            raise Error(
                "unexpected_completed_candidate_cohort_refusal:"
                + error.identifier()
            )
    if fault == 4:
        first[5] = UInt32(0x3F000000)
    var first_payload = _binary_payload(first)
    var second_payload = _binary_payload(second)
    return CompletedResetCohortSnapshot(
        first_payload^, second_payload^, step.update_count()
    )


def _before_ledger(
    model: ModelConfiguration, current: OptimizerStateAndLedger
) raises -> CompletedResetLedgerSnapshot:
    var entries = List[CompletedResetLedgerEntrySnapshot](
        capacity=Int(current.ledger_entry_count())
    )
    for index in range(Int(current.ledger_entry_count())):
        try:
            var entry = current.ledger_entry_at(UInt64(index))
            entries.append(
                CompletedResetLedgerEntrySnapshot(
                    _block_number=Int32(entry.block_number()),
                    _intermediate_index=Int32(entry.intermediate_index()),
                    _reset_generation=entry.neuron_reset_generation(),
                )
            )
        except error:
            raise Error(
                "unexpected_completed_ledger_refusal:" + error.identifier()
            )
    var payload: List[UInt8]
    var digest: String
    try:
        payload = _encode_ledger(model, current)
        digest = _hash(payload)
    except error:
        raise Error(
            "unexpected_completed_ledger_payload_refusal:" + error.identifier()
        )
    return CompletedResetLedgerSnapshot(
        current.initialization_event_identity_sha256(),
        entries,
        payload,
        digest,
    )


def _after_ledger(
    outcome: _CpuResetOutcome,
) raises -> CompletedResetLedgerSnapshot:
    ref step = outcome.state_and_ledger
    var entries = List[CompletedResetLedgerEntrySnapshot](
        capacity=Int(step.ledger_entry_count())
    )
    for index in range(Int(step.ledger_entry_count())):
        try:
            var entry = step.ledger_entry_at(UInt64(index))
            entries.append(
                CompletedResetLedgerEntrySnapshot(
                    _block_number=Int32(entry.block_number()),
                    _intermediate_index=Int32(entry.intermediate_index()),
                    _reset_generation=entry.neuron_reset_generation(),
                )
            )
        except error:
            raise Error(
                "unexpected_completed_candidate_ledger_refusal:"
                + error.identifier()
            )
    ref artifacts = outcome.evidence.reset_artifacts()
    return CompletedResetLedgerSnapshot(
        step.initialization_event_identity_sha256(),
        entries,
        artifacts.generation_ledger_payload(),
        artifacts.generation_ledger_sha256(),
    )


def _after_event(
    outcome: _CpuResetOutcome, fault: UInt8
) raises -> CompletedResetEventSnapshot:
    ref artifacts = outcome.evidence.reset_artifacts()
    var event: OptimizerResetEvent
    try:
        event = artifacts.event()
    except error:
        raise Error(
            "unexpected_completed_event_capture_refusal:" + error.identifier()
        )
    var slices = List[CompletedResetEventSliceSnapshot](
        capacity=Int(event.selected_slice_count())
    )
    for index in range(Int(event.selected_slice_count())):
        try:
            var source = event.selected_slice_at(UInt64(index))
            var selection = source.selection()
            var coordinate = selection.coordinate()
            slices.append(
                CompletedResetEventSliceSnapshot(
                    _block_number=Int32(coordinate.block_number()),
                    _intermediate_index=Int32(coordinate.intermediate_index()),
                    _update_cohort_ordinal=selection.update_cohort_ordinal(),
                    _reset_generation=selection.neuron_reset_generation(),
                    _up_projection_row_sha256=source.up_projection_row_sha256(),
                    _gate_projection_row_sha256=source.gate_projection_row_sha256(),
                    _down_projection_column_sha256=source.down_projection_column_sha256(),
                )
            )
        except error:
            raise Error(
                "unexpected_completed_event_refusal:" + error.identifier()
            )
    var action = event.action_identity_sha256()
    var payload = artifacts.event_payload()
    var digest = artifacts.event_sha256()
    if fault == 1:
        action = (
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
        )
        payload = [UInt8(1)]
        try:
            digest = _sha256_hex(payload)
        except _:
            raise Error("unexpected_completed_event_hash_refusal")
    return CompletedResetEventSnapshot(
        action,
        event.initialization_event_identity_sha256(),
        event.policy_identity_sha256(),
        event.parameter_seed(),
        event.optimizer_variant().identifier(),
        slices,
        event.pre_parameter_generation_id(),
        event.post_parameter_generation_id(),
        event.pre_generation_ledger_sha256(),
        event.post_generation_ledger_sha256(),
        payload,
        digest,
    )
