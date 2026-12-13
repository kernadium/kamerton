"""Authenticate reset coordinates, generation ledger and continuity authorities."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.persistence_types import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    _RESET_CONFIGURATION_IDENTITY,
    OptimizerResetCoordinate,
    OptimizerResetSelection,
)
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.configuration.errors import ConfigurationError


from kamerton_mojo.optimizer.reset.reset_authority_types import (
    OptimizerResetRequest,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _checked_add,
    _checked_multiply,
)
from kamerton_mojo.cryptography import (
    _bytes_equal,
    _digest_matches,
    _is_lowercase_sha256,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.optimizer.reset.reset_contract_values import (
    _MAXIMUM_NEURON_RESET_GENERATION,
    _MAXIMUM_MEMBER_BYTE_COUNT,
)
from kamerton_mojo.optimizer.reset.reset_identity import (
    _parameter_seed_identity,
)
from kamerton_mojo.optimizer.reset.reset_internal_types import (
    _AdvancedLedger,
)


def _validate_reset_semantics(
    versions: RecordConsumedVersions, prng_semantics_id: String
) raises OptimizerStateError:
    try:
        versions.require_exact(versions.neuron_reset())
        if versions.spec_identity("neuron_reset_prng") != prng_semantics_id:
            raise ConfigurationError.semantic
    except _:
        raise OptimizerStateError.invalid_reset_authority


def _coordinate_before(
    left: OptimizerResetCoordinate, right: OptimizerResetCoordinate
) -> Bool:
    return left.block_number() < right.block_number() or (
        left.block_number() == right.block_number()
        and left.intermediate_index() < right.intermediate_index()
    )


def _same_coordinate(
    left: OptimizerResetCoordinate, right: OptimizerResetCoordinate
) -> Bool:
    return (
        left.block_number() == right.block_number()
        and left.intermediate_index() == right.intermediate_index()
    )


def _ledger_coordinate(
    entry: NeuronResetGenerationEntry,
) -> OptimizerResetCoordinate:
    return OptimizerResetCoordinate(
        _block_number=entry.block_number(),
        _intermediate_index=entry.intermediate_index(),
    )


def _intermediate_cohort_ordinal(
    model: ModelConfiguration, coordinate: OptimizerResetCoordinate
) raises OptimizerStateError -> UInt64:
    var model_width = UInt64(model.model_width())
    var one_block = _checked_add(
        model_width, UInt64(model.intermediate_width())
    )
    return _checked_add(
        _checked_add(
            _checked_multiply(UInt64(2), model_width),
            _checked_multiply(coordinate.block_number(), one_block),
        ),
        coordinate.intermediate_index(),
    )


def _authenticate_coordinates(
    model: ModelConfiguration, request: OptimizerResetRequest
) raises OptimizerStateError:
    var count = request.selected_coordinate_count()
    if count == 0 or count > UInt64(Int.MAX):
        raise OptimizerStateError.invalid_reset_selection
    if count > (_MAXIMUM_MEMBER_BYTE_COUNT - UInt64(1024)) // UInt64(384):
        raise OptimizerStateError.payload_extent_out_of_bounds
    var prior = OptimizerResetCoordinate(_block_number=0, _intermediate_index=0)
    for index in range(Int(count)):
        var coordinate = request.selected_coordinate_at(UInt64(index))
        if (
            coordinate.block_number() >= UInt64(model.block_count())
            or coordinate.intermediate_index()
            >= UInt64(model.intermediate_width())
            or index != 0
            and not _coordinate_before(prior, coordinate)
        ):
            raise OptimizerStateError.invalid_reset_selection
        prior = coordinate


def _advance_ledger(
    model: ModelConfiguration,
    current: NeuronResetGenerationLedger,
    request: OptimizerResetRequest,
) raises OptimizerStateError -> _AdvancedLedger:
    _authenticate_coordinates(model, request)
    var entries = List[NeuronResetGenerationEntry]()
    var selections = List[OptimizerResetSelection](
        capacity=Int(request.selected_coordinate_count())
    )
    var prior_index = UInt64(0)
    for coordinate_index in range(Int(request.selected_coordinate_count())):
        var coordinate = request.selected_coordinate_at(
            UInt64(coordinate_index)
        )
        while prior_index < current.entry_count():
            var prior_entry = current.entry_at(prior_index)
            var prior_coordinate = _ledger_coordinate(prior_entry)
            if not _coordinate_before(prior_coordinate, coordinate):
                break
            entries.append(prior_entry)
            prior_index += 1
        var generation = UInt32(1)
        if prior_index < current.entry_count():
            var prior_entry = current.entry_at(prior_index)
            if _same_coordinate(_ledger_coordinate(prior_entry), coordinate):
                if (
                    prior_entry.neuron_reset_generation()
                    >= _MAXIMUM_NEURON_RESET_GENERATION
                ):
                    raise OptimizerStateError.reset_generation_exhausted
                generation = prior_entry.neuron_reset_generation() + UInt32(1)
                prior_index += 1
        entries.append(
            NeuronResetGenerationEntry(
                _block_number=coordinate.block_number(),
                _intermediate_index=coordinate.intermediate_index(),
                _neuron_reset_generation=generation,
            )
        )
        selections.append(
            OptimizerResetSelection(
                _coordinate=coordinate,
                _update_cohort_ordinal=_intermediate_cohort_ordinal(
                    model, coordinate
                ),
                _neuron_reset_generation=generation,
            )
        )
    while prior_index < current.entry_count():
        entries.append(current.entry_at(prior_index))
        prior_index += 1
    var ledger = NeuronResetGenerationLedger(
        current.initialization_event_identity_sha256(), entries^
    )
    return _AdvancedLedger(ledger^, selections^)


def _authenticate_continuity_authorities(
    model: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
    expected_configuration_sha256: String,
    current_parameter_generation_id: String,
    current_optimizer_variant_identifier: String,
    current_initialization_event_identity_sha256: String,
    current_ledger: NeuronResetGenerationLedger,
    current_ledger_payload: List[UInt8],
    current_ledger_sha256: String,
    request: OptimizerResetRequest,
) raises OptimizerStateError:
    var authorities = request.authorities()
    _validate_reset_semantics(
        authorities.record_versions(), authorities.prng_semantics_id()
    )
    if (
        authorities.configuration_identity() != _RESET_CONFIGURATION_IDENTITY
        or not _is_lowercase_sha256(expected_configuration_sha256)
        or not _is_lowercase_sha256(authorities.configuration_sha256())
        or not _digest_matches(
            expected_configuration_sha256,
            authorities.configuration_sha256(),
        )
        or not _is_lowercase_sha256(
            authorities.current_parameter_generation_id()
        )
        or not _is_lowercase_sha256(authorities.generation_ledger_sha256())
        or not _is_lowercase_sha256(
            authorities.initialization_event_identity_sha256()
        )
        or not _is_lowercase_sha256(authorities.action_identity_sha256())
        or authorities.has_policy_identity()
        and not _is_lowercase_sha256(authorities.policy_identity_sha256())
        or authorities.parameter_seed_identity()
        != _parameter_seed_identity(initialization_input.parameter_seed())
    ):
        raise OptimizerStateError.invalid_reset_authority
    if (
        not _digest_matches(
            current_parameter_generation_id,
            authorities.current_parameter_generation_id(),
        )
        or current_optimizer_variant_identifier == "unknown_optimizer_variant"
        or not _digest_matches(
            current_initialization_event_identity_sha256,
            authorities.initialization_event_identity_sha256(),
        )
        or not _digest_matches(
            current_ledger.initialization_event_identity_sha256(),
            current_initialization_event_identity_sha256,
        )
        or not _is_lowercase_sha256(current_ledger_sha256)
    ):
        raise OptimizerStateError.invalid_reset_authority
    var supplied_ledger = request.generation_ledger_payload()
    if (
        UInt64(len(supplied_ledger)) == 0
        or UInt64(len(supplied_ledger)) > _MAXIMUM_MEMBER_BYTE_COUNT
        or UInt64(len(current_ledger_payload)) == 0
        or UInt64(len(current_ledger_payload)) > _MAXIMUM_MEMBER_BYTE_COUNT
        or not _digest_matches(
            _hash(supplied_ledger), authorities.generation_ledger_sha256()
        )
        or not _digest_matches(
            _hash(current_ledger_payload), current_ledger_sha256
        )
        or not _digest_matches(
            current_ledger_sha256, authorities.generation_ledger_sha256()
        )
        or not _bytes_equal(supplied_ledger, current_ledger_payload)
    ):
        raise OptimizerStateError.invalid_reset_authority
    var canonical_ledger = _encode_neuron_reset_ledger(model, current_ledger)
    if not _bytes_equal(current_ledger_payload, canonical_ledger):
        raise OptimizerStateError.invalid_reset_authority
