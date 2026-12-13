"""Seeded lineage, authority and request builders for python_triton reset-material oracle tests.

Everything here is test-side authority construction: canonical records, cohort ordinals and the
canonical provider are oracles only and never reach python_triton product code.
"""

import hashlib
from dataclasses import dataclass, replace

from kamerton_canonical.configuration import (
    ParameterShapePlan as CanonicalParameterShapePlan,
)
from kamerton_canonical.configuration import parse_configuration as parse_canonical
from kamerton_canonical.configuration import (
    plan_parameter_shapes as plan_canonical_parameter_shapes,
)
from kamerton_canonical.configuration import validate_configuration as validate_canonical
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import intermediate_update_cohort_ordinal
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OptimizerResetMaterialRequest,
    OptimizerResetSelection,
    OptimizerResetTensorMaterial,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    OrdinaryArtifactReference,
    encode_initialization_record,
    initialization_record,
)

from kamerton_triton.configuration import AdmittedConfiguration, OptimizerVariant
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)

CURRENT_PARAMETER_GENERATION = "17" * 32
FIXTURE_SEED = 0x5EED_0000_0000_0001
# Measured: every oracle refusal of the refusal modules is a CanonicalReferenceError subclass
# (ConfigurationError, InitializationRecordError or OptimizerResetMaterialError).
ORACLE_REFUSALS = CanonicalReferenceError

# (block_number, intermediate_index, neuron_reset_generation)
type Coordinate = tuple[int, int, int]


def _reference(name: str) -> OrdinaryArtifactReference:
    return OrdinaryArtifactReference(
        name=name,
        contract_id="kamerton:tensorpack:1.0",
        media_type="application/vnd.kamerton.tensorpack.v1",
        path=f"inputs/{name}.tensorpack",
        byte_count="16",
        sha256="18" * 32,
    )


def canonical_plan(configuration: AdmittedConfiguration) -> CanonicalParameterShapePlan:
    """Return the independently authenticated canonical parameter plan for one config."""

    payload = configuration.serialize()
    parsed = parse_canonical(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=configuration.configuration_sha256,
    )
    return plan_canonical_parameter_shapes(validate_canonical(parsed).model_configuration)


def lineage_record(
    configuration: AdmittedConfiguration,
    parameter_seed: int,
    *,
    with_initial_optimizer_state: bool = True,
) -> InitializationRecord:
    """Bind one ordinary initialization lineage to the model and an explicit seed."""

    admitted = initialization_configuration(configuration)
    record = validate_canonical(
        parse_canonical(
            admitted.serialize(),
            expected_byte_count=admitted.byte_count,
            expected_sha256=admitted.configuration_sha256,
        )
    )
    return initialization_record(
        configuration=record,
        initialization_input=initialization_input(parameter_seed),
        parameter_tensorpack=_reference("initial_parameters"),
        parameter_generation_id="19" * 32,
        initial_state_tensorpack_or_null=(
            _reference("initial_optimizer_state_tensorpack")
            if with_initial_optimizer_state
            else None
        ),
    )


def authority(
    configuration: AdmittedConfiguration,
    record: InitializationRecord,
) -> OptimizerResetAuthority:
    """Retain exact configuration and lineage bytes in the oracle's authority record."""

    payload = encode_initialization_record(record)
    return OptimizerResetAuthority(
        configuration_payload=configuration.serialize(),
        configuration_byte_count=configuration.byte_count,
        configuration_digest=configuration.configuration_sha256,
        initialization_record_payload=payload,
        initialization_record_byte_count=len(payload),
        initialization_record_digest=hashlib.sha256(payload).hexdigest(),
    )


def selections(
    configuration: AdmittedConfiguration,
    coordinates: tuple[Coordinate, ...],
) -> tuple[OptimizerResetSelection, ...]:
    """Bind coordinates to oracle-derived update-cohort ordinals and explicit generations."""

    plan = canonical_plan(configuration)
    return tuple(
        OptimizerResetSelection(
            block_number=block_number,
            intermediate_index=intermediate_index,
            update_cohort_ordinal=intermediate_update_cohort_ordinal(
                plan, block_number, intermediate_index
            ),
            neuron_reset_generation=generation,
        )
        for block_number, intermediate_index, generation in coordinates
    )


def material_request(
    configuration: AdmittedConfiguration,
    reset_authority: OptimizerResetAuthority,
    record: InitializationRecord,
    chosen: tuple[OptimizerResetSelection, ...],
) -> OptimizerResetMaterialRequest:
    """Build one exact provider request bound to the authority and lineage."""

    return OptimizerResetMaterialRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=configuration.configuration_sha256,
        current_parameter_generation_id=CURRENT_PARAMETER_GENERATION,
        parameter_seed_identity=record.parameter_seed,
        initialization_lineage_identity_sha256=reset_authority.initialization_record_digest,
        selections=chosen,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )


@dataclass(frozen=True, slots=True)
class ProviderFixture:
    """Hold one valid single-block training authority and request for refusal tests."""

    configuration: AdmittedConfiguration
    record: InitializationRecord
    authority: OptimizerResetAuthority
    request: OptimizerResetMaterialRequest


def provider_fixture() -> ProviderFixture:
    """Build the valid baseline that each refusal row forges in exactly one value."""

    configuration = optimizer_configuration(OptimizerVariant.ADAMW32, OptimizerFixtureSettings())
    record = lineage_record(configuration, FIXTURE_SEED)
    reset_authority = authority(configuration, record)
    request = material_request(
        configuration, reset_authority, record, selections(configuration, ((0, 1, 1),))
    )
    return ProviderFixture(configuration, record, reset_authority, request)


def forged_selection(
    block_number: int, intermediate_index: int, cohort: int, generation: int
) -> OptimizerResetSelection:
    """Build one selection with explicitly chosen, possibly inconsistent, values."""

    return OptimizerResetSelection(
        block_number=block_number,
        intermediate_index=intermediate_index,
        update_cohort_ordinal=cohort,
        neuron_reset_generation=generation,
    )


def tampered_request(
    request: OptimizerResetMaterialRequest, **changes: object
) -> OptimizerResetMaterialRequest:
    """Return a copy with exactly the named fields replaced."""

    return replace(request, **changes)  # type: ignore[arg-type]  # negative control: tampering


# contract: the seam decoder's bounded read size; a source may return at most this per read.
_READ_CHUNK_BYTE_COUNT = 1 << 16


def payload(material: OptimizerResetTensorMaterial) -> bytes:
    """Read one bounded source's complete payload through one fresh pass of bounded reads.

    A bounded source may return fewer bytes than requested (the oracle's returns at most one
    64 KiB chunk per read), so the pass reads until end of stream, as the seam decoder does.
    """

    stream = material.little_endian_fp32_source.open_source()
    chunks: list[bytes] = []
    try:
        while chunk := stream.read(_READ_CHUNK_BYTE_COUNT):
            chunks.append(chunk)
    finally:
        stream.close()
    return b"".join(chunks)
