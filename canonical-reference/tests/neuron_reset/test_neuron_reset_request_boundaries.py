"""Complete native request snapshots and authenticated opaque seed identities."""

from dataclasses import replace
from typing import cast

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset import neuron_reset
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    OptimizerNeuronResetPorts,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerParameterRegistryPort,
    OptimizerResetMaterialError,
    OptimizerResetMaterialProviderPort,
)
from kamerton_canonical.runner.optimizer_composition import optimizer_composition
from tests.neuron_reset.test_optimizer_neuron_reset_edges import _valid_inputs


def test_should_refuse_partial_native_requests_when_composition_or_core_snapshots_them() -> None:
    # Given: a real request whose frozen field has been illicitly removed after construction.
    *_, request = _valid_inputs()
    malformed = replace(request)
    object.__delattr__(malformed, "configuration_digest")
    # When: both composition and core snapshot the malformed native record.
    # Then: refusal precedes reading the incomplete request's authority.
    with pytest.raises(OptimizerResetMaterialError, match="complete NeuronResetRequest"):
        optimizer_composition._snapshot_neuron_reset_request(malformed)
    with pytest.raises(CanonicalReferenceError, match="complete NeuronResetRequest"):
        neuron_reset._snapshot_neuron_reset_request(malformed)


def test_should_refuse_invalid_provider_records_when_native_ports_are_snapshotted() -> None:
    # Given: an exact native ports record with neither declared provider implementation.
    # Negative control: casts permit testing runtime refusal, not constructing provider authority.
    ports = OptimizerNeuronResetPorts(
        parameter_registry_port=cast(OptimizerParameterRegistryPort, object()),
        reset_material_provider=cast(OptimizerResetMaterialProviderPort, object()),
    )
    # When: native ports are snapshotted before any provider invocation.
    # Then: the wrong provider type and subsequently deleted field are separately refused.
    with pytest.raises(CanonicalReferenceError, match="parameter_registry_port"):
        neuron_reset._snapshot_neuron_reset_ports(ports)
    object.__delattr__(ports, "reset_material_provider")
    # Complete-record validation precedes structural use of either provider.
    with pytest.raises(CanonicalReferenceError, match="ports must be complete"):
        neuron_reset._snapshot_neuron_reset_ports(ports)


@pytest.mark.parametrize(
    "field,value,message",
    [
        pytest.param("parameter_seed_identity", "", "nonempty opaque identity", id="empty-seed"),
        pytest.param("prng_semantics_id", True, "PRNG semantics mismatch", id="boolean-semantics"),
        pytest.param("prng_semantics_id", "0" * 64, "PRNG semantics mismatch", id="foreign-prng"),
    ],
)
def test_should_authenticate_seed_and_prng_domains_when_request_authority_is_checked(
    field: str, value: object, message: str
) -> None:
    # Given: a complete authenticated request with one corrupted seed or PRNG member.
    *_, request = _valid_inputs()
    malformed = replace(request)
    object.__setattr__(malformed, field, value)
    # When: the request's external authority is authenticated.
    # Then: syntactically valid hashes and integer-like booleans cannot bypass exact domains.
    with pytest.raises(CanonicalReferenceError, match=message):
        neuron_reset._authenticate_external_authorities(malformed)


def test_should_refuse_foreign_requests_when_the_runner_composes_a_reset() -> None:
    # Given: an unrelated object instead of an exact native request.
    # Negative control: static type coercion must not confer the closed record identity.
    # When: the runner snapshots the supplied value before composing reset authority.
    # Then: foreign identity is refused without accessing record fields.
    with pytest.raises(OptimizerResetMaterialError, match="exact NeuronResetRequest"):
        optimizer_composition._snapshot_neuron_reset_request(cast(NeuronResetRequest, object()))
