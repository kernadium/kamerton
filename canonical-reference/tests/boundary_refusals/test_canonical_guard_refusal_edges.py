"""Exact-type and identity guards that refuse before any reference computation begins."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest

from kamerton_canonical.configuration import model as model_module
from kamerton_canonical.configuration.errors import ModelConfigurationError
from kamerton_canonical.diagnostics import elementary_envelope
from kamerton_canonical.engine.activation_cache import require_configuration_sha256
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.tolerance import tolerance as optimizer_tolerance
from kamerton_canonical.random_number_generation import stream as stream_module
from kamerton_canonical.random_number_generation.errors import RandomInputError
from kamerton_canonical.runner.artifacts.activation_cache_artifacts import (
    validate_activation_cache_records,
)
from kamerton_canonical.runner.optimizer_composition import neuron_reset_adoption
from kamerton_canonical.runner.optimizer_composition.neuron_reset_event_replay import (
    verify_neuron_reset_event_replay,
)
from kamerton_canonical.runner.protocol.artifact_identity import GenerationIdentity
from kamerton_canonical.runner.protocol.protocol_records import protocol_json_value
from kamerton_canonical.runner.protocol.report_records import ReportContractError

_UPPERCASE_DIGEST = "A" * 64
_FOREIGN: Any = object()
_MAXIMUM_U64 = (1 << 64) - 1


def _replay_with_foreign_request() -> None:
    verify_neuron_reset_event_replay(
        graph_configuration=_FOREIGN,
        optimizer_configuration=_FOREIGN,
        context=_FOREIGN,
        pre_state_request=_FOREIGN,
        expected_result=_FOREIGN,
    )


def _ports_with_foreign_validator() -> object:
    ports = neuron_reset_adoption.NeuronResetAdoptionPorts(
        diagnostics_validator=_FOREIGN, candidate_adopter=_FOREIGN
    )
    return neuron_reset_adoption._validate_neuron_reset_adoption_ports(ports)


@pytest.mark.parametrize(
    ("guard", "error_type", "message"),
    [
        pytest.param(
            lambda: require_configuration_sha256(_UPPERCASE_DIGEST),
            CanonicalReferenceError,
            "configuration_sha256 must be lowercase",
            id="uppercase-configuration-digest",
        ),
        pytest.param(
            lambda: stream_module._require_random_stream(_FOREIGN),
            RandomInputError,
            "registered RandomStream",
            id="foreign-random-stream",
        ),
        pytest.param(
            lambda: model_module._checked_add(_MAXIMUM_U64, 1, role="parameter count"),
            ModelConfigurationError,
            "overflows unsigned 64-bit",
            id="overflowing-unsigned-sum",
        ),
        pytest.param(
            lambda: elementary_envelope._require_sha256(_UPPERCASE_DIGEST, "catalog"),
            CanonicalReferenceError,
            "catalog must be lowercase SHA-256",
            id="uppercase-envelope-digest",
        ),
        pytest.param(
            lambda: protocol_json_value(_FOREIGN),
            ReportContractError,
            "frozen JSON value",
            id="foreign-protocol-json",
        ),
        pytest.param(
            lambda: cast(Any, validate_activation_cache_records)(_FOREIGN, _FOREIGN, ()),
            CanonicalReferenceError,
            "arguments are incomplete or unknown",
            id="activation-cache-without-arguments",
        ),
        pytest.param(
            _replay_with_foreign_request,
            CanonicalReferenceError,
            "pre_state_request must be an exact",
            id="foreign-replay-request",
        ),
        pytest.param(
            lambda: optimizer_tolerance._validate_apply(
                _FOREIGN, _FOREIGN, _FOREIGN, _FOREIGN, _FOREIGN
            ),
            CanonicalReferenceError,
            "optimizer must be an exact validated configuration",
            id="foreign-optimizer-configuration",
        ),
        pytest.param(
            lambda: GenerationIdentity(
                consumed_versions=_FOREIGN,
                generator_id="generator",
                canonical_numerics_id="numerics",
                input_files=(),
            ),
            CanonicalReferenceError,
            "versions must use their exact type",
            id="foreign-generation-versions",
        ),
        pytest.param(
            lambda: neuron_reset_adoption._require_complete_neuron_reset_candidate(_FOREIGN),
            CanonicalReferenceError,
            "candidate must be an exact NeuronResetResult",
            id="foreign-neuron-reset-candidate",
        ),
        pytest.param(
            _ports_with_foreign_validator,
            CanonicalReferenceError,
            "diagnostics_validator must implement",
            id="foreign-diagnostics-validator",
        ),
    ],
)
def test_should_refuse_the_input_when_a_guard_receives_a_foreign_or_malformed_value(
    guard: Callable[[], object], error_type: type[Exception], message: str
) -> None:
    # Given: one guard invoked with a foreign record or a malformed identity value.
    # When: the guard admits its input before any reference computation.
    # Then: the value is refused with the guard's own typed reason.
    with pytest.raises(error_type, match=message):
        guard()
