"""Original structural reset-double fields and call logging; native doubles own storage/receipts."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    optimizer_reset_prng_semantics_id,
)

ACTION_IDENTITY = "41" * 32
POLICY_IDENTITY = "42" * 32


class _ProgramIdentity(Protocol):
    @property
    def value(self) -> str: ...


class _ResetProgramRequest(Protocol):
    @property
    def program_identity(self) -> _ProgramIdentity: ...


@dataclass(slots=True)
class ResetOperationFields[Transfers, Request]:
    fail_on_upload: int | None = None
    fail_on_program: int | None = None
    alias_on_program: int | None = None
    transfers: Transfers = field(init=False)
    program_requests: list[Request] = field(default_factory=list)
    events: list[str] = field(default_factory=list)


def record_reset_program[Request: _ResetProgramRequest](
    request: Request,
    requests: list[Request],
    events: list[str],
    fail_on_program: int | None,
    failure: Callable[[], Exception],
) -> int:
    events.append(request.program_identity.value)
    requests.append(request)
    call_number = len(requests)
    if call_number == fail_on_program:
        raise failure()
    return call_number


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetRequestSpec:
    """Named inputs for building an authenticated optimizer reset request in tests."""

    configuration_digest: str
    current_parameter_generation_id: str
    parameter_seed_identity: str
    selected_coordinates: tuple[tuple[int, int], ...]
    ledger_payload: bytes
    ledger: NeuronResetGenerationLedger


def build_optimizer_reset_request[Request](
    request_factory: Callable[..., Request],
    spec: OptimizerResetRequestSpec,
) -> Request:
    """Assemble one authenticated optimizer reset request across Python engine test fixtures."""

    return request_factory(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=spec.configuration_digest,
        current_parameter_generation_id=spec.current_parameter_generation_id,
        parameter_seed_identity=spec.parameter_seed_identity,
        selected_coordinates=spec.selected_coordinates,
        neuron_reset_generation_ledger_payload=spec.ledger_payload,
        neuron_reset_generation_ledger_sha256=neuron_reset_generation_ledger_sha256(
            spec.ledger_payload
        ),
        initialization_event_identity_sha256=spec.ledger.initialization_event_identity_sha256,
        action_identity_sha256=ACTION_IDENTITY,
        policy_identity_sha256=POLICY_IDENTITY,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )
