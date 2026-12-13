"""Checking-only apply artifact, gradient and initial-state joins through native readers."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, cast

from kamerton_canonical.configuration import (
    ModelConfiguration,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import FreezeSelection
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.record_projection import (
    optimizer_update_count,
    require_gradient_generation,
    require_later_optimizer_generation,
)
from kamerton_python_shared.training.state_records import (
    InitialStateFields,
    _FreshStateReader,
    _InitialJoinReader,
    _NamedPayload,
    _ParameterIdentities,
)

type ApplyStateAdmissionReaders[Configuration, Parameters, Payloads, Record, Facts, Gradients] = (
    tuple[
        Callable[
            [ParsedRequest, Configuration, Mapping[str, bytes]],
            InitialStateFields[Parameters, Payloads, Record],
        ],
        Callable[
            [
                ParsedRequest,
                Configuration,
                InitialStateFields[Parameters, Payloads, Record],
                Mapping[str, bytes],
            ],
            NeuronResetEvent | None,
        ],
        Callable[[ParsedRequest, Configuration, Parameters, Facts, dict[str, bytes]], Gradients],
    ]
)


@dataclass(frozen=True, slots=True)
class ApplyInputFields[State, Gradients, Freeze]:
    """Private unsealed apply input values; no nominal dispatch or persisted type identity."""

    payloads: Mapping[str, bytes]
    state: State
    gradients: Gradients
    freeze_selection: Freeze
    update_count: int


@dataclass(frozen=True, slots=True)
class ApplyStateReaders[Parameters, Payloads, Record, Gradients]:
    """Native authentication readers bound to an actual apply request and its admitted bytes."""

    decode: Callable[[], InitialStateFields[Parameters, Payloads, Record]]
    reset_event: Callable[
        [InitialStateFields[Parameters, Payloads, Record]], NeuronResetEvent | None
    ]
    gradients: Callable[[InitialStateFields[Parameters, Payloads, Record]], Gradients]

    @classmethod
    def for_request[Configuration, Facts](
        cls,
        context: tuple[ParsedRequest, Configuration, Facts],
        payloads: dict[str, bytes],
        readers: ApplyStateAdmissionReaders[
            Configuration, Parameters, Payloads, Record, Facts, Gradients
        ],
    ) -> ApplyStateReaders[Parameters, Payloads, Record, Gradients]:
        """Bind actual apply artifact bytes to native state/gradient admission, in order."""

        request, configuration, facts = context
        decode, reset_event, gradients = readers
        return cls(
            lambda: decode(request, configuration, payloads),
            lambda state: reset_event(request, configuration, state, payloads),
            lambda state: gradients(request, configuration, state.parameters, facts, payloads),
        )


class _ApplyModelConfiguration(Protocol):
    @property
    def model_configuration(self) -> ModelConfiguration: ...


class _CapturedGradientParameters[Parameters](Protocol):
    @property
    def parameters(self) -> Parameters: ...


@dataclass(frozen=True, slots=True)
class ApplyArtifactReaders[
    Configuration,
    Parameters: _ParameterIdentities,
    Payloads,
    Record: _NamedPayload,
    Gradients,
]:
    """Bind native file/state/lineage admission, without creating engine-owned outputs."""

    state: ApplyStateReaders[Parameters, Payloads, Record, Gradients]
    initial: tuple[
        _FreshStateReader[Configuration, Record],
        _InitialJoinReader[Parameters, Payloads, Record],
    ]
    invalid: Callable[[str], Exception]
    format_refusal: Callable[[str], Exception]

    @classmethod
    def read_request[Facts](
        cls,
        context: tuple[ParsedRequest, Configuration, Facts],
        artifacts: tuple[
            Path,
            Mapping[str, tuple[str, str]],
            Callable[[RequestArtifactReference, Path, tuple[str, str]], bytes],
        ],
        state_readers: ApplyStateAdmissionReaders[
            Configuration, Parameters, Payloads, Record, Facts, Gradients
        ],
        initial: tuple[
            _FreshStateReader[Configuration, Record],
            _InitialJoinReader[Parameters, Payloads, Record],
        ],
        refusals: tuple[Callable[[str], Exception], Callable[[str], Exception]],
    ) -> ApplyInputFields[
        InitialStateFields[Parameters, Payloads, Record], Gradients, FreezeSelection
    ]:
        """Read supplied artifacts before joining native state, reset and gradient authority."""

        request, configuration, _ = context
        directory, formats, read_artifact = artifacts
        references = {item.name: item for item in request.inputs}
        payloads = read_apply_payloads(request, directory, formats, read_artifact)
        readers = cls(
            ApplyStateReaders.for_request(context, payloads, state_readers), initial, *refusals
        )
        return readers.read(request, configuration, (payloads, references))

    def read(
        self,
        request: ParsedRequest,
        configuration: Configuration,
        artifacts: tuple[dict[str, bytes], Mapping[str, RequestArtifactReference]],
    ) -> ApplyInputFields[
        InitialStateFields[Parameters, Payloads, Record], Gradients, FreezeSelection
    ]:
        """Preserve state/gradient/lineage/freeze order using the authenticated request bytes."""

        payloads, references = artifacts
        state, gradients, event = authenticated_apply_state(self.state, self.invalid)
        count = require_apply_parameter_lineage(
            (request, configuration), state, event, self.initial, self.invalid
        )
        freeze = decode_apply_freeze(
            cast(_ApplyModelConfiguration, state.canonical).model_configuration,
            payloads["freeze_selection"],
            references["freeze_selection"].sha256,
            self.invalid,
            self.format_refusal,
        )
        return ApplyInputFields(MappingProxyType(payloads), state, gradients, freeze, count)


def read_apply_payloads(
    request: ParsedRequest,
    directory: Path,
    formats: Mapping[str, tuple[str, str]],
    read_artifact: Callable[[RequestArtifactReference, Path, tuple[str, str]], bytes],
) -> dict[str, bytes]:
    """Read each supplied member through the native bounded/authenticated file reader."""

    references = {item.name: item for item in request.inputs}
    return {
        name: read_artifact(item, directory, formats[name]) for name, item in references.items()
    }


def authenticated_apply_state[
    Parameters: _ParameterIdentities,
    Payloads,
    Record,
    Gradients,
](
    readers: ApplyStateReaders[Parameters, Payloads, Record, Gradients],
    refusal: Callable[[str], Exception],
) -> tuple[InitialStateFields[Parameters, Payloads, Record], Gradients, NeuronResetEvent | None]:
    """Join initial state, reset history and gradient generation without native execution."""

    state = readers.decode()
    event = readers.reset_event(state)
    gradients = readers.gradients(state)
    parameters = cast(_CapturedGradientParameters[Parameters], gradients).parameters
    require_gradient_generation(
        parameters.parameter_generation_id,
        state.descriptor.parameter_generation_id,
        refusal,
    )
    return replace(state, parameters=parameters), gradients, event


def decode_apply_freeze(
    model: ModelConfiguration,
    payload: bytes,
    sha256: str,
    invalid: Callable[[str], Exception],
    format_refusal: Callable[[str], Exception],
) -> FreezeSelection:
    """Decode the existing wire selection, retaining both original native refusal classes."""

    try:
        return decode_freeze_selection_json(
            model, payload, expected_byte_count=len(payload), expected_sha256=sha256
        )
    except OptimizerError as error:
        raise invalid(str(error)) from error
    except CanonicalReferenceError as error:
        raise format_refusal(str(error)) from error


def require_apply_parameter_lineage[
    Configuration,
    Parameters: _ParameterIdentities,
    Payloads,
    Record: _NamedPayload,
](
    context: tuple[ParsedRequest, Configuration],
    state: InitialStateFields[Parameters, Payloads, Record],
    reset_event: object | None,
    initial_readers: tuple[
        _FreshStateReader[Configuration, Record],
        _InitialJoinReader[Parameters, Payloads, Record],
    ],
    refusal: Callable[[str], Exception],
) -> int:
    """Use the actual update word and authenticated history to select the original lineage join."""

    count = optimizer_update_count(state.records, refusal)
    if count == 0 and reset_event is None:
        request, configuration = context
        require_fresh, require_initial_join = initial_readers
        require_fresh(configuration, state.records, verb="apply-optimizer")
        require_initial_join(request, state, verb="apply-optimizer")
    else:
        require_later_optimizer_generation(
            state.parameters.parameter_generation_id,
            state.parameters.parameter_fingerprint,
            state.initialization.parameter_generation_id,
            refusal,
        )
    return count
