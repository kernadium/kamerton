"""Runtime composition proofs for optimizer-owned provider ports."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Never, cast, final

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor, immutable_float_tensor
from kamerton_canonical.engine import GradientRegistry, initialize_parameters
from kamerton_canonical.engine.registry import ParameterRegistry, parameter_fingerprint
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import NeuronResetRequest
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OptimizerParameterRegistryPort,
    OptimizerRegistryError,
    OptimizerStorageSpec,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.optimizer.update import core as optimizer_module
from kamerton_canonical.optimizer.update.core import OptimizerState, OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.artifacts.artifact_records import optimizer_state_records
from kamerton_canonical.runner.optimizer_composition import optimizer_registry_adapter
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state,
    reset_neurons,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.configuration.configuration_authority_support import (
    authenticated_initialization_input,
    produced_configuration_authority,
    produced_initialization_record_authority,
    produced_optimizer_reset_authority,
)
from tests.configuration.optimizer_configuration_support import (
    adamw32_optimizer_configuration,
)
from tests.neuron_reset.reset_configuration_support import reset_configuration_record


def _graph_configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=2,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _state_bytes(configuration: ModelConfiguration, state: OptimizerState) -> bytes:
    return encode_tensorpack(optimizer_state_records(configuration, state))


def _registry_bytes(registry: Mapping[str, FloatTensor]) -> tuple[tuple[str, bytes], ...]:
    return tuple((name, tensor.tobytes(order="C")) for name, tensor in registry.items())


@final
@dataclass
class _RecordingParameterRegistryPort:
    delegate: OptimizerParameterRegistryPort
    calls: list[str] = field(default_factory=list)

    def specifications(
        self, registry: Mapping[str, FloatTensor]
    ) -> tuple[OptimizerStorageSpec, ...]:
        self.calls.append("specifications")
        return self.delegate.specifications(registry)

    def fingerprint(self, registry: Mapping[str, FloatTensor]) -> str:
        self.calls.append("fingerprint")
        return self.delegate.fingerprint(registry)

    def generation_id(self, registry: Mapping[str, FloatTensor], fingerprint: str) -> str:
        return self.delegate.generation_id(registry, fingerprint)

    def bind_generation(
        self, registry: Mapping[str, FloatTensor], generation_id: str, fingerprint: str
    ) -> Mapping[str, FloatTensor]:
        return self.delegate.bind_generation(registry, generation_id, fingerprint)


@final
class _PoisonParameterRegistryPort:
    def _raise(self) -> Never:
        raise RuntimeError("poison canonical composition")

    def specifications(
        self, registry: Mapping[str, FloatTensor]
    ) -> tuple[OptimizerStorageSpec, ...]:
        del registry
        self._raise()

    def fingerprint(self, registry: Mapping[str, FloatTensor]) -> str:
        del registry
        self._raise()

    def generation_id(self, registry: Mapping[str, FloatTensor], fingerprint: str) -> str:
        del registry, fingerprint
        self._raise()

    def bind_generation(
        self, registry: Mapping[str, FloatTensor], generation_id: str, fingerprint: str
    ) -> Mapping[str, FloatTensor]:
        del registry, generation_id, fingerprint
        self._raise()


class WhenTheOptimizerRegistryPortIsRecomposed:
    def should_preserve_candidate_and_artifact_bytes_when_an_adapter_is_injected(self) -> None:
        # Given: identical canonical parameters, gradients, and a recording port adapter
        graph_configuration = _graph_configuration()
        optimizer_configuration = adamw32_optimizer_configuration()
        parameters = initialize_parameters(
            graph_configuration, authenticated_initialization_input()
        )
        gradients = {
            name: np.full(tensor.shape, np.float32(0.125), dtype=np.float32)
            for name, tensor in parameters.items()
        }
        canonical_port = canonical_optimizer_parameter_registry_port()
        parameter_plan = plan_parameter_shapes(graph_configuration)
        baseline_state = optimizer_module.create_state(
            parameter_plan=parameter_plan,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameters,
            parameter_registry_port=canonical_port,
        )
        baseline_result = optimizer_module.apply_step(
            parameter_plan=parameter_plan,
            optimizer_configuration=optimizer_configuration,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=GradientRegistry(
                    entries=gradients,
                    source_parameter_generation_id=baseline_state.parameter_generation_id,
                ),
                optimizer_state=baseline_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            parameter_registry_port=canonical_port,
        )
        recording_port = _RecordingParameterRegistryPort(canonical_port)

        # When: the provider-neutral core receives the recording port explicitly
        observed_state = optimizer_module.create_state(
            parameter_plan=parameter_plan,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameters,
            parameter_registry_port=recording_port,
        )
        observed_result = optimizer_module.apply_step(
            parameter_plan=parameter_plan,
            optimizer_configuration=optimizer_configuration,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=GradientRegistry(
                    entries=gradients,
                    source_parameter_generation_id=observed_state.parameter_generation_id,
                ),
                optimizer_state=observed_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            parameter_registry_port=recording_port,
        )

        # Then: composition is exercised and all published candidate bytes stay identical
        assert {"fingerprint", "specifications"} <= set(recording_port.calls)
        assert _registry_bytes(observed_result.parameter_registry) == _registry_bytes(
            baseline_result.parameter_registry
        )
        assert observed_result.optimizer_state.parameter_generation_id == (
            baseline_result.optimizer_state.parameter_generation_id
        )
        assert _state_bytes(graph_configuration, observed_state) == _state_bytes(
            graph_configuration, baseline_state
        )
        assert _state_bytes(graph_configuration, observed_result.optimizer_state) == _state_bytes(
            graph_configuration, baseline_result.optimizer_state
        )

    def should_recompose_runner_transactions_without_coupling_artifact_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: valid immutable candidates assembled before poisoning the composition root
        graph = _graph_configuration()
        configuration = adamw32_optimizer_configuration()
        initialization_input = authenticated_initialization_input()
        parameters = initialize_parameters(graph, initialization_input)
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=configuration,
            parameter_registry=parameters,
        )
        configuration_record = reset_configuration_record(
            graph, configuration, configuration_id="optimizer_composition"
        )
        _, _, configuration_digest = produced_configuration_authority(configuration_record)
        _, _, initialization_digest = produced_initialization_record_authority(configuration_record)
        ledger = create_neuron_reset_generation_ledger_root(initialization_digest)
        ledger_payload = encode_neuron_reset_generation_ledger(plan_parameter_shapes(graph), ledger)
        request = NeuronResetRequest(
            configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
            configuration_digest=configuration_digest,
            current_parameter_generation_id=state.parameter_generation_id,
            parameter_seed_identity=f"0x{initialization_input.parameter_seed:016x}",
            selected_coordinates=((0, 0),),
            neuron_reset_generation_ledger_payload=ledger_payload,
            neuron_reset_generation_ledger_sha256=(
                neuron_reset_generation_ledger_sha256(ledger_payload)
            ),
            initialization_event_identity_sha256=initialization_digest,
            action_identity_sha256="02" * 32,
            policy_identity_sha256=None,
            prng_semantics_id=optimizer_reset_prng_semantics_id(),
        )
        poison: OptimizerParameterRegistryPort = _PoisonParameterRegistryPort()
        monkeypatch.setattr(
            optimizer_registry_adapter,
            "_CANONICAL_OPTIMIZER_PARAMETER_REGISTRY",
            poison,
        )

        # When: storage serialization and a runner transaction execute after port replacement
        artifact_bytes = _state_bytes(graph, state)
        # Then: storage remains provider-neutral while runner composition resolves the poison
        assert artifact_bytes
        with pytest.raises(RuntimeError, match="poison canonical composition"):
            reset_neurons(
                authority=produced_optimizer_reset_authority(configuration_record),
                current=(parameters, state),
                request=request,
            )


@pytest.mark.parametrize(
    ("failure", "reason"),
    (
        ("identity", "lowercase SHA-256"),
        ("entries", "must be a mapping"),
        ("name", "named NumPy tensors"),
        ("tensor", "named NumPy tensors"),
        ("dtype", "dtype float32"),
        ("nonfinite", "only finite values"),
        ("fingerprint", "does not match authenticated bytes"),
    ),
    ids=("identity", "entries", "name", "tensor", "dtype", "nonfinite", "fingerprint"),
)
def test_should_refuse_parameter_adoption_when_independent_inputs_are_invalid(
    failure: str,
    reason: str,
) -> None:
    # Given: actual source storage and an independently supplied generation/content pair
    tensor = np.asarray([1.0], dtype=np.float32)
    entries: object = {"weight": tensor}
    fingerprint = parameter_fingerprint({"weight": tensor})
    generation = "1" * 64
    if failure == "identity":
        generation = "G" * 64
    elif failure == "entries":
        entries = []
    elif failure == "name":
        entries = {0: tensor}
    elif failure == "tensor":
        entries = {"weight": [1.0]}
    elif failure == "dtype":
        entries = {"weight": tensor.astype(np.float64)}
    elif failure == "nonfinite":
        entries = {"weight": np.asarray([np.inf], dtype=np.float32)}
    elif failure == "fingerprint":
        fingerprint = "0" * 64
    before = tensor.tobytes()
    # When: native checkpoint adoption authenticates the malformed input
    # Then: its specific refusal is retained without changing borrowed source bytes
    with pytest.raises(CanonicalReferenceError, match=reason):
        ParameterRegistry(
            entries=cast(Mapping[str, FloatTensor], entries),
            parameter_generation_id=generation,
            parameter_fingerprint_sha256=fingerprint,
        )
    assert tensor.tobytes() == before


@pytest.mark.parametrize(
    ("failure", "reason"),
    (
        ("identity", "lowercase SHA-256"),
        ("entries", "must be a mapping"),
        ("name", "names must be strings"),
    ),
    ids=("identity", "entries", "name"),
)
def test_should_refuse_gradient_adoption_when_source_authority_is_invalid(
    failure: str,
    reason: str,
) -> None:
    # Given: borrowed gradient storage with a malformed identity, mapping or name
    tensor = np.asarray([1.0], dtype=np.float32)
    entries: object = [] if failure == "entries" else {0 if failure == "name" else "weight": tensor}
    generation = "G" * 64 if failure == "identity" else "1" * 64
    before = tensor.tobytes()
    # When: gradient adoption validates its independent source-generation authority
    # Then: no registry is returned and its source bytes remain unchanged
    with pytest.raises(CanonicalReferenceError, match=reason):
        GradientRegistry(
            entries=cast(Mapping[str, FloatTensor], entries),
            source_parameter_generation_id=generation,
        )
    assert tensor.tobytes() == before


@pytest.mark.parametrize(
    ("failure", "reason"),
    (
        ("identity", "lowercase SHA-256"),
        ("mapping", "immutable mapping"),
        ("writable", "immutable tensor bytes"),
        ("borrowed_readonly", "immutable tensor bytes"),
    ),
    ids=("identity", "mapping", "writable", "borrowed_readonly"),
)
def test_should_translate_binding_refusal_when_snapshot_authority_is_invalid(
    failure: str,
    reason: str,
) -> None:
    # Given: an actual bytes-backed snapshot and its independently measured content identity
    port = canonical_optimizer_parameter_registry_port()
    tensor = np.asarray([1.0], dtype=np.float32)
    immutable = MappingProxyType({"weight": immutable_float_tensor(tensor)})
    fingerprint = port.fingerprint(immutable)
    admitted = port.bind_generation(immutable, "1" * 64, fingerprint)
    assert port.generation_id(admitted, fingerprint) == "1" * 64
    registry: Mapping[str, FloatTensor] = immutable
    generation = "1" * 64
    if failure == "identity":
        generation = "G" * 64
    elif failure == "mapping":
        registry = dict(immutable)
    else:
        borrowed = tensor.view()
        if failure == "borrowed_readonly":
            borrowed.flags.writeable = False
        registry = MappingProxyType({"weight": borrowed})
    before = tensor.tobytes()
    # When: the adapter receives mutable storage or an invalid generation to bind
    # Then: engine refusal is translated into the optimizer boundary error without mutation
    with pytest.raises(OptimizerRegistryError, match=reason) as observed:
        port.bind_generation(registry, generation, fingerprint)
    assert isinstance(observed.value.__cause__, CanonicalReferenceError)
    assert tensor.tobytes() == before


@pytest.mark.parametrize("bound", (False, True), ids=("raw", "native_bound"))
def test_should_refuse_generation_authentication_when_independent_fingerprint_differs(
    bound: bool,
) -> None:
    # Given: unchanged raw/native storage and a mismatched independently supplied fingerprint
    port = canonical_optimizer_parameter_registry_port()
    entries = {"weight": np.asarray([1.0], dtype=np.float32)}
    registry = (
        ParameterRegistry(
            entries=entries,
            parameter_generation_id="1" * 64,
            parameter_fingerprint_sha256=port.fingerprint(entries),
        )
        if bound
        else entries
    )
    before = _registry_bytes(registry)
    # When: the adapter authenticates generation against the wrong content authority
    # Then: raw source-change/native binding refusals retain optimizer ownership and exact bytes
    reason = "does not match authenticated bytes" if bound else "changed during authentication"
    with pytest.raises(OptimizerRegistryError, match=reason) as observed:
        port.generation_id(registry, "0" * 64)
    assert isinstance(observed.value.__cause__, CanonicalReferenceError)
    assert _registry_bytes(registry) == before
