"""Fresh-snapshot refusals for optimizer configurations and operation composites."""

from copy import replace
from typing import Any, cast

import pytest

from kamerton_canonical.configuration import (
    OptimizerConfiguration,
    OptimizerConfigurationError,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import FreezeSelection, frozen_cohort_ordinals
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
    OptimizerNeuronResetPorts,
    reset_neurons,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerError,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    optimizer_state_artifact_sha256,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateBindings,
    dump_state,
    load_state,
)
from kamerton_canonical.optimizer.update.core import (
    OptimizerState,
    OptimizerStepRequest,
    UpdateCohortAgeState,
    apply_step,
    validate_authenticated_optimizer_state,
)
from kamerton_canonical.runner.optimizer_composition import neuron_reset_event_replay
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import create_state
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    dumped,
    graph,
    optimizer,
    parameters,
)


def _incomplete[Record](record_type: type[Record]) -> Record:
    return object.__new__(record_type)


class _NeverResetMaterialProvider:
    def materialize_reset_material(
        self, _request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        raise AssertionError("reset provider must not be called")


class _ExtendedOptimizerConfiguration(OptimizerConfiguration):  # type: ignore[misc]  # negative control: runtime closed-record refusal probe
    hidden_configuration = True


def _extended_optimizer_configuration(
    value: OptimizerConfiguration,
) -> OptimizerConfiguration:
    return _ExtendedOptimizerConfiguration(
        optimizer_variant=value.optimizer_variant,
        learning_rate=value.learning_rate,
        beta_one=value.beta_one,
        beta_two=value.beta_two,
        optimizer_epsilon=value.optimizer_epsilon,
        weight_decay=value.weight_decay,
        variant_payload=value.variant_payload,
    )


class WhenAnExactOptimizerConfigurationWasHostilelyMutated:
    def should_refuse_unknown_and_extended_configuration_identities(self) -> None:
        # Given: one unknown tag and one subclass carrying hidden configuration authority
        configuration = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")

        # When: either identity reaches construction or optimizer state creation
        # Then: the exact closed configuration boundary refuses it
        with pytest.raises(OptimizerConfigurationError, match="outside OPT-STATE-001"):
            replace(optimizer_configuration, optimizer_variant=cast(OptimizerVariant, "unknown"))
        with pytest.raises(OptimizerError, match="must be validated"):
            create_state(
                graph_configuration=configuration,
                optimizer_configuration=_extended_optimizer_configuration(optimizer_configuration),
                parameter_registry=parameters(configuration),
            )

    @pytest.mark.parametrize(
        "operation", ("create", "dump", "load"), ids=("create", "dump", "load")
    )
    def should_revalidate_a_fresh_snapshot_before_any_operation(self, operation: str) -> None:
        # Given: valid operation material whose exact configuration is later changed to NaN
        configuration, optimizer_configuration, registry, candidate, payloads = dumped("adamw32")
        object.__setattr__(optimizer_configuration, "learning_rate", float("nan"))

        # When: create, dump, or load admits the current configuration value
        # Then: configuration-owned construction laws refuse before output or arithmetic
        with pytest.raises(OptimizerConfigurationError, match="learning_rate"):
            if operation == "create":
                create_state(
                    graph_configuration=configuration,
                    optimizer_configuration=optimizer_configuration,
                    parameter_registry=registry,
                )
            elif operation == "dump":
                dump_state(
                    bindings=bindings(configuration, optimizer_configuration, registry),
                    candidate=candidate,
                )
            else:
                load_state(
                    bindings=bindings(configuration, optimizer_configuration, registry),
                    payloads=payloads,
                    descriptor_byte_count=len(payloads.descriptor_bytes),
                    descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
                )

    def should_translate_an_incomplete_exact_configuration(self) -> None:
        # Given: an exact OptimizerConfiguration allocated without any current fields
        configuration = graph("adamw32")

        # When: the incomplete value reaches optimizer state creation
        # Then: the typed configuration refusal replaces an AttributeError leak
        with pytest.raises(OptimizerConfigurationError, match="incomplete forged exact-type"):
            create_state(
                graph_configuration=configuration,
                optimizer_configuration=_incomplete(OptimizerConfiguration),
                parameter_registry=parameters(configuration),
            )


class WhenAnExactOperationCompositeWasHostilelyMutated:
    @pytest.mark.parametrize(
        "record",
        ("bindings", "payloads", "candidate"),
        ids=("bindings", "payloads", "candidate"),
    )
    def should_refuse_an_incomplete_record_before_decode_or_encode(self, record: str) -> None:
        # Given: complete state material plus one exact operation record with missing slots
        configuration, optimizer_configuration, registry, _candidate, payloads = dumped("adamw32")
        valid_bindings = bindings(configuration, optimizer_configuration, registry)

        # When: load or dump snapshots the incomplete current record
        # Then: a typed optimizer refusal occurs before any nested field access
        with pytest.raises(OptimizerError, match="must be a complete"):
            if record == "bindings":
                load_state(
                    bindings=_incomplete(OptimizerStateBindings),
                    payloads=payloads,
                    descriptor_byte_count=len(payloads.descriptor_bytes),
                    descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
                )
            elif record == "payloads":
                load_state(
                    bindings=valid_bindings,
                    payloads=_incomplete(OptimizerStateArtifactPayloads),
                    descriptor_byte_count=1,
                    descriptor_sha256="0" * 64,
                )
            else:
                dump_state(
                    bindings=valid_bindings,
                    candidate=_incomplete(OptimizerStateAndLedger),
                )

    @pytest.mark.parametrize(
        "record",
        ("bindings", "payloads", "candidate"),
        ids=("bindings", "payloads", "candidate"),
    )
    def should_reconstruct_and_validate_every_current_field(self, record: str) -> None:
        # Given: one exact complete operation record mutated after initial construction
        configuration, optimizer_configuration, registry, candidate, payloads = dumped("adamw32")
        descriptor_digest = optimizer_state_artifact_sha256(payloads.descriptor_bytes)
        valid_bindings = bindings(configuration, optimizer_configuration, registry)
        if record == "bindings":
            object.__setattr__(valid_bindings, "configuration_digest", "not-a-digest")
        elif record == "payloads":
            object.__setattr__(payloads, "descriptor_bytes", bytearray(b"foreign"))
        else:
            object.__setattr__(candidate, "optimizer_state", cast(OptimizerState, object()))

        # When: the mutated record reaches its public operation
        # Then: reconstruction refuses it before semantic decoding or output publication
        with pytest.raises(OptimizerError):
            if record == "candidate":
                dump_state(bindings=valid_bindings, candidate=candidate)
            else:
                load_state(
                    bindings=valid_bindings,
                    payloads=payloads,
                    descriptor_byte_count=len(cast(Any, payloads).descriptor_bytes),
                    descriptor_sha256=descriptor_digest,
                )


class WhenAnExactApplyOrResetRequestWasIncomplete:
    def should_refuse_the_step_request_before_registry_access(self) -> None:
        # Given: a valid configuration but an exact request allocated without its fields
        configuration = graph("adamw32")

        # When: apply admits the incomplete record
        # Then: it translates the failure before port access
        with pytest.raises(OptimizerError, match="complete OptimizerStepRequest"):
            apply_step(
                parameter_plan=plan_parameter_shapes(configuration),
                optimizer_configuration=optimizer("adamw32"),
                request=_incomplete(OptimizerStepRequest),
                parameter_registry_port=canonical_optimizer_parameter_registry_port(),
            )

    def should_refuse_the_neuron_reset_ports_before_any_core_work(self) -> None:
        # Given: an exact two-port aggregate allocated without either field
        configuration = graph("adamw32")

        # When: neuron reset admits the incomplete ports record
        # Then: it refuses before consulting request or current state
        with pytest.raises(CanonicalReferenceError, match="ports must be complete"):
            reset_neurons(
                parameter_plan=plan_parameter_shapes(configuration),
                optimizer_configuration=optimizer("adamw32"),
                current=cast(Any, object()),
                request=_incomplete(NeuronResetRequest),
                ports=_incomplete(OptimizerNeuronResetPorts),
            )

    def should_refuse_the_neuron_reset_request_before_current_state_access(self) -> None:
        # Given: valid named ports but an exact reset request allocated without its fields
        configuration = graph("adamw32")
        ports = OptimizerNeuronResetPorts(
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
            reset_material_provider=_NeverResetMaterialProvider(),
        )

        # When: request snapshotting admits the incomplete reset request
        # Then: it translates the failure before state access
        with pytest.raises(CanonicalReferenceError, match="complete NeuronResetRequest"):
            reset_neurons(
                parameter_plan=plan_parameter_shapes(configuration),
                optimizer_configuration=optimizer("adamw32"),
                current=cast(Any, object()),
                request=_incomplete(NeuronResetRequest),
                ports=ports,
            )

    def should_refuse_an_incomplete_replay_result_before_context_access(self) -> None:
        # Given: a complete request and an exact result allocated without its fields
        configuration = graph("adamw32")
        request = NeuronResetRequest(
            configuration_identity="configuration",
            configuration_digest="0" * 64,
            current_parameter_generation_id="1" * 64,
            parameter_seed_identity="seed",
            selected_coordinates=(),
            neuron_reset_generation_ledger_payload=b"ledger",
            neuron_reset_generation_ledger_sha256="2" * 64,
            initialization_event_identity_sha256="3" * 64,
            action_identity_sha256="4" * 64,
            policy_identity_sha256=None,
            prng_semantics_id="caller_owned",
        )

        # When: replay authenticates the incomplete result record
        # Then: it refuses before reading context
        with pytest.raises(CanonicalReferenceError, match="inputs must be complete"):
            neuron_reset_event_replay.verify_neuron_reset_event_replay(
                graph_configuration=configuration,
                optimizer_configuration=optimizer("adamw32"),
                context=cast(Any, object()),
                pre_state_request=request,
                expected_result=_incomplete(NeuronResetResult),
            )


class WhenANestedPublicOptimizerRecordWasIncomplete:
    def should_refuse_the_optimizer_state_with_a_typed_error(self) -> None:
        # Given: an exact optimizer state allocated without any current fields
        configuration = graph("adamw32")

        # When: state authentication admits the incomplete record
        # Then: it translates missing-slot access
        with pytest.raises(OptimizerError, match="complete OptimizerState"):
            validate_authenticated_optimizer_state(
                parameter_plan=plan_parameter_shapes(configuration),
                optimizer_configuration=optimizer("adamw32"),
                parameter_generation_id="0" * 64,
                optimizer_state=_incomplete(OptimizerState),
            )

    def should_refuse_the_cohort_age_state_with_a_typed_error(self) -> None:
        # Given: valid state authority with an exact age record missing every field
        configuration = graph("adamw32")
        parameter_registry = parameters(configuration)
        state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=optimizer("adamw32"),
            parameter_registry=parameter_registry,
        )
        malformed = replace(state, cohort_ages=_incomplete(UpdateCohortAgeState))

        # When: nested age authentication admits the incomplete record
        # Then: it translates missing-slot access
        with pytest.raises(OptimizerError, match="age record must be complete"):
            validate_authenticated_optimizer_state(
                parameter_plan=plan_parameter_shapes(configuration),
                optimizer_configuration=optimizer("adamw32"),
                parameter_generation_id=state.parameter_generation_id,
                optimizer_state=malformed,
            )

    def should_refuse_the_freeze_selection_with_a_typed_error(self) -> None:
        # Given: an exact freeze-selection record allocated without its ordinal tuple
        configuration = graph("adamw32")

        # When: cohort selection admits the incomplete record
        # Then: it translates missing-slot access
        with pytest.raises(OptimizerError, match="complete FreezeSelection"):
            frozen_cohort_ordinals(
                plan_parameter_shapes(configuration), _incomplete(FreezeSelection)
            )
