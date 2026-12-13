"""Focused state-codec round trips, authentication, and atomic-refusal proofs."""

from collections.abc import Mapping
from copy import replace
from dataclasses import fields
from math import prod
from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    OptimizerVariant,
    optimizer_state_compatibility_sha256,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.optimizer.ports import (
    OptimizerStorageSpec,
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
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_layout
from kamerton_canonical.optimizer.state_persistence.state_resource_budget import (
    optimizer_state_resource_budget,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.tensorpack import (
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)
from tests.optimizer_state.optimizer_state_codec_support import CanonicalPortForwarding, graph
from tests.optimizer_state.optimizer_state_codec_support import bindings as _bindings
from tests.optimizer_state.optimizer_state_codec_support import descriptor as _descriptor
from tests.optimizer_state.optimizer_state_codec_support import dumped as _dump
from tests.optimizer_state.optimizer_state_codec_support import loaded as _load
from tests.optimizer_state.optimizer_state_codec_support import with_descriptor as _with_descriptor


class WhenOptimizerStateIsDumpedAndLoaded:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid_blockwise_adamw8bit"),
        ),
    )
    def should_round_trip_all_three_payloads_byte_exactly(self, variant: OptimizerVariant) -> None:
        # Given: a complete state and ledger for either closed optimizer variant
        graph, optimizer, parameters, candidate, payloads = _dump(variant)
        # When: load authenticates both payloads and dump rematerializes the candidate
        loaded = _load(payloads, graph, optimizer, parameters)
        redumped = dump_state(
            bindings=_bindings(graph, optimizer, parameters),
            candidate=loaded,
        )
        # Then: descriptor, TensorPack, and ledger bytes are all stable
        assert redumped == payloads
        assert loaded.optimizer_state.optimizer_variant == variant
        assert loaded.neuron_reset_generation_ledger == (candidate.neuron_reset_generation_ledger)

    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid_blockwise_adamw8bit"),
        ),
    )
    def should_derive_the_exact_tensorpack_budget_without_materializing_the_plan(
        self, variant: OptimizerVariant
    ) -> None:
        # Given: canonical state bytes and the optimizer-owned closed-form resource budget
        graph, _, _, _, payloads = _dump(variant)
        descriptor = _descriptor(payloads)
        budget = optimizer_state_resource_budget(plan_parameter_shapes(graph), variant)
        # When: the strict TensorPack decoder admits the produced state payload
        records = decode_tensorpack(
            payloads.state_tensorpack_bytes,
            expected_sha256=descriptor.state_tensorpack.sha256,
            resource_budget=budget,
        )
        # Then: all three derived bounds equal the produced canonical representation exactly
        assert budget.maximum_file_byte_count == len(payloads.state_tensorpack_bytes)
        assert budget.maximum_tensor_count == len(records)
        assert budget.maximum_total_payload_byte_count == sum(
            len(record.payload) for record in records
        )

    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid_blockwise_adamw8bit"),
        ),
    )
    def should_keep_repeated_block_budget_arithmetic_exact(self, variant: OptimizerVariant) -> None:
        # Given: enough bias-free blocks to exercise the constant-space remainder cycle
        repeated_block_count = 65
        graph_configuration = graph(
            variant,
            block_count=repeated_block_count,
            output_bias=False,
        )
        parameter_plan = plan_parameter_shapes(graph_configuration)
        layout = optimizer_state_layout(parameter_plan, variant)
        records = tuple(
            TensorRecord(
                name=name,
                dtype=tensor_dtype,
                shape=shape,
                payload=bytes(prod(shape) * tensor_dtype.byte_count),
            )
            for name, (tensor_dtype, shape) in layout.items()
        )
        encoded = encode_tensorpack(records)
        # When: the closed-form resource budget is derived without retaining block descriptors
        budget = optimizer_state_resource_budget(parameter_plan, variant)
        # Then: repetition and terminal no-bias accounting equal the canonical wire exactly
        assert budget.maximum_file_byte_count == len(encoded)
        assert budget.maximum_tensor_count == len(records)
        assert budget.maximum_total_payload_byte_count == sum(
            len(record.payload) for record in records
        )

    def should_expose_only_named_nonpersisted_operation_results(self) -> None:
        # Given: the two approved operation-result composites
        graph, optimizer, parameters, candidate, payloads = _dump("adamw32")
        # When: their runtime fields and construction shape are inspected
        # Then: same-representation values are named and positional construction is forbidden
        assert tuple(field.name for field in fields(OptimizerStateAndLedger)) == (
            "optimizer_state",
            "neuron_reset_generation_ledger",
            "source_configuration_sha256",
        )
        assert tuple(field.name for field in fields(OptimizerStateArtifactPayloads)) == (
            "descriptor_bytes",
            "state_tensorpack_bytes",
            "neuron_reset_generation_ledger_bytes",
        )
        assert tuple(field.name for field in fields(OptimizerStateBindings)) == (
            "parameter_plan",
            "optimizer_configuration",
            "optimizer_state_compatibility",
            "configuration_digest",
            "parameter_registry",
            "parameter_registry_port",
        )
        with pytest.raises(TypeError):
            cast(Any, OptimizerStateAndLedger)(
                candidate.optimizer_state, candidate.neuron_reset_generation_ledger
            )
        with pytest.raises(TypeError):
            cast(Any, OptimizerStateArtifactPayloads)(
                payloads.descriptor_bytes,
                payloads.state_tensorpack_bytes,
                payloads.neuron_reset_generation_ledger_bytes,
            )
        loaded = _load(payloads, graph, optimizer, parameters)
        assert loaded.optimizer_state.parameter_generation_id == (
            candidate.optimizer_state.parameter_generation_id
        )
        assert loaded.neuron_reset_generation_ledger == (candidate.neuron_reset_generation_ledger)

    def should_refuse_positional_and_unknown_operation_arguments(self) -> None:
        # Given: valid named bindings, payloads, and a complete state candidate
        graph, optimizer, parameters, candidate, payloads = _dump("adamw32")
        bindings = _bindings(graph, optimizer, parameters)
        # When: a caller tries positional or unknown facade arguments
        # Then: the closed Python rendering rejects them at the call boundary
        with pytest.raises(TypeError):
            cast(Any, dump_state)(bindings, candidate)
        with pytest.raises(TypeError):
            cast(Any, load_state)(
                bindings,
                payloads,
                len(payloads.descriptor_bytes),
                optimizer_state_artifact_sha256(payloads.descriptor_bytes),
            )
        with pytest.raises(TypeError):
            cast(Any, load_state)(
                bindings=bindings,
                payloads=payloads,
                descriptor_byte_count=len(payloads.descriptor_bytes),
                descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
                unknown_field=True,
            )

    def should_refuse_subclassed_bindings_and_payloads_before_member_access(self) -> None:
        # Given: foreign subclasses containing otherwise valid operation values
        graph, optimizer, parameters, _, payloads = _dump("adamw32")
        bindings = _bindings(graph, optimizer, parameters)

        class _ForeignBindings(OptimizerStateBindings):  # type: ignore[misc]  # negative control: runtime closed-record refusal probe
            pass

        class _ForeignPayloads(OptimizerStateArtifactPayloads):  # type: ignore[misc]  # negative control: runtime closed-record refusal probe
            pass

        foreign_bindings = _ForeignBindings(
            **{
                field.name: getattr(bindings, field.name)
                for field in fields(OptimizerStateBindings)
            }
        )
        foreign_payloads = _ForeignPayloads(
            **{
                field.name: getattr(payloads, field.name)
                for field in fields(OptimizerStateArtifactPayloads)
            }
        )
        # When: either unregistered runtime record reaches load
        # Then: exact-type admission refuses the whole operation candidate
        with pytest.raises(ValueError, match="exact OptimizerStateBindings"):
            load_state(
                bindings=foreign_bindings,
                payloads=payloads,
                descriptor_byte_count=len(payloads.descriptor_bytes),
                descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
            )
        with pytest.raises(ValueError, match="exact OptimizerStateArtifactPayloads"):
            load_state(
                bindings=bindings,
                payloads=foreign_payloads,
                descriptor_byte_count=len(payloads.descriptor_bytes),
                descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
            )

    def should_reauthenticate_a_mutable_registry_at_each_operation(self) -> None:
        # Given: bindings created over mutable caller storage and a state for its original bytes
        graph, optimizer, parameters, candidate, _ = _dump("adamw32")
        bindings = _bindings(graph, optimizer, parameters)
        first_parameter = next(iter(parameters.values()))
        first_parameter.fill(np.float32(7.0))
        before = first_parameter.tobytes(order="C")
        # When: dump authenticates the now-changed registry against the older state generation
        # Then: it refuses without mutating caller storage or publishing payloads
        with pytest.raises(ValueError, match="parameter_generation_id does not match"):
            dump_state(bindings=bindings, candidate=candidate)
        assert first_parameter.tobytes(order="C") == before

    def should_refuse_a_subclassed_state_and_ledger_candidate(self) -> None:
        # Given: a foreign subclass with otherwise equal nested values
        graph, optimizer, parameters, candidate, _ = _dump("adamw32")

        class _ForeignCandidate(OptimizerStateAndLedger):  # type: ignore[misc]  # negative control: runtime closed-record refusal probe
            pass

        foreign = _ForeignCandidate(
            optimizer_state=candidate.optimizer_state,
            neuron_reset_generation_ledger=candidate.neuron_reset_generation_ledger,
            source_configuration_sha256=candidate.source_configuration_sha256,
        )
        # When: dump receives that unregistered operation-result type
        # Then: exact-type admission refuses before output bytes escape
        with pytest.raises(ValueError, match="exact OptimizerStateAndLedger"):
            dump_state(
                bindings=_bindings(graph, optimizer, parameters),
                candidate=foreign,
            )

    @pytest.mark.parametrize("operation", ("load", "dump"), ids=("load", "dump"))
    def should_refuse_compatibility_betas_that_disagree_with_live_optimizer(
        self, operation: str
    ) -> None:
        # Given: independently supplied live records that disagree on numerical state semantics
        graph, optimizer, parameters, candidate, payloads = _dump("adamw32")
        bindings = _bindings(graph, optimizer, parameters)
        incompatible = replace(
            bindings,
            optimizer_state_compatibility=replace(
                bindings.optimizer_state_compatibility,
                beta_one=0.75,
            ),
        )

        # When: either persistence direction authenticates its complete live context
        # Then: it refuses the contradictory authority before adopting or publishing state
        with pytest.raises(ValueError, match="beta values disagree with configuration"):
            if operation == "load":
                load_state(
                    bindings=incompatible,
                    payloads=payloads,
                    descriptor_byte_count=len(payloads.descriptor_bytes),
                    descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
                )
            else:
                dump_state(bindings=incompatible, candidate=candidate)


class WhenOuterOptimizerStateAuthorityDoesNotMatch:
    @pytest.mark.parametrize(
        "mutation",
        ("generation", "variant"),
        ids=("generation", "variant"),
    )
    def should_refuse_before_decoding_contained_state(self, mutation: str) -> None:
        # Given: a descriptor whose authenticated outer authority disagrees with live truth
        graph, optimizer, parameters, _, payloads = _dump("adamw32")
        descriptor = _descriptor(payloads)
        if mutation == "generation":
            descriptor = replace(descriptor, parameter_generation_id="d" * 64)
        else:
            compatibility = replace(
                descriptor.optimizer_state_compatibility,
                optimizer_variant="hybrid_blockwise_adamw8bit",
                optimizer_state_codec_id="dynamic_blockwise_q8_moment_tensors_v1",
            )
            descriptor = replace(
                descriptor,
                optimizer_variant="hybrid_blockwise_adamw8bit",
                optimizer_state_compatibility=compatibility,
                optimizer_state_compatibility_sha256=(
                    optimizer_state_compatibility_sha256(compatibility)
                ),
            )
        malformed = _with_descriptor(payloads, descriptor)
        # When: load binds the persisted descriptor to live configuration and storage
        # Then: it refuses the complete operation candidate
        with pytest.raises(ValueError, match=r"mismatch|incompatible"):
            _load(malformed, graph, optimizer, parameters)

    def should_preserve_producer_configuration_as_provenance(self) -> None:
        # Given: compatible state produced under a different complete configuration
        graph, optimizer, parameters, _, payloads = _dump("adamw32")
        descriptor = replace(_descriptor(payloads), configuration_sha256="d" * 64)

        # When: target-side compatibility is derived and accepts the state
        loaded = _load(_with_descriptor(payloads, descriptor), graph, optimizer, parameters)

        # Then: the authenticated producer digest survives without becoming admission authority
        assert loaded.source_configuration_sha256 == "d" * 64


class WhenContainedPayloadIdentityIsTampered:
    @pytest.mark.parametrize(
        ("payload_role", "identity_field"),
        (
            ("state", "byte_count"),
            ("state", "sha256"),
            ("ledger", "byte_count"),
            ("ledger", "sha256"),
        ),
        ids=("state-byte_count", "state-sha256", "ledger-byte_count", "ledger-sha256"),
    )
    def should_refuse_each_contained_identity_independently(
        self, payload_role: str, identity_field: str
    ) -> None:
        # Given: a valid outer descriptor whose one contained identity is forged
        graph, optimizer, parameters, _, payloads = _dump("adamw32")
        descriptor = _descriptor(payloads)
        identity = (
            descriptor.state_tensorpack
            if payload_role == "state"
            else descriptor.neuron_reset_generation_ledger
        )
        forged = (
            replace(identity, byte_count=identity.byte_count + 1)
            if identity_field == "byte_count"
            else replace(identity, sha256="d" * 64)
        )
        descriptor = (
            replace(descriptor, state_tensorpack=forged)
            if payload_role == "state"
            else replace(descriptor, neuron_reset_generation_ledger=forged)
        )
        # When: the contained bytes cross load_state
        # Then: count and SHA are enforced independently for both payloads
        with pytest.raises(ValueError, match=r"byte count|SHA-256"):
            _load(_with_descriptor(payloads, descriptor), graph, optimizer, parameters)


class _MutatingStoragePort(CanonicalPortForwarding):
    def __init__(self, mutation: str) -> None:
        self.mutation = mutation

    def specifications(
        self, registry: Mapping[str, FloatTensor]
    ) -> tuple[OptimizerStorageSpec, ...]:
        observed = list(canonical_optimizer_parameter_registry_port().specifications(registry))
        if self.mutation == "inventory":
            observed.pop()
        elif self.mutation == "order":
            observed[0], observed[1] = observed[1], observed[0]
        else:
            observed[0] = replace(observed[0], shape=(1,))
        return tuple(observed)


class WhenLiveParameterStorageDoesNotMatchThePlan:
    @pytest.mark.parametrize(
        "mutation", ("inventory", "order", "shape"), ids=("inventory", "order", "shape")
    )
    def should_refuse_provider_metadata_before_state_admission(self, mutation: str) -> None:
        # Given: valid persisted bytes but provider-reported storage metadata is malformed
        graph, optimizer, parameters, _, payloads = _dump("adamw32")
        # When: load authenticates actual storage through the optimizer-owned port
        # Then: inventory, order, and shape mismatches refuse as one candidate
        with pytest.raises(ValueError, match="storage metadata differs"):
            _load(
                payloads,
                graph,
                optimizer,
                parameters,
                port=_MutatingStoragePort(mutation),
            )
