"""New structural HOST joins through the real shared initialization/reset record owners."""

import hashlib
import json
from dataclasses import dataclass

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    model_sha256,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerResetSelection,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.runner.protocol.consumed_versions import (
    initialization_record_versions,
    neuron_reset_event_versions,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    OrdinaryArtifactReference,
    encode_initialization_record,
)
from kamerton_python_shared.initialization.lineage import authenticate_initialization_record
from kamerton_python_shared.optimizer.reset.values import ResetRecordBuilder, ResetRequestFields
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant


def _configuration() -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id="kamerton:configuration:1.0",
        model_configuration=ModelConfiguration(
            input_width=2,
            model_width=2,
            intermediate_width=3,
            block_count=1,
            output_width=1,
            output_bias=False,
            rms_epsilon=1.0e-5,
        ),
        workload_configuration=None,
        optimizer_configuration=None,
        execution_configuration=ExecutionConfiguration(
            engine_id="python_triton",
            backend_id="gpu_triton",
            provider_id="project_owned_triton",
            configuration_id="synthetic_projection",
            target_id="gpu",
            device_id="hip_gpu0",
            master_dtype="fp32",
            compute_dtype="bf16",
            accumulation_dtype="fp32",
            storage_dtype="bf16",
            materialization_permission="forbid",
        ),
    )


def _reference(name: str) -> OrdinaryArtifactReference:
    return OrdinaryArtifactReference(
        name=name,
        contract_id="kamerton:tensorpack:1.0",
        media_type="application/vnd.kamerton.tensorpack.v1",
        path="inputs/" + name + ".tensorpack",
        byte_count="16",
        sha256="3" * 64,
    )


@dataclass(frozen=True)
class _Digest:
    payload_sha256: str


@dataclass(frozen=True)
class _Slice:
    selection: OptimizerResetSelection
    up_projection_row: _Digest
    gate_projection_row: _Digest
    down_projection_column: _Digest


class WhenFamilyRecordProjectionsConsumeSemanticMaps:
    def should_authenticate_init_maps_without_replacing_seed_or_artifact_authority(
        self,
    ) -> None:
        # Given: a structural initialized-state lineage, not sampled parameters or a KAT answer.
        configuration = _configuration()
        record = InitializationRecord(
            contract_id="kamerton:initialization:1.0",
            model_sha256=model_sha256(configuration.model_configuration),
            parameter_seed="0x0000000000000011",
            consumed_versions=initialization_record_versions(),
            initializer_algorithm_id="h_fanin_d1_v1",
            parameter_tensorpack=_reference("initial_parameters"),
            parameter_generation_id="4" * 64,
            initial_state_tensorpack_or_null=_reference("initial_optimizer_state_tensorpack"),
        )
        # When: the actual family reader snapshots, encodes and authenticates that current lineage.
        admitted, digest = authenticate_initialization_record(configuration, record)
        payload = encode_initialization_record(admitted)
        document = json.loads(payload)
        # Then: only version authority changes; exact seed, references and state generation survive.
        assert admitted == record
        assert digest == hashlib.sha256(payload).hexdigest()
        assert all(
            document[key] == value
            for key, value in initialization_record_versions().document().items()
        )
        assert "prng_decision" not in document
        assert document["parameter_seed"] == "0x0000000000000011"
        assert document["parameter_tensorpack"]["sha256"] == "3" * 64
        assert document["parameter_generation_id"] == "4" * 64

    def should_project_uniform_reset_maps_and_keep_every_action_lineage_and_slice_digest(
        self,
    ) -> None:
        # Given: already admitted synthetic authorities; this test performs no sampling or update.
        request = ResetRequestFields(
            configuration_identity="kamerton:configuration:1.0",
            configuration_digest="1" * 64,
            current_parameter_generation_id="2" * 64,
            parameter_seed_identity="0x0000000000000011",
            selected_coordinates=((0, 1),),
            neuron_reset_generation_ledger_payload=b"synthetic retained ledger bytes",
            neuron_reset_generation_ledger_sha256="5" * 64,
            initialization_event_identity_sha256="6" * 64,
            action_identity_sha256="7" * 64,
            policy_identity_sha256="8" * 64,
            prng_semantics_id=optimizer_reset_prng_semantics_id(),
        )
        material = _Slice(
            OptimizerResetSelection(
                block_number=0,
                intermediate_index=1,
                update_cohort_ordinal=5,
                neuron_reset_generation=1,
            ),
            _Digest("a" * 64),
            _Digest("b" * 64),
            _Digest("c" * 64),
        )
        builder = ResetRecordBuilder(
            OptimizerVariant.ADAMW32, "2" * 64, lambda _event: "9" * 64, ValueError
        )
        # When: the real family event builder projects admitted facts into the current record.
        generation, event, payload, digest = builder.build(request, (material,), "d" * 64)
        document = json.loads(payload)
        # Then: the exact current maps replace a decision hash, without modifying other identities.
        assert generation == event.post_parameter_generation_id == "9" * 64
        assert digest == hashlib.sha256(payload).hexdigest()
        assert all(
            document[key] == value
            for key, value in neuron_reset_event_versions().document().items()
        )
        assert "decision_sha256" not in document
        assert document["action_identity_sha256"] == "7" * 64
        assert document["initialization_event_identity_sha256"] == "6" * 64
        assert document["policy_identity_sha256"] == "8" * 64
        assert document["parameter_seed"] == request.parameter_seed_identity
        assert document["pre_parameter_generation_id"] == "2" * 64
        assert document["pre_neuron_reset_generation_ledger_sha256"] == "5" * 64
        assert document["post_neuron_reset_generation_ledger_sha256"] == "d" * 64
        digests = document["selected_slices"][0]["reset_slice_sha256"]
        assert digests["up_projection_row"] == "a" * 64
        assert digests["gate_projection_row"] == "b" * 64
        assert digests["down_projection_column"] == "c" * 64
