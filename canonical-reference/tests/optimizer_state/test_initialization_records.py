"""NAMESPACE-001 model identity and ordinary initialization-record boundaries."""

import hashlib
import json
from collections.abc import Callable
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    AuthenticatedInitializationInput,
    ConfigurationError,
    ConfigurationRecord,
    ExecutionConfiguration,
    InitializationInputError,
    InitializationRecordError,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    WorkloadConfiguration,
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
    model_identity_bytes,
    model_sha256,
)
from kamerton_canonical.runner.protocol.consumed_versions import initialization_record_versions
from kamerton_canonical.runner.protocol.initialization_record import (
    INITIALIZATION_CONTRACT_ID,
    INITIALIZER_ALGORITHM_ID,
    TENSORPACK_CONTRACT_ID,
    TENSORPACK_MEDIA_TYPE,
    InitializationRecord,
    OrdinaryArtifactReference,
    decode_initialization_record,
    encode_initialization_record,
    initialization_record,
    initialization_record_sha256,
)

_MODEL_IDENTITY_BYTES = (
    b'{"block_count":2,"input_width":8,"intermediate_width":11,'
    b'"model_graph_semantics_id":"residual_swiglu_mlp_v1","model_width":8,'
    b'"output_bias":false,"output_width":7,"projection_name":"model_sha256",'
    b'"rms_epsilon":9.5367431640625e-7}'
)
_MODEL_SHA256 = "44822d4be0f9aee7210ad2e7f862bc848ba11d4dda37a2d0eab8256a2b403c1b"
_MODEL_IDENTITY_COUNT = 228
_INITIALIZATION_INPUT_COUNT = 39
_GRAPH_RECORD_COUNT = 998
_GRAPH_RECORD_SHA256 = "493e0b886e204068490ad8a77ea8ec3b99a8644b9e1067a89f9a580490b87df0"
_TRAINING_RECORD_COUNT = 1271
_TRAINING_RECORD_SHA256 = "5ec4da453ad2c6c54939d1c0e11d5830902367d3dbedc9061f5eb3bef02dc78a"
_SEED = 0x0123_4567_89AB_CDEF
_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


def _model() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=8,
        model_width=8,
        intermediate_width=11,
        block_count=2,
        output_width=7,
        output_bias=False,
        rms_epsilon=2.0**-20,
    )


def _optimizer() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="adamw32",
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _configuration(
    *,
    workload: WorkloadConfiguration | None = None,
    optimizer: OptimizerConfiguration | None = None,
) -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=_model(),
        workload_configuration=workload,
        optimizer_configuration=optimizer,
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id="init_record",
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype="bf16",
            accumulation_dtype="fp64",
            storage_dtype="bf16",
            materialization_permission="none",
        ),
    )


def _authenticated_input(seed: int = _SEED) -> AuthenticatedInitializationInput:
    payload = initialization_input_bytes(seed)
    return decode_initialization_input(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=initialization_input_sha256(payload),
    )


def _parameter_reference() -> OrdinaryArtifactReference:
    return OrdinaryArtifactReference(
        name="initial_parameters",
        contract_id=TENSORPACK_CONTRACT_ID,
        media_type=TENSORPACK_MEDIA_TYPE,
        path="objects/initial-parameters.tensorpack",
        byte_count="257",
        sha256=_SHA_A,
    )


def _state_reference() -> OrdinaryArtifactReference:
    return OrdinaryArtifactReference(
        name="initial_optimizer_state_tensorpack",
        contract_id=TENSORPACK_CONTRACT_ID,
        media_type=TENSORPACK_MEDIA_TYPE,
        path="objects/initial-state.tensorpack",
        byte_count="1024",
        sha256=_SHA_B,
    )


def _record(*, training: bool) -> InitializationRecord:
    return initialization_record(
        configuration=_configuration(optimizer=_optimizer() if training else None),
        initialization_input=_authenticated_input(),
        parameter_tensorpack=_parameter_reference(),
        parameter_generation_id=_SHA_C,
        initial_state_tensorpack_or_null=_state_reference() if training else None,
    )


def _decode_record(payload: bytes) -> InitializationRecord:
    return decode_initialization_record(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=initialization_record_sha256(payload),
    )


def _mutated_record_payload(path: tuple[str, ...], value: object) -> bytes:
    document = cast(
        dict[str, Any], json.loads(encode_initialization_record(_record(training=True)))
    )
    owner = document
    for field in path[:-1]:
        owner = cast(dict[str, Any], owner[field])
    owner[path[-1]] = value
    return rfc8785.dumps(document)


class WhenModelIdentityIsProjected:
    def should_match_the_closed_model_only_known_answer(self) -> None:
        # Given: one exact seven-field GRAPH-001 model configuration
        # When: its closed model identity projection is serialized and hashed
        payload = model_identity_bytes(_model())
        # Then: no workload, seed, optimizer, or execution value enters the identity
        assert payload == _MODEL_IDENTITY_BYTES
        assert len(payload) == _MODEL_IDENTITY_COUNT
        assert model_sha256(_model()) == _MODEL_SHA256

    def should_revalidate_the_exact_model_before_projection(self) -> None:
        # Given: a forged exact model and a foreign lookalike
        forged = object.__new__(ModelConfiguration)
        # When: either reaches the model-only identity boundary
        # Then: no partial or structurally similar value receives an identity
        with pytest.raises(ConfigurationError, match="incomplete forged"):
            model_identity_bytes(forged)
        with pytest.raises(ConfigurationError, match="exact"):
            model_identity_bytes(cast(ModelConfiguration, object()))


class WhenInitializationInputIsAuthenticated:
    def should_match_the_exact_one_field_known_answer(self) -> None:
        # Given: one unsigned-64 seed with nontrivial nibbles
        # When: the separate initialization input is encoded and authenticated
        payload = initialization_input_bytes(_SEED)
        decoded = _authenticated_input()
        # Then: its exact bytes, digest, and typed seed are stable
        assert payload == b'{"parameter_seed":"0x0123456789abcdef"}'
        assert len(payload) == _INITIALIZATION_INPUT_COUNT
        assert initialization_input_sha256(payload) == (
            "899d90a1798d0d28c0b723345a6cf44fc0acd5a81828c6b1ca63f188d89a8809"
        )
        assert decoded.parameter_seed == _SEED

    @pytest.mark.parametrize(
        "payload",
        (
            pytest.param(b'{"parameter_seed":"0x0123456789ABCDEF"}', id="uppercase"),
            pytest.param(b'{"parameter_seed":"0x123"}', id="wrong-width"),
            pytest.param(b'{"parameter_seed":1}', id="numeric-seed"),
            pytest.param(b'{"unknown":"0x0123456789abcdef"}', id="unknown-field"),
            pytest.param(
                b'{"parameter_seed":"0x0123456789abcdef",'
                b'"parameter_\\u0073eed":"0x0123456789abcdef"}',
                id="escaped-duplicate",
            ),
            pytest.param(b'{"parameter_seed":"0x0123456789abcdef"}\n', id="newline"),
            pytest.param(b'\xef\xbb\xbf{"parameter_seed":"0x0123456789abcdef"}', id="bom"),
            pytest.param(b'{"parameter_seed":NaN}', id="nonfinite"),
            pytest.param(b'{"parameter_seed":' + b"[" * 1100 + b"]" * 1100 + b"}", id="deep"),
        ),
    )
    def should_refuse_malformed_or_noncanonical_bytes(self, payload: bytes) -> None:
        # Given: an outer identity that honestly binds malformed or noncanonical input bytes
        # When: the strict one-field decoder reads those bytes
        # Then: every failure remains in the initialization-input taxonomy
        with pytest.raises(InitializationInputError):
            decode_initialization_input(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )

    def should_reauthenticate_opaque_immutable_bytes_on_each_access(self) -> None:
        # Given: a valid opaque input, a direct construction attempt, and an exact-type forgery
        value = _authenticated_input()
        payload = initialization_input_bytes(_SEED)
        # When: direct construction, mutation and forged access challenge the opaque value
        # Then: every path refuses before unauthenticated seed bytes can be consumed
        with pytest.raises(InitializationInputError, match="constructed only"):
            AuthenticatedInitializationInput(
                construction_token=object(),
                canonical_bytes=payload,
                expected_byte_count=len(payload),
                expected_sha256=initialization_input_sha256(payload),
            )
        with pytest.raises(AttributeError):
            value._canonical_bytes = b"changed"
        forged = object.__new__(AuthenticatedInitializationInput)
        with pytest.raises(InitializationInputError, match="incomplete forged"):
            _ = forged.parameter_seed
        object.__setattr__(value, "_canonical_bytes", b"changed")
        with pytest.raises(InitializationInputError, match="byte count mismatch"):
            _ = value.parameter_seed


class WhenOrdinaryInitializationLineageIsSerialized:
    @pytest.mark.parametrize(
        ("training", "byte_count", "digest"),
        (
            pytest.param(False, _GRAPH_RECORD_COUNT, _GRAPH_RECORD_SHA256, id="graph-only"),
            pytest.param(True, _TRAINING_RECORD_COUNT, _TRAINING_RECORD_SHA256, id="training"),
        ),
    )
    def should_roundtrip_each_exact_branch(
        self, training: bool, byte_count: int, digest: str
    ) -> None:
        # Given: complete parameter output and optional initial-state references
        record = _record(training=training)
        # When: ordinary lineage is encoded, authenticated, and decoded
        payload = encode_initialization_record(record)
        decoded = _decode_record(payload)
        # Then: exact closed bytes and branch identity round-trip without a golden authority
        assert len(payload) == byte_count
        assert initialization_record_sha256(payload) == digest
        assert decoded == record
        assert encode_initialization_record(decoded) == payload
        assert (decoded.initial_state_tensorpack_or_null is not None) is training
        assert decoded.model_sha256 == _MODEL_SHA256
        assert decoded.parameter_seed == "0x0123456789abcdef"

    @pytest.mark.parametrize(
        ("workload", "optimizer", "state", "message"),
        (
            pytest.param(
                WorkloadConfiguration(batch_size=1, loss_identity=None),
                None,
                None,
                "null workload",
                id="workload-present",
            ),
            pytest.param(None, None, _state_reference(), "state presence", id="orphan-state"),
            pytest.param(None, _optimizer(), None, "state presence", id="missing-state"),
        ),
    )
    def should_refuse_an_invalid_operation_branch(
        self,
        workload: WorkloadConfiguration | None,
        optimizer: OptimizerConfiguration | None,
        state: OrdinaryArtifactReference | None,
        message: str,
    ) -> None:
        # Given: a configuration branch inconsistent with initialization operation admission
        # When: ordinary lineage construction joins its outputs
        # Then: it refuses before emitting a partial record
        with pytest.raises(InitializationRecordError, match=message):
            initialization_record(
                configuration=_configuration(workload=workload, optimizer=optimizer),
                initialization_input=_authenticated_input(),
                parameter_tensorpack=_parameter_reference(),
                parameter_generation_id=_SHA_C,
                initial_state_tensorpack_or_null=state,
            )


class WhenOrdinaryInitializationLineageIsMalformed:
    @pytest.mark.parametrize(
        ("path", "replacement"),
        (
            pytest.param(("contract_id",), "kamerton:initialization:1.1", id="contract"),
            pytest.param(("model_sha256",), "A" * 64, id="model-digest"),
            pytest.param(("parameter_seed",), "0x0123456789ABCDEF", id="seed"),
            pytest.param(("initializer_algorithm_id",), "foreign", id="initializer"),
            pytest.param(("parameter_generation_id",), "short", id="generation"),
            pytest.param(("spec_versions", "initialization"), "foreign", id="init-semantics"),
            pytest.param(("protocol_versions", "engine"), "0" * 64, id="protocol-digest"),
            pytest.param(("parameter_tensorpack", "name"), "parameters", id="parameter-role"),
            pytest.param(("parameter_tensorpack", "path"), "../escape", id="path"),
            pytest.param(("parameter_tensorpack", "byte_count"), "01", id="byte-count"),
            pytest.param(("parameter_tensorpack", "byte_count"), "9" * 21, id="u64-count"),
            pytest.param(("parameter_tensorpack", "sha256"), "f" * 63, id="artifact-digest"),
        ),
    )
    def should_refuse_every_invalid_closed_value(
        self, path: tuple[str, ...], replacement: object
    ) -> None:
        # Given: one exact record leaf replaced with an unsupported value
        payload = _mutated_record_payload(path, replacement)
        # When: authenticated record decoding reaches typed construction
        # Then: the closed ordinary-lineage contract refuses it
        with pytest.raises(InitializationRecordError):
            _decode_record(payload)

    @pytest.mark.parametrize(
        "payload_factory",
        (
            pytest.param(
                lambda: encode_initialization_record(_record(training=True)).replace(
                    b'"name":"initial_parameters"',
                    b'"name":"initial_parameters","n\\u0061me":"initial_parameters"',
                ),
                id="escaped-nested-duplicate",
            ),
            pytest.param(
                lambda: encode_initialization_record(_record(training=True)).replace(
                    b'"engine":"kamerton:engine_protocol:1.0"', b'"engine":4.0'
                ),
                id="numeric-protocol",
            ),
            pytest.param(
                lambda: encode_initialization_record(_record(training=True)) + b"\n",
                id="newline",
            ),
            pytest.param(
                lambda: b"\xef\xbb\xbf" + encode_initialization_record(_record(training=True)),
                id="bom",
            ),
        ),
    )
    def should_refuse_duplicate_numeric_or_noncanonical_bytes(
        self, payload_factory: Callable[[], bytes]
    ) -> None:
        # Given: a byte-authenticated but malformed or noncanonical record
        payload = payload_factory()
        # When: strict record admission parses it
        # Then: it fails within the ordinary initialization taxonomy
        with pytest.raises(InitializationRecordError):
            _decode_record(payload)

    def should_defensively_snapshot_nested_exact_types(self) -> None:
        # Given: nested source records mutated after outer construction
        reference = _parameter_reference()
        versions = initialization_record_versions()
        record = InitializationRecord(
            contract_id=INITIALIZATION_CONTRACT_ID,
            model_sha256=_MODEL_SHA256,
            parameter_seed="0x0123456789abcdef",
            consumed_versions=versions,
            initializer_algorithm_id=INITIALIZER_ALGORITHM_ID,
            parameter_tensorpack=reference,
            parameter_generation_id=_SHA_C,
            initial_state_tensorpack_or_null=None,
        )
        # When: Python's frozen-value escape hatch mutates each original nested object
        object.__setattr__(reference, "sha256", "0" * 64)
        object.__setattr__(versions, "spec_versions", ())
        # Then: the complete record retained independent validated snapshots
        assert record.parameter_tensorpack.sha256 == _SHA_A
        assert record.consumed_versions == initialization_record_versions()
        assert _decode_record(encode_initialization_record(record)) == record

    def should_authenticate_outer_identity_before_decoding(self) -> None:
        # Given: one valid record and invalid count/digest metadata
        payload = encode_initialization_record(_record(training=False))
        # When: admission reaches the outer artifact identity
        # Then: identity mismatch refuses before JSON decoding
        with pytest.raises(InitializationRecordError, match="byte count mismatch"):
            decode_initialization_record(
                payload,
                expected_byte_count=len(payload) + 1,
                expected_sha256=initialization_record_sha256(payload),
            )
        with pytest.raises(InitializationRecordError, match="SHA-256 mismatch"):
            decode_initialization_record(
                payload,
                expected_byte_count=len(payload),
                expected_sha256="0" * 64,
            )
