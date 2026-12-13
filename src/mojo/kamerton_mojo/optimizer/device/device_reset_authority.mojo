"""Optimizer-owned resident continuity and existing reset-event authority."""

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
    _is_mojo_numeric_tuple,
    _same_model_configuration,
    _same_optimizer_configuration,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.persistence_types import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.reset.reset_internal_types import (
    _PreparedOptimizerResetEvidence,
)
from kamerton_mojo.optimizer.reset.reset_material_admission import (
    _authenticate_material_result,
)
from kamerton_mojo.optimizer.reset.reset_evidence import (
    _complete_reset_evidence,
    _derive_reset_generation,
    _event_slices,
    _prepare_reset_evidence,
)
from kamerton_mojo.optimizer.reset.reset_event_encoding import (
    _encode_reset_generation_projection,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvidence,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
)
from kamerton_mojo.optimizer.reset.reset_authority_types import (
    OptimizerResetRequest,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _OptimizerStateCompatibility,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _plan,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.optimizer.update_generation import _frame_text


def _reset_authority_binding(
    configuration_sha: String, projection_sha: String, source_count: UInt64
) raises OptimizerStateError -> String:
    var bytes = List[UInt8]()
    _frame_text(bytes, "kamerton-mojo-private-device-reset-authority-v1")
    _frame_text(bytes, configuration_sha)
    _frame_text(bytes, projection_sha)
    _frame_text(bytes, String(source_count))
    return _hash(bytes)


struct _OptimizerDeviceContinuity(Movable):
    """Small typed lineage; numerical parameter/moment state remains resident."""

    var configuration_sha256: String
    var initialization_sha256: String
    var parameter_seed: UInt64
    var generation: String
    var ledger: NeuronResetGenerationLedger
    var last_reset_evidence: Optional[OptimizerResetEvidence]
    var checkpoint_source_configuration_sha256: String
    var checkpoint_source_compatibility: Optional[_OptimizerStateCompatibility]

    def __init__(
        out self,
        authority: _OptimizerDeviceUpdateAuthority,
        exhausted: Bool = False,
    ) raises OptimizerStateError:
        if authority.source_update_count != 0 and not exhausted:
            raise OptimizerStateError.invalid_reset_authority
        self.configuration_sha256 = authority.configuration_sha256
        self.initialization_sha256 = authority.initialization_sha256
        self.parameter_seed = authority.parameter_seed
        self.generation = authority.source_generation
        var entries = List[NeuronResetGenerationEntry]()
        self.ledger = NeuronResetGenerationLedger(
            authority.initialization_sha256, entries^
        )
        self.last_reset_evidence = Optional[OptimizerResetEvidence]()
        self.checkpoint_source_configuration_sha256 = ""
        self.checkpoint_source_compatibility = Optional[
            _OptimizerStateCompatibility
        ]()

    def copy(self) raises OptimizerStateError -> Self:
        var ledger = self.ledger.copy()
        var evidence = Optional[OptimizerResetEvidence]()
        if self.last_reset_evidence:
            evidence = Optional[OptimizerResetEvidence](
                self.last_reset_evidence.value().copy()
            )
        var result = Self(
            self.configuration_sha256,
            self.initialization_sha256,
            self.parameter_seed,
            self.generation,
            ledger^,
            evidence^,
        )
        result.checkpoint_source_configuration_sha256 = (
            self.checkpoint_source_configuration_sha256
        )
        result.checkpoint_source_compatibility = (
            self.checkpoint_source_compatibility
        )
        return result^

    def __init__(
        out self,
        configuration_sha256: String,
        initialization_sha256: String,
        parameter_seed: UInt64,
        generation: String,
        var ledger: NeuronResetGenerationLedger,
        var evidence: Optional[OptimizerResetEvidence],
    ):
        self.configuration_sha256 = configuration_sha256
        self.initialization_sha256 = initialization_sha256
        self.parameter_seed = parameter_seed
        self.generation = generation
        self.ledger = ledger^
        self.last_reset_evidence = evidence^
        self.checkpoint_source_configuration_sha256 = ""
        self.checkpoint_source_compatibility = Optional[
            _OptimizerStateCompatibility
        ]()

    def require_update(
        self, authority: _OptimizerDeviceUpdateAuthority
    ) raises OptimizerStateError:
        if (
            self.configuration_sha256 != authority.configuration_sha256
            or self.initialization_sha256 != authority.initialization_sha256
            or self.parameter_seed != authority.parameter_seed
            or self.generation != authority.source_generation
        ):
            raise OptimizerStateError.invalid_reset_authority


def _continuity_for_update(
    current: Optional[_OptimizerDeviceContinuity],
    authority: _OptimizerDeviceUpdateAuthority,
    actual_count: UInt64,
) raises OptimizerStateError -> _OptimizerDeviceContinuity:
    # Exhaustion is fatal at the pre-existing numerical count gate. This
    # unadoptable candidate does not supersede its diagnostic with a host join.
    if actual_count == UInt64.MAX:
        return _OptimizerDeviceContinuity(authority, exhausted=True)
    if current:
        current.value().require_update(authority)
        return current.value().copy()
    return _OptimizerDeviceContinuity(authority)


def _initial_device_continuity(
    configuration: ConfigurationRecord,
    initialization_sha256: String,
    parameter_seed: UInt64,
    generation: String,
) raises OptimizerStateError -> _OptimizerDeviceContinuity:
    """Small context after the existing runner authenticates initialization."""
    if not _is_lowercase_sha256(
        initialization_sha256
    ) or not _is_lowercase_sha256(generation):
        raise OptimizerStateError.invalid_reset_authority
    var bytes: List[UInt8]
    try:
        bytes = serialize_configuration(configuration)
    except _:
        raise OptimizerStateError.configuration
    var entries = List[NeuronResetGenerationEntry]()
    var ledger = NeuronResetGenerationLedger(initialization_sha256, entries^)
    return _OptimizerDeviceContinuity(
        _hash(bytes),
        initialization_sha256,
        parameter_seed,
        generation,
        ledger^,
        Optional[OptimizerResetEvidence](),
    )


struct _OptimizerDeviceResetAuthority(Movable):
    """One admitted full reset, sealed by the existing canonical event projection."""

    var configuration: ConfigurationRecord
    var configuration_sha256: String
    var source_update_count: UInt64
    var source_continuity: _OptimizerDeviceContinuity
    var binding_sha256: String
    var prepared: _PreparedOptimizerResetEvidence
    var projection_sha256: String
    var next_generation: String
    var evidence: OptimizerResetEvidence

    def __init__(
        out self,
        var configuration: ConfigurationRecord,
        current: _OptimizerDeviceContinuity,
        source_update_count: UInt64,
        request: OptimizerResetRequest,
        result: OptimizerResetMaterialResult,
    ) raises OptimizerStateError:
        var configuration_bytes: List[UInt8]
        var optimizer: OptimizerConfiguration
        var execution: ExecutionConfiguration
        try:
            configuration_bytes = serialize_configuration(configuration)
            optimizer = configuration.optimizer_configuration()
            execution = configuration.execution_configuration()
        except _:
            raise OptimizerStateError.configuration
        var compute = execution.compute_data_type().identifier()
        var supported = compute == "fp32" or compute == "bf16"
        if not supported or not _is_mojo_numeric_tuple(execution, compute):
            raise OptimizerStateError.configuration_mismatch
        var configuration_sha = _hash(configuration_bytes)
        if configuration_sha != current.configuration_sha256:
            raise OptimizerStateError.configuration_mismatch
        var model = configuration.model_configuration()
        var ledger_payload = _encode_neuron_reset_ledger(model, current.ledger)
        var initialization = AuthenticatedInitializationInput(
            current.parameter_seed
        )
        var prepared = _prepare_reset_evidence(
            optimizer,
            model,
            initialization,
            configuration_sha,
            current.generation,
            current.ledger,
            ledger_payload,
            _hash(ledger_payload),
            request,
            result,
        )
        self.projection_sha256 = _hash(
            _encode_reset_generation_projection(prepared)
        )
        self.binding_sha256 = _reset_authority_binding(
            configuration_sha, self.projection_sha256, source_update_count
        )
        self.next_generation = _derive_reset_generation(prepared)
        self.evidence = _complete_reset_evidence(prepared, self.next_generation)
        self.configuration_sha256 = configuration_sha
        self.source_update_count = source_update_count
        self.source_continuity = current.copy()
        self.configuration = configuration^
        self.prepared = prepared^

    def material_request(self) -> OptimizerResetMaterialRequest:
        return self.prepared.material_request()

    def source(
        self,
        current: Optional[_OptimizerDeviceContinuity],
        actual_count: UInt64,
    ) raises OptimizerStateError -> _OptimizerDeviceContinuity:
        if current:
            return current.value().copy()
        # Only authenticated initial state may establish its first small
        # continuity context. Trained state cannot substitute an empty ledger.
        if (
            actual_count != 0
            or self.source_update_count != 0
            or self.source_continuity.ledger.entry_count() != 0
        ):
            raise OptimizerStateError.invalid_reset_authority
        return self.source_continuity.copy()

    def require_material(
        self, result: OptimizerResetMaterialResult
    ) raises OptimizerStateError:
        var model = self.configuration.model_configuration()
        var plan = _plan(model)
        var slices = _authenticate_material_result(
            model, plan, self.material_request(), result
        )
        var events = _event_slices(plan, slices)
        if len(events) != len(self.prepared._event_slices):
            raise OptimizerStateError.invalid_reset_material
        for index in range(len(events)):
            ref expected = self.prepared._event_slices[index]
            if (
                events[index].selection() != expected.selection()
                or events[index].up_projection_row_sha256()
                != expected.up_projection_row_sha256()
                or events[index].gate_projection_row_sha256()
                != expected.gate_projection_row_sha256()
                or events[index].down_projection_column_sha256()
                != expected.down_projection_column_sha256()
            ):
                raise OptimizerStateError.invalid_reset_material

    def require_binding(
        self,
        current: _OptimizerDeviceContinuity,
        model: ModelConfiguration,
        optimizer: OptimizerConfiguration,
        generation: String,
        parameter_seed: UInt64,
        actual_count: UInt64,
    ) raises OptimizerStateError:
        var bytes: List[UInt8]
        var expected_optimizer: OptimizerConfiguration
        try:
            bytes = serialize_configuration(self.configuration)
            expected_optimizer = self.configuration.optimizer_configuration()
        except _:
            raise OptimizerStateError.configuration
        var expected_model = self.configuration.model_configuration()
        if (
            _hash(bytes) != self.configuration_sha256
            or _hash(_encode_reset_generation_projection(self.prepared))
            != self.projection_sha256
            or _derive_reset_generation(self.prepared) != self.next_generation
            or _reset_authority_binding(
                self.configuration_sha256,
                self.projection_sha256,
                self.source_update_count,
            )
            != self.binding_sha256
        ):
            raise OptimizerStateError.invalid_reset_authority
        var expected_evidence = _complete_reset_evidence(
            self.prepared, self.next_generation
        )
        ref expected_artifacts = expected_evidence.reset_artifacts()
        ref retained_artifacts = self.evidence.reset_artifacts()
        if (
            expected_artifacts.event_payload()
            != retained_artifacts.event_payload()
            or expected_artifacts.generation_ledger_payload()
            != retained_artifacts.generation_ledger_payload()
        ):
            raise OptimizerStateError.invalid_reset_authority
        var authorities = self.prepared._authorities.copy()
        if (
            current.configuration_sha256 != self.configuration_sha256
            or current.generation != generation
            or self.prepared._pre_parameter_generation_id != generation
            or current.parameter_seed != parameter_seed
            or current.initialization_sha256
            != authorities.initialization_event_identity_sha256()
            or _hash(_encode_neuron_reset_ledger(model, current.ledger))
            != authorities.generation_ledger_sha256()
            or actual_count != self.source_update_count
        ):
            raise OptimizerStateError.invalid_reset_authority
        if not _same_model_configuration(expected_model, model):
            raise OptimizerStateError.parameter_plan_mismatch
        if not _same_optimizer_configuration(expected_optimizer, optimizer):
            raise OptimizerStateError.configuration_mismatch

    def next_continuity(
        self, current: _OptimizerDeviceContinuity
    ) raises OptimizerStateError -> _OptimizerDeviceContinuity:
        var ledger = self.evidence.generation_ledger()
        var evidence = self.evidence.copy()
        var result = _OptimizerDeviceContinuity(
            current.configuration_sha256,
            current.initialization_sha256,
            current.parameter_seed,
            self.next_generation,
            ledger^,
            Optional[OptimizerResetEvidence](evidence^),
        )
        result.checkpoint_source_configuration_sha256 = (
            current.checkpoint_source_configuration_sha256
        )
        result.checkpoint_source_compatibility = (
            current.checkpoint_source_compatibility
        )
        return result^
