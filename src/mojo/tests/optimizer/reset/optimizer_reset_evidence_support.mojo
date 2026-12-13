"""Prepared hybrid reset evidence and retained receipt fixtures."""

from std.collections import List
from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.optimizer import (
    create_state,
    OptimizerResetMaterialResult,
    OptimizerResetRequest,
    OptimizerStateAndLedger,
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.state import OptimizerState
from kamerton_mojo.optimizer.reset.reset_admission import _advance_ledger
from kamerton_mojo.optimizer.reset.reset_evidence import (
    _prepare_reset_evidence,
)
from kamerton_mojo.optimizer.reset.reset_material_admission import (
    _material_request,
)
from kamerton_mojo.optimizer.reset.reset_internal_types import (
    _PreparedOptimizerResetEvidence,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.types import ArtifactReference
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from tests.graph.graph_forward_support import _model
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
    _source_generation,
)
from tests.optimizer.reset.optimizer_reset_state_support import (
    _CONFIGURATION_SHA256,
    _INITIALIZATION_SHA256,
    _FAULT_NONE,
    _small_model,
    _request,
    _coordinate,
)
from tests.optimizer.reset.optimizer_reset_material_support import (
    _Provider,
)


struct _HybridResetEvidenceFixture(Movable):
    var model: ModelConfiguration
    var configuration: OptimizerConfiguration
    var current: OptimizerStateAndLedger
    var request: OptimizerResetRequest
    var material: OptimizerResetMaterialResult
    var prepared: _PreparedOptimizerResetEvidence
    var current_ledger_sha256: String
    var current_generation: String

    def __init__(
        out self,
        model: ModelConfiguration,
        configuration: OptimizerConfiguration,
        var current: OptimizerStateAndLedger,
        var request: OptimizerResetRequest,
        var material: OptimizerResetMaterialResult,
        var prepared: _PreparedOptimizerResetEvidence,
        current_ledger_sha256: String,
        current_generation: String,
    ):
        self.model = model
        self.configuration = configuration
        self.current = current^
        self.request = request^
        self.material = material^
        self.prepared = prepared^
        self.current_ledger_sha256 = current_ledger_sha256
        self.current_generation = current_generation


struct _HybridResetState(Movable):
    var model: ModelConfiguration
    var configuration: OptimizerConfiguration
    var source: _EngineParameterSource
    var current: OptimizerStateAndLedger
    var request: OptimizerResetRequest

    def __init__(
        out self,
        model: ModelConfiguration,
        configuration: OptimizerConfiguration,
        var source: _EngineParameterSource,
        var current: OptimizerStateAndLedger,
        var request: OptimizerResetRequest,
    ):
        self.model = model
        self.configuration = configuration
        self.source = source^
        self.current = current^
        self.request = request^

    def into_fixture(
        deinit self,
        var material: OptimizerResetMaterialResult,
        var prepared: _PreparedOptimizerResetEvidence,
        current_ledger_sha256: String,
        current_generation: String,
    ) -> _HybridResetEvidenceFixture:
        return _HybridResetEvidenceFixture(
            self.model,
            self.configuration,
            self.current^,
            self.request^,
            material^,
            prepared^,
            current_ledger_sha256,
            current_generation,
        )


def _fresh_hybrid_reset_state() raises -> _HybridResetState:
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var state: OptimizerState
    try:
        state = create_state(configuration, model, source)
    except error:
        raise Error("unexpected_hybrid_state_refusal:" + error.identifier())
    var entries = List[NeuronResetGenerationEntry]()
    var ledger = NeuronResetGenerationLedger(_INITIALIZATION_SHA256, entries^)
    var current = OptimizerStateAndLedger(state^, ledger^)
    var coordinates = _coordinate()
    var request = _request(model, source, current, coordinates)
    return _HybridResetState(model, configuration, source^, current^, request^)


def _hybrid_reset_evidence_fixture() raises -> _HybridResetEvidenceFixture:
    var setup = _fresh_hybrid_reset_state()
    var current_payload = setup.request.generation_ledger_payload()
    var current_generation = _source_generation(setup.source)
    try:
        var current_ledger = setup.current.neuron_reset_generation_ledger()
        var current_ledger_sha256 = _hash(current_payload)
        var advanced = _advance_ledger(
            setup.model, current_ledger, setup.request
        )
        var material_request = _material_request(
            setup.request, advanced.selections
        )
        var initialization_input = AuthenticatedInitializationInput(0)
        var provider = _Provider(
            _model=setup.model,
            _initialization_input=initialization_input,
            _fault=_FAULT_NONE,
        )
        var material = provider.materialize_reset_material(material_request)
        var prepared = _prepare_reset_evidence(
            setup.configuration,
            setup.model,
            initialization_input,
            _CONFIGURATION_SHA256,
            current_generation,
            current_ledger,
            current_payload,
            current_ledger_sha256,
            setup.request,
            material,
        )
        return setup^.into_fixture(
            material^,
            prepared^,
            current_ledger_sha256,
            current_generation,
        )
    except error:
        raise Error(
            "unexpected_reset_evidence_prepare_refusal:" + error.identifier()
        )


def _retained_event_payload(bytes: List[UInt8]) raises -> RunnerInputPayload:
    var sha: String
    try:
        sha = _hash(bytes)
    except _:
        raise Error("retained_reset_test_event_digest_failed")
    return RunnerInputPayload(
        ArtifactReference(
            "last_reset_event",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "last-reset.json",
            String(len(bytes)),
            sha,
        ),
        bytes.copy(),
    )
