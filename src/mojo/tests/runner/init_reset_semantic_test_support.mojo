"""Device-free semantic record fixtures; hashes are literals, not numerical evidence."""

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    OptimizerVariant,
)
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.runner.initialization.initialization_record import (
    encode_initialization_record,
)
from kamerton_mojo.runner.initialization.initialization_lineage import (
    decode_initialization_record,
)
from kamerton_mojo.runner.snapshot.record_version_context import (
    initialization_record_versions,
    reset_record_versions,
    optimizer_reset_prng_semantics_id,
)
from kamerton_mojo.runner.reset.reset_event_admission import (
    admit_reset_event,
)
from kamerton_mojo.optimizer.reset.reset_event_encoding import _encode_event
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvent,
    OptimizerResetEventSlice,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    OptimizerResetCoordinate,
    OptimizerResetSelection,
)
from kamerton_mojo.optimizer.reset.reset_admission import (
    _validate_reset_semantics,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.types import ArtifactReference, RunnerJsonValue
from kamerton_mojo.runner.snapshot.snapshot_json import closed, field
from tests.graph.graph_forward_support import _model
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.byte_support import _bytes
from tests.runner.runner_snapshot_producer_identity_tests import _value
from tests.runner.runner_graph_snapshot_tests import _canonical


def _context(reset: Bool = False) raises -> RecordConsumedVersions:
    try:
        if reset:
            return reset_record_versions()
        return initialization_record_versions()
    except _:
        raise Error("semantic_record_context_unavailable")


def _prng_id(versions: RecordConsumedVersions) raises -> String:
    try:
        return optimizer_reset_prng_semantics_id(Optional(versions))
    except _:
        raise Error("semantic_record_prng_id_unavailable")


def _initial_bytes() raises -> List[UInt8]:
    var model = _model()
    var parameters = ArtifactReference(
        "initial_parameters",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "parameters.stpk",
        "4",
        String("b") * 64,
    )
    try:
        return encode_initialization_record(
            model,
            AuthenticatedInitializationInput(UInt64.MAX),
            String("a") * 64,
            parameters,
            Optional[ArtifactReference](),
        )
    except _:
        raise Error("semantic_initialization_record_encoding_failed")


def _initial_refusal(source: String) raises -> String:
    var bytes = _bytes(source)
    var sha = _hash(bytes)
    var model = _model()
    try:
        _ = decode_initialization_record(bytes, UInt64(len(bytes)), sha, model)
    except error:
        return error.identifier()
    return ""


def _event() raises -> OptimizerResetEvent:
    var versions = _context(True)
    var variant: OptimizerVariant
    try:
        variant = OptimizerVariant.from_identifier("adamw32")
    except _:
        raise Error("semantic_reset_variant_fixture_invalid")
    var slices: List[OptimizerResetEventSlice] = [
        OptimizerResetEventSlice(
            OptimizerResetSelection(OptimizerResetCoordinate(0, 1), 5, 1),
            String("1") * 64,
            String("2") * 64,
            String("3") * 64,
        )
    ]
    return OptimizerResetEvent(
        String("a") * 64,
        String("b") * 64,
        "",
        "0x0000000000000000",
        variant,
        slices,
        String("c") * 64,
        String("d") * 64,
        String("e") * 64,
        String("f") * 64,
        versions,
    )


def _event_bytes() raises -> List[UInt8]:
    var event = _event()
    try:
        return _encode_event(event)
    except _:
        raise Error("semantic_reset_record_encoding_failed")


def _event_payload(source: String) raises -> RunnerInputPayload:
    var bytes = _bytes(source)
    return RunnerInputPayload(
        ArtifactReference(
            "last_reset_event",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "reset.json",
            String(len(bytes)),
            _hash(bytes),
        ),
        bytes^,
    )


def _event_refusal(source: String) raises -> String:
    var payload = _event_payload(source)
    try:
        _ = admit_reset_event(payload)
    except error:
        return String(error.exit_code()) + ":" + error.message()
    return ""


def _keys(source: String, member: String, names: List[String]) raises -> Bool:
    var value = _value(source)
    try:
        closed(field(value, member), names)
    except _:
        return False
    return True


def _canonical_record(source: String) raises -> String:
    return _canonical(_value(source))


def _private_refusal(
    versions: RecordConsumedVersions, identity: String
) -> String:
    try:
        _validate_reset_semantics(versions, identity)
    except error:
        return error.identifier()
    return ""
