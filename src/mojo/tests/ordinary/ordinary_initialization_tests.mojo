"""Focused native-composition checks for the current ordinary init artifact closure."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.runner.request.request_semantics import (
    _is_initialize_shape,
)
from kamerton_mojo.runner.request.request_identity import _append_output
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.report.report_production import (
    encode_success_report,
)
from kamerton_mojo.runner.report.report_parsing import (
    _parse_canonical_report,
)
from kamerton_mojo.runner.report.report_parsing import _ParsedReport
from kamerton_mojo.runner.report.report_validation import (
    _authenticate_provenance,
)
from tests.byte_support import _bytes
from kamerton_mojo.runner.canonical_json import _append_ascii
from tests.runner.runner_dispatch_test_support import _parse
from kamerton_mojo.runner.initialization.initialization import (
    prepare_initialization,
)
from kamerton_mojo.runner.initialization.initialization_lineage import (
    AuthenticatedInitializationRecord,
    decode_initialization_record,
)
from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerOutputPayload
from kamerton_mojo.runner.types import OutputDeclaration
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_forward_support import _initialize, _model
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
)
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.engine.engine_state_dump_tests import _dump


def _configuration(training: Bool) raises -> ConfigurationRecord:
    var optimizer = Optional[OptimizerConfiguration]()
    if training:
        optimizer = _optimizer_configuration("adamw32")
    var model = _model()
    var execution = _execution("fp32")
    try:
        return _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](),
            optimizer,
            execution^,
        )
    except _:
        raise Error("unexpected_initialization_configuration_refusal")


def _outputs(training: Bool) -> List[OutputDeclaration]:
    var result = List[OutputDeclaration]()
    result.append(
        OutputDeclaration(
            "initial_parameters",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "initial-parameters.stpk",
        )
    )
    result.append(
        OutputDeclaration(
            "initialization_record",
            "kamerton:initialization:1.0",
            "application/json",
            "initialization.json",
        )
    )
    if training:
        result.append(
            OutputDeclaration(
                "initial_optimizer_state_tensorpack",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "initial-state.stpk",
            )
        )
        result.append(
            OutputDeclaration(
                "initial_neuron_reset_ledger",
                "kamerton:optimizer_state:1.0",
                "application/json",
                "initial-ledger.json",
            )
        )
        result.append(
            OutputDeclaration(
                "initial_optimizer_state",
                "kamerton:optimizer_state:1.0",
                "application/json",
                "initial-state.json",
            )
        )
    return result^


def _prepared(training: Bool) raises -> List[RunnerOutputPayload]:
    var configuration = _configuration(training)
    try:
        return prepare_initialization(
            configuration,
            AuthenticatedInitializationInput(1),
            _outputs(training),
        )
    except error:
        raise Error("unexpected_initialization_refusal:" + error.identifier())


def _bytes_at(
    payloads: List[RunnerOutputPayload], name: String
) raises -> List[UInt8]:
    for index in range(len(payloads)):
        if payloads[index].declaration().name() == name:
            return payloads[index].bytes()
    raise Error("missing_initialization_member:" + name)


def _init_request(training: Bool) raises -> String:
    var configuration = _configuration(training)
    var configuration_bytes: List[UInt8]
    try:
        configuration_bytes = serialize_configuration(configuration)
    except _:
        raise Error("unexpected_initialization_serialization_refusal")
    var outputs = _outputs(training)
    var declarations = List[UInt8]()
    _append_ascii(declarations, "[")
    for index in range(len(outputs)):
        if index != 0:
            _append_ascii(declarations, ",")
        _append_output(declarations, outputs[index])
    _append_ascii(declarations, "]")
    return (
        '{"allow_substitution":false,"configuration":'
        + String(from_utf8=configuration_bytes)
        + ',"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":'
        + String(from_utf8=declarations)
        + ',"inputs":[{"byte_count":"39","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"initialization_input","path":"seed.json","sha256":"53d8c1acaaac7930dc43c64a7fdadf2d3169ffcd2a75a8facfc93d1343b89584"}],"output_directory":"outputs","request_id":"init-test","requested_execution":'
        + '{"accumulation_dtype":"fp32","backend_id":"cpu_scalar","compute_dtype":"fp32","configuration_id":"mojo_cpu_scalar_dtype_conversion_test","device_id":"host_cpu","engine_id":"mojo","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_scalar","storage_dtype":"fp32","target_id":"cpu"},"verb":"init"}'
    )


def test_should_admit_current_init_shapes_when_configuration_and_execution_match() raises:
    # Given: Real typed null-workload graph-only and training configuration documents.
    var graph = _parse(_init_request(False))
    var training = _parse(_init_request(True))
    # When: Ordinary dispatch validates one explicit seed and its mode-owned artifact closure.
    var graph_admitted = _is_initialize_shape(graph)
    var training_admitted = _is_initialize_shape(training)
    # Then: Exactly two or five outputs are admitted.
    assert_equal(graph_admitted, True)
    assert_equal(training_admitted, True)


def test_should_reject_stale_or_mismatched_init_when_request_join_is_invalid() raises:
    # Given: Valid ordinary init bytes with adjacent role, output-contract and execution mutations.
    var request = _init_request(True)
    var stale = _parse(
        request.replace(
            '"name":"initialization_input"', '"name":"initialization_event"'
        )
    )
    var wrong_record = _parse(
        request.replace(
            '"contract_id":"kamerton:initialization:1.0"',
            '"contract_id":"kamerton:golden:1.0"',
        )
    )
    var changed_execution = _parse(
        request.replace(
            '"target_id":"cpu"},"verb"', '"target_id":"other_cpu"},"verb"'
        )
    )
    # When: Each mutation reaches the same current admission boundary.
    var stale_admitted = _is_initialize_shape(stale)
    var record_admitted = _is_initialize_shape(wrong_record)
    var execution_admitted = _is_initialize_shape(changed_execution)
    # Then: Invalid input, a mismatched record contract and a different execution target are all rejected.
    assert_equal(stale_admitted, False)
    assert_equal(record_admitted, False)
    assert_equal(execution_admitted, False)


def test_should_bind_only_graph_artifacts_when_optimizer_is_null() raises:
    # Given: Current graph-only initialization uses explicit authenticated seed and null workload.
    var independent = _initialize(_model(), 1)
    var expected = _dump(independent).bytes()
    # When: The runner prepares actual native parameters and the ordinary non-golden record.
    var payloads = _prepared(False)
    var parameters = _bytes_at(payloads, "initial_parameters")
    var record = String(from_utf8=_bytes_at(payloads, "initialization_record"))
    # Then: No optimizer artifact is fabricated; exact output bytes and lineage are joined.
    assert_equal(len(payloads), 2)
    assert_equal(parameters, expected)
    assert_equal(
        record.find('"initial_state_tensorpack_or_null":null') >= 0, True
    )
    assert_equal(
        record.find('"parameter_seed":"0x0000000000000001"') >= 0, True
    )
    assert_equal(record.find(independent.parameter_generation_id()) >= 0, True)
    assert_equal(record.find(_hash(parameters)) >= 0, True)


def test_should_root_training_ledger_in_actual_record_when_optimizer_is_present() raises:
    # Given: Current AdamW32 initialization produces a complete fresh state, not a generator event.
    var expected_outputs = _outputs(True)
    # When: Native composition prepares all five mutually bound artifact members.
    var payloads = _prepared(True)
    var record = _bytes_at(payloads, "initialization_record")
    var state = _bytes_at(payloads, "initial_optimizer_state_tensorpack")
    var ledger = _bytes_at(payloads, "initial_neuron_reset_ledger")
    var descriptor = String(
        from_utf8=_bytes_at(payloads, "initial_optimizer_state")
    )
    # Then: Actual record, ledger and state identities close without circular or fabricated lineage.
    assert_equal(len(payloads), len(expected_outputs))
    for index in range(len(expected_outputs)):
        assert_equal(
            payloads[index].declaration().name(), expected_outputs[index].name()
        )
    assert_equal(String(from_utf8=record).find(_hash(state)) >= 0, True)
    assert_equal(
        String(from_utf8=ledger),
        '{"initialization_event_identity_sha256":"'
        + _hash(record)
        + '","neuron_reset_generation_entries":[],"schema":"kamerton.neuron-reset-generation-ledger/v1"}',
    )
    assert_equal(descriptor.find(_hash(state)) >= 0, True)
    assert_equal(descriptor.find(_hash(ledger)) >= 0, True)


def test_should_refuse_generator_era_output_shape_when_ordinary_init_is_requested() raises:
    # Given: Four outputs omit the required initialization record.
    var configuration = _configuration(True)
    var outputs = _outputs(True)
    _ = outputs.pop()
    var refusal = String("not_refused")
    # When: This stale shape reaches the current native preparation boundary.
    try:
        _ = prepare_initialization(
            configuration, AuthenticatedInitializationInput(1), outputs
        )
    except error:
        refusal = error.identifier()
    # Then: No compatibility route reconstructs the missing ordinary lineage.
    assert_equal(refusal, "invalid_request")


def _lineage(bytes: List[UInt8]) raises -> AuthenticatedInitializationRecord:
    var digest = _hash(bytes)
    var model = _model()
    try:
        return decode_initialization_record(
            bytes, UInt64(len(bytes)), digest, model
        )
    except error:
        raise Error("unexpected_lineage_refusal:" + error.identifier())


def _lineage_refusal(
    bytes: List[UInt8], digest: String, model: ModelConfiguration
) -> String:
    try:
        _ = decode_initialization_record(
            bytes, UInt64(len(bytes)), digest, model
        )
    except error:
        return error.identifier()
    return "not_refused"


def test_should_authenticate_graph_lineage_when_record_is_native_and_current() raises:
    # Given: The real ordinary graph-only record and its exact retained identity.
    var payloads = _prepared(False)
    var bytes = _bytes_at(payloads, "initialization_record")
    # When: The model and snapshot cross the authentication-first closed decoder.
    var record = _lineage(bytes)
    # Then: The original explicit seed and bytes remain distinct from later generations.
    assert_equal(record.parameter_seed(), UInt64(1))
    assert_equal(
        record.parameter_tensorpack().sha256(),
        _hash(_bytes_at(payloads, "initial_parameters")),
    )
    assert_equal(Bool(record.initial_state_tensorpack()), False)
    assert_equal(record.sha256(), _hash(bytes))


def test_should_require_actual_training_root_when_saved_lineage_is_joined() raises:
    # Given: One native training record with an actual initial optimizer-state reference.
    var payloads = _prepared(True)
    var bytes = _bytes_at(payloads, "initialization_record")
    var digest = _hash(bytes)
    var record = _lineage(bytes)
    # When: A descendant ledger supplies the authenticated historical root, not trained state bytes.
    try:
        record.require_training_lineage(digest)
    except error:
        raise Error("unexpected_training_root_refusal:" + error.identifier())
    var refused = String("not_refused")
    try:
        record.require_training_lineage(String("0") * 64)
    except error:
        refused = error.identifier()
    # Then: Correct lineage is accepted, and an adjacent root mutation is rejected.
    assert_equal(
        record.initial_state_tensorpack().value().sha256(),
        _hash(_bytes_at(payloads, "initial_optimizer_state_tensorpack")),
    )
    assert_equal(refused, "authentication")


def test_should_refuse_before_parse_when_lineage_identity_is_wrong() raises:
    # Given: Malformed bytes with a false identity and valid bytes naming a different model.
    var bytes = _bytes_at(_prepared(False), "initialization_record")
    var malformed = bytes.copy()
    malformed[0] = UInt8(ord("["))
    # When: Each snapshot reaches the same current decoder boundary.
    var authentication_refused = _lineage_refusal(
        malformed, _hash(bytes), _model()
    )
    var model_refused = _lineage_refusal(
        bytes, _hash(bytes), _model(output_width=3)
    )
    var noncanonical = bytes.copy()
    noncanonical.append(UInt8(ord(" ")))
    var canonical_refused = _lineage_refusal(
        noncanonical, _hash(noncanonical), _model()
    )
    # Then: Authentication precedes syntax, and no model or noncanonical compatibility is admitted.
    assert_equal(authentication_refused, "authentication")
    assert_equal(model_refused, "semantic")
    assert_equal(canonical_refused, "syntax")


def _init_report() raises -> List[UInt8]:
    var request = _parse(_init_request(True))
    var configuration = _configuration(True)
    var declarations = _outputs(True)
    var payloads: List[RunnerOutputPayload]
    try:
        payloads = prepare_initialization(
            configuration,
            AuthenticatedInitializationInput(UInt64.MAX),
            declarations,
        )
        var identity = _authenticate_request_identity(request)
        return encode_success_report(request, identity.sha256(), payloads)
    except error:
        raise Error("unexpected_init_report_refusal:" + error.identifier())


def _provenance_refusal(bytes: List[UInt8]) -> String:
    try:
        var report = _parse_canonical_report(bytes)
        _authenticate_provenance(report.provenance)
    except error:
        return error.identifier()
    return "not_refused"


def test_should_encode_actual_init_report_when_native_artifacts_are_ready() raises:
    # Given: A real training init request and the actual native artifact closure.
    var bytes = _init_report()
    var report: _ParsedReport
    # When: The exact producer bytes cross the independent canonical report reader.
    try:
        report = _parse_canonical_report(bytes)
        _authenticate_provenance(report.provenance)
    except _:
        raise Error("unexpected_native_init_report_rejection")
    # Then: All five actual output references and explicit seed input are report-bound.
    assert_equal(report.verb, "init")
    assert_equal(report.status, "success")
    assert_equal(report.exit_code, Int32(0))
    assert_equal(len(report.outputs), 5)
    assert_equal(len(report.inputs), 1)
    assert_equal(report.inputs[0].name(), "initialization_input")


def test_should_reject_old_or_extended_provenance_when_report_is_canonical() raises:
    # Given: Current canonical init report bytes and adjacent closed-provenance mutations.
    var report = String(from_utf8=_init_report())
    var empty = report.replace(
        '{"selftest":null,"snapshots":[],"source_state_configuration_sha256":null,"train_steps":[],"update_evidence":null}',
        "{}",
    )
    var unknown = report.replace(
        '"snapshots":[]', '"snapshots":[],"unexpected":null'
    )
    var wrong_kind = report.replace('"train_steps":[]', '"train_steps":{}')
    var wrong_digest = report.replace(
        '"source_state_configuration_sha256":null',
        '"source_state_configuration_sha256":"not-a-digest"',
    )
    # When: Each authenticated-shape report reaches the same current report admission boundary.
    # Then: An empty object, extra field, wrong leaf type or malformed state digest is rejected.
    assert_equal(_provenance_refusal(_bytes(empty)), "invalid_result")
    assert_equal(_provenance_refusal(_bytes(unknown)), "invalid_result")
    assert_equal(_provenance_refusal(_bytes(wrong_kind)), "invalid_result")
    assert_equal(_provenance_refusal(_bytes(wrong_digest)), "invalid_result")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
