"""BDD coverage for strict runner request parsing and selection leaves."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner import (
    EngineRequest,
    parse_request,
    RunnerJsonTokenKind,
    RunnerRequestError,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.request.request_semantics import (
    _validate_generic_request,
)
from kamerton_mojo.runner.selection_leaf_admission import admit_selection_leaf
from kamerton_mojo.runner.train.training_request import (
    require_training_checkpoint_outputs,
)
from kamerton_mojo.runner.types import ArtifactReference, OutputDeclaration
from tests.byte_support import _bytes


def _execution() -> String:
    return (
        '{"engine_id":"mojo_cpu","backend_id":"host",'
        '"provider_id":"mojo","configuration_id":"fp32",'
        '"target_id":"x86_64",'
        '"device_id":"cpu_0","master_dtype":"fp32",'
        '"compute_dtype":"fp32","accumulation_dtype":"fp32",'
        '"storage_dtype":"fp32","materialization_permission":"forbid"}'
    )


def _request(
    configuration: String = "{}",
    inputs: String = "[]",
    expected_outputs: String = "[]",
    extra_member: String = "",
    allow_substitution: String = "false",
) -> String:
    return (
        "{"
        + extra_member
        + '"configuration":'
        + configuration
        + ',"expected_outputs":'
        + expected_outputs
        + ',"inputs":'
        + inputs
        + ',"allow_substitution":'
        + allow_substitution
        + ',"requested_execution":'
        + _execution()
        + ',"output_directory":"outputs","verb":"selftest",'
        + '"request_id":"request-1",'
        + '"contract_id":"kamerton:engine_protocol:1.0"}'
    )


def _parse_admitted(bytes: List[UInt8]) raises -> EngineRequest:
    try:
        return parse_request(bytes)
    except error:
        raise Error("unexpected_runner_parse_refusal:" + error.identifier())


def _refusal(bytes: List[UInt8]) raises -> RunnerRequestError:
    try:
        _ = parse_request(bytes)
    except error:
        return error
    raise Error("runner request mutation was not refused")


def test_should_snapshot_closed_envelope_when_strict_json_is_valid() raises:
    # Given: A reordered closed request with nested configuration and declarations.
    var request_bytes = _bytes(
        _request(
            '{"label":"\\ud83d\\ude80","threshold":1.25,'
            + '"nested":[true,null,{"x":"value"}]}',
            '[{"name":"input","contract_id":"example:input:1.0",'
            + '"media_type":"application/octet-stream","path":"input.bin",'
            + '"byte_count":"4","sha256":"'
            + "a" * 64
            + '"}]',
            '[{"path":"outputs/result.bin","media_type":'
            + '"application/octet-stream","contract_id":'
            + '"example:output:1.0","name":"result"}]',
        )
    )
    # When: The public operation parses and owns the complete envelope.
    var request = _parse_admitted(request_bytes)
    request_bytes[0] = UInt8(ord("["))
    # Then: Schema fields, decoded JSON, and caller-independent lists remain exact.
    assert_equal(request.contract_id(), "kamerton:engine_protocol:1.0")
    assert_equal(request.request_id(), "request-1")
    assert_equal(request.verb(), "selftest")
    assert_equal(request.output_directory(), "outputs")
    assert_equal(request.allow_substitution(), False)
    assert_equal(request.requested_execution().route().engine_id(), "mojo_cpu")
    assert_equal(
        request.requested_execution().materialization_permission(), "forbid"
    )
    var inputs = request.inputs()
    var outputs = request.expected_outputs()
    assert_equal(len(inputs), 1)
    assert_equal(inputs[0].byte_count(), "4")
    assert_equal(inputs[0].sha256(), "a" * 64)
    assert_equal(len(outputs), 1)
    assert_equal(outputs[0].name(), "result")
    inputs.clear()
    assert_equal(len(request.inputs()), 1)
    var tokens = request.configuration().tokens()
    var saw_decoded_rocket = False
    var saw_exact_number = False
    for token in tokens:
        if token.kind() == RunnerJsonTokenKind.string and token.text() == "🚀":
            saw_decoded_rocket = True
        if (
            token.kind() == RunnerJsonTokenKind.number
            and token.text() == "1.25"
        ):
            saw_exact_number = True
    assert_equal(saw_decoded_rocket, True)
    assert_equal(saw_exact_number, True)


def test_should_map_format_refusal_when_json_domain_is_invalid() raises:
    # Given: Empty, duplicate, nonfinite, trailing, surrogate, and deep requests.
    var deep = String()
    for _ in range(65):
        deep += "["
    deep += "null"
    for _ in range(65):
        deep += "]"
    var invalid_utf8 = _bytes(_request())
    invalid_utf8[10] = 0xFF
    var candidates = List[List[UInt8]]()
    candidates.append(List[UInt8]())
    candidates.append(_bytes(_request('{"x":1,"\\u0078":2}')))
    candidates.append(_bytes(_request("1e400")))
    candidates.append(_bytes(_request() + " trailing"))
    candidates.append(_bytes(_request('"\\ud800"')))
    candidates.append(_bytes(_request(deep)))
    candidates.append(invalid_utf8^)
    # When: Each invalid byte sequence reaches the parse boundary.
    # Then: Every refusal maps to PROTOCOL-001 I/O-or-format exit 4.
    for candidate in candidates:
        var error = _refusal(candidate)
        if error != RunnerRequestError.format:
            raise Error("wrong runner format refusal")
        assert_equal(error.identifier(), "io_or_format_error")
        assert_equal(error.exit_code(), Int32(4))


def test_should_map_schema_refusal_when_closed_envelope_is_invalid() raises:
    # Given: Missing, unknown, mistyped, and malformed declaration fields.
    var candidates = List[List[UInt8]]()
    candidates.append(_bytes("{}"))
    candidates.append(_bytes(_request(extra_member='"unknown":true,')))
    candidates.append(_bytes(_request(allow_substitution='"false"')))
    candidates.append(_bytes(_request(inputs="[null]")))
    candidates.append(
        _bytes(
            _request(
                expected_outputs='[{"name":"result","contract_id":'
                + '"example:output:1.0","media_type":'
                + '"application/octet-stream"}]'
            )
        )
    )
    # When: Each valid-JSON but invalid-schema request is projected.
    # Then: Every refusal maps to usage/configuration exit 2 with no result.
    for candidate in candidates:
        var error = _refusal(candidate)
        if error != RunnerRequestError.schema:
            raise Error("wrong runner schema refusal")
        assert_equal(error.identifier(), "usage_or_configuration_error")
        assert_equal(error.exit_code(), Int32(2))


def _input_declaration(name: String, path: String) -> String:
    return (
        '{"byte_count":"4","contract_id":"kamerton:test_input:1.0",'
        + '"media_type":"application/octet-stream","name":"'
        + name
        + '","path":"'
        + path
        + '","sha256":"'
        + String("0") * 64
        + '"}'
    )


def _output_declaration(name: String, path: String) -> String:
    return (
        '{"contract_id":"kamerton:test_result:1.0",'
        + '"media_type":"application/octet-stream","name":"'
        + name
        + '","path":"'
        + path
        + '"}'
    )


def _uniqueness_outcome(inputs: String, outputs: String) raises -> String:
    var bytes = _bytes(_request(inputs=inputs, expected_outputs=outputs))
    var request = _parse_admitted(bytes)
    try:
        _validate_generic_request(request)
    except error:
        return error.identifier() + ";exit=" + String(error.exit_code())
    return "admitted"


def test_should_refuse_repeated_artifact_name_or_path_when_request_semantics_are_checked() raises:
    # Given: Repeated input and output names and paths, and a control whose
    # input name equals another input's path.
    var output = "[" + _output_declaration("result", "outputs/result.bin") + "]"
    var alpha = _input_declaration("alpha", "alpha.bin")
    var refused = String("invalid_request;exit=2")
    # When: Generic request semantics check each declared artifact list.
    var repeated_input_name = _uniqueness_outcome(
        "[" + alpha + "," + _input_declaration("alpha", "other.bin") + "]",
        output,
    )
    var repeated_input_path = _uniqueness_outcome(
        "[" + alpha + "," + _input_declaration("beta", "alpha.bin") + "]",
        output,
    )
    var repeated_output_name = _uniqueness_outcome(
        "[" + alpha + "]",
        "["
        + _output_declaration("result", "outputs/first.bin")
        + ","
        + _output_declaration("result", "outputs/second.bin")
        + "]",
    )
    var repeated_output_path = _uniqueness_outcome(
        "[" + alpha + "]",
        "["
        + _output_declaration("first", "outputs/same.bin")
        + ","
        + _output_declaration("second", "outputs/same.bin")
        + "]",
    )
    var name_equals_other_path = _uniqueness_outcome(
        "["
        + _input_declaration("alpha", "beta")
        + ","
        + _input_declaration("beta", "gamma")
        + "]",
        output,
    )
    # Then: Each repeat is the usage refusal; names and paths never mix.
    assert_equal(repeated_input_name, refused, "repeated_input_name")
    assert_equal(repeated_input_path, refused, "repeated_input_path")
    assert_equal(repeated_output_name, refused, "repeated_output_name")
    assert_equal(repeated_output_path, refused, "repeated_output_path")
    assert_equal(name_equals_other_path, "admitted", "name_equals_other_path")


@fieldwise_init
struct _LeafCase(ImplicitlyCopyable):
    var case_id: String
    var role: String
    var declared_role: String
    var content: String
    var byte_count_delta: Int
    var declared_sha256: String
    var refusal: String
    var exit_code: Int32


def _leaf_cases(role: String) -> List[_LeafCase]:
    # An empty declared digest means the true digest of the content.
    var canonical = String('{"a":true}')
    return [
        _LeafCase(
            role + ":canonical_control", role, role, canonical, 0, "", "", 0
        ),
        _LeafCase(
            role + ":wrong_role",
            role,
            "parameters",
            canonical,
            0,
            "",
            "invalid_" + role + "_input_role",
            2,
        ),
        _LeafCase(
            role + ":digest_mismatch",
            role,
            role,
            canonical,
            0,
            String("0") * 64,
            "invalid_" + role + "_input_snapshot",
            4,
        ),
        _LeafCase(
            role + ":size_mismatch",
            role,
            role,
            canonical,
            1,
            "",
            "invalid_" + role + "_input_snapshot",
            4,
        ),
        _LeafCase(
            role + ":noncanonical_json",
            role,
            role,
            '{ "a":true}',
            0,
            "",
            role + "_requires_exact_canonical_json",
            4,
        ),
    ]


def _leaf_payload(leaf: _LeafCase) raises -> RunnerInputPayload:
    var bytes = _bytes(leaf.content)
    var digest = leaf.declared_sha256
    if digest == "":
        digest = _sha256_hex(bytes)
    var byte_count = String(len(bytes) + leaf.byte_count_delta)
    return RunnerInputPayload(
        ArtifactReference(
            leaf.declared_role,
            "kamerton:engine_protocol:1.0",
            "application/json",
            leaf.declared_role + ".json",
            byte_count,
            digest,
        ),
        bytes^,
    )


def test_should_name_role_and_exit_code_when_selection_leaf_is_refused() raises:
    # Given: Freeze and reset leaves: a canonical control and four mutations each.
    var leaves = List[_LeafCase]()
    for role in ["freeze_selection", "reset_selection"]:
        for leaf in _leaf_cases(role):
            leaves.append(leaf)
    for leaf in leaves:
        var payload = _leaf_payload(leaf)
        var refusal = String()
        var exit_code = Int32(0)
        # When: The shared selection-leaf admission authenticates the leaf.
        try:
            _ = admit_selection_leaf(payload, leaf.role)
        except error:
            refusal = error.message()
            exit_code = error.exit_code()
        # Then: The control is admitted; each mutation names its role and exit code.
        assert_equal(refusal, leaf.refusal, leaf.case_id)
        assert_equal(exit_code, leaf.exit_code, leaf.case_id)
    assert_equal(len(leaves), 10)


def _checkpoint_output(
    name: String, contract_id: String, media_type: String
) -> OutputDeclaration:
    return OutputDeclaration(name, contract_id, media_type, "outputs/" + name)


def _four_checkpoint_outputs() -> List[OutputDeclaration]:
    var tensor_contract = String("kamerton:tensorpack:1.0")
    var tensor_media = String("application/vnd.kamerton.tensorpack.v1")
    var state_contract = String("kamerton:optimizer_state:1.0")
    var json_media = String("application/json")
    return [
        _checkpoint_output("next_parameters", tensor_contract, tensor_media),
        _checkpoint_output("next_optimizer_state", state_contract, json_media),
        _checkpoint_output(
            "next_optimizer_state_tensorpack", tensor_contract, tensor_media
        ),
        _checkpoint_output(
            "next_neuron_reset_ledger", state_contract, json_media
        ),
    ]


def _checkpoint_output_refusal(
    outputs: List[OutputDeclaration],
    count_refusal: String,
    missing_prefix: String,
    include_reset_event: Bool,
) raises -> Tuple[Int32, String]:
    var request = _parse_admitted(_bytes(_request()))
    request._expected_outputs = outputs.copy()
    try:
        require_training_checkpoint_outputs(
            request, count_refusal, missing_prefix, include_reset_event
        )
    except error:
        return (error.exit_code(), error.message())
    return (Int32(0), String("not_refused"))


def test_should_validate_roles_before_missing_output_when_four_checkpoint_outputs_are_checked() raises:
    # Given: Four-output checkpoint requests replacing next_parameters with an unknown role,
    # duplicating a valid role, or mismatching a declaration contract.
    var unknown_role_outputs = _four_checkpoint_outputs()
    unknown_role_outputs[0] = _checkpoint_output(
        "unexpected_role",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    )
    var missing_role_outputs = _four_checkpoint_outputs()
    missing_role_outputs[1] = missing_role_outputs[0]
    var bad_contract_outputs = _four_checkpoint_outputs()
    bad_contract_outputs[0] = _checkpoint_output(
        "next_parameters", "kamerton:optimizer_state:1.0", "application/json"
    )
    # When: The shared checkpoint output validator inspects each four-output list.
    var unknown = _checkpoint_output_refusal(
        unknown_role_outputs,
        "apply_optimizer_requires_four_outputs",
        "missing_apply_optimizer_output:",
        False,
    )
    var missing = _checkpoint_output_refusal(
        missing_role_outputs,
        "apply_optimizer_requires_four_outputs",
        "missing_apply_optimizer_output:",
        False,
    )
    var bad_contract = _checkpoint_output_refusal(
        bad_contract_outputs,
        "apply_optimizer_requires_four_outputs",
        "missing_apply_optimizer_output:",
        False,
    )
    # Then: Declaration role/contract validation takes precedence before missing-role reporting.
    assert_equal(unknown[0], Int32(2))
    assert_equal(unknown[1], "unknown_training_output_role")
    assert_equal(missing[0], Int32(2))
    assert_equal(
        missing[1], "missing_apply_optimizer_output:next_optimizer_state"
    )
    assert_equal(bad_contract[0], Int32(2))
    assert_equal(bad_contract[1], "training_output_contract_or_media_mismatch")


def test_should_report_missing_role_before_contract_when_five_reset_outputs_are_checked() raises:
    # Given: Five-output reset requests where next_parameters is replaced by an unknown role
    # or where all five roles exist but neuron_reset_event carries the wrong contract.
    var missing_role_outputs = _four_checkpoint_outputs()
    missing_role_outputs[0] = _checkpoint_output(
        "unexpected_role",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    )
    missing_role_outputs.append(
        _checkpoint_output(
            "neuron_reset_event",
            "kamerton:engine_protocol:1.0",
            "application/json",
        )
    )
    var bad_event_contract_outputs = _four_checkpoint_outputs()
    bad_event_contract_outputs.append(
        _checkpoint_output(
            "neuron_reset_event",
            "kamerton:optimizer_state:1.0",
            "application/json",
        )
    )
    # When: The shared checkpoint output validator inspects each five-output reset list.
    var missing = _checkpoint_output_refusal(
        missing_role_outputs,
        "reset_requires_five_outputs",
        "missing_reset_output:",
        True,
    )
    var bad_event = _checkpoint_output_refusal(
        bad_event_contract_outputs,
        "reset_requires_five_outputs",
        "missing_reset_output:",
        True,
    )
    # Then: Required-role presence takes precedence before contract validation on reset outputs.
    assert_equal(missing[0], Int32(2))
    assert_equal(missing[1], "missing_reset_output:next_parameters")
    assert_equal(bad_event[0], Int32(2))
    assert_equal(bad_event[1], "invalid_neuron_reset_event_output_contract")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
