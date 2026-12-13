"""Exact ordinary tensor inventories over the shared native TensorPack codec."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.data_type import TensorView
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.tensor_artifacts import (
    _InputRoleIndex,
    _payload,
    _payload_position,
    decode_tensor_view,
    encode_tensor_view,
)
from kamerton_mojo.runner.types import ArtifactReference
from tests.byte_support import _bytes
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.tensor_view_support import _contiguous, _data_type, _fp32_bits, _view


def _encode(name: String, view: TensorView) raises -> List[UInt8]:
    try:
        return encode_tensor_view(name, view)
    except error:
        raise Error("unexpected_tensor_encoding_refusal:" + error.message())


def _input(bytes: List[UInt8], digest: String) -> RunnerInputPayload:
    return RunnerInputPayload(
        ArtifactReference(
            "input",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "input.stpk",
            String(len(bytes)),
            digest,
        ),
        bytes.copy(),
    )


def _decode(
    payload: RunnerInputPayload, dimensions: List[UInt64]
) raises -> TensorView:
    try:
        return decode_tensor_view(payload, "input", dimensions, "fp32")
    except error:
        raise Error("unexpected_tensor_decoding_refusal:" + error.message())


def _role_inputs(roles: List[String]) -> List[RunnerInputPayload]:
    var inputs = List[RunnerInputPayload]()
    for role in roles:
        var bytes = _bytes(role)
        var byte_count = String(len(bytes))
        inputs.append(
            RunnerInputPayload(
                ArtifactReference(
                    role,
                    "kamerton:tensorpack:1.0",
                    "application/vnd.kamerton.tensorpack.v1",
                    role + ".stpk",
                    byte_count,
                    String("0") * 64,
                ),
                bytes^,
            )
        )
    return inputs^


def _lookup_outcome(
    inputs: List[RunnerInputPayload], role: String, indexed: Bool
) -> String:
    """The position found, or the refusal and its exit code, as one line."""
    try:
        var position: Int
        if indexed:
            var index = _InputRoleIndex(inputs)
            position = index.position(inputs, role)
        else:
            position = _payload_position(inputs, role)
        return "position=" + String(position)
    except error:
        return (
            "refusal=" + error.message() + ";exit=" + String(error.exit_code())
        )


def _assert_lookup(
    case_id: String, roles: List[String], role: String, expected: String
) raises:
    var inputs = _role_inputs(roles)
    assert_equal(_lookup_outcome(inputs, role, False), expected, case_id)
    assert_equal(_lookup_outcome(inputs, role, True), expected, case_id)


def test_should_resolve_or_refuse_alike_when_scan_and_role_index_look_up_a_role() raises:
    # Given: Found, unique-beside-a-repeat, repeated and absent lookup rows.
    var steps: List[String] = [
        "parameters",
        "step_00000000_input",
        "step_00000001_input",
    ]
    var repeated: List[String] = [
        "freeze_selection",
        "step_00000000_input",
        "freeze_selection",
    ]
    var single: List[String] = ["parameters"]
    # When: The one-off scan and the per-invocation index resolve each row.
    # Then: Both give the same position, or the same refusal and exit class.
    _assert_lookup("found", steps, "step_00000001_input", "position=2")
    _assert_lookup(
        "unique_beside_repeat", repeated, "step_00000000_input", "position=1"
    )
    _assert_lookup(
        "repeated",
        repeated,
        "freeze_selection",
        "refusal=duplicate_artifact_role:freeze_selection;exit=2",
    )
    _assert_lookup(
        "absent",
        single,
        "step_00000000_input",
        "refusal=missing_artifact_role:step_00000000_input;exit=2",
    )


def test_should_return_declared_payload_when_one_off_lookup_finds_role() raises:
    # Given: Three inputs whose bytes spell their own declared roles.
    var roles: List[String] = [
        "parameters",
        "step_00000000_input",
        "step_00000001_input",
    ]
    var inputs = _role_inputs(roles)
    var payload: RunnerInputPayload
    # When: A one-off lookup resolves the second step's input role.
    try:
        payload = _payload(inputs, "step_00000001_input")
    except error:
        raise Error("unexpected_input_role_refusal:" + error.message())
    # Then: The one payload declared under that role is returned unchanged.
    assert_equal(payload.reference().name(), "step_00000001_input")
    assert_equal(payload.bytes(), _bytes("step_00000001_input"))


def test_should_refuse_other_list_when_role_index_was_built_from_different_inputs() raises:
    # Given: An index built from three inputs and a different one-input list.
    var built_from: List[String] = [
        "parameters",
        "step_00000000_input",
        "step_00000001_input",
    ]
    var other: List[String] = ["parameters"]
    var index = _InputRoleIndex(_role_inputs(built_from))
    var message = String()
    var exit_code = Int32(0)
    # When: The index is asked for a role in the other list.
    try:
        _ = index.position(_role_inputs(other), "parameters")
    except error:
        message = error.message()
        exit_code = error.exit_code()
    # Then: The mismatch is a usage refusal rather than a wrong position.
    assert_equal(message, "input_role_index_list_mismatch")
    assert_equal(exit_code, Int32(2))


def test_should_preserve_exact_logical_bits_when_strided_input_is_encoded() raises:
    # Given: A strided FP32 view with two real words and excluded sentinel storage.
    var view = _view(
        _fp32_bits([99, 2, 99, -3]),
        [UInt64(1), UInt64(2)],
        [UInt64(4), UInt64(2)],
        1,
        [UInt8(0), UInt8(1)],
        [UInt8(0), UInt8(1)],
        _data_type("fp32"),
    )
    var expected = _contiguous(
        _fp32_bits([2, -3]), [UInt64(1), UInt64(2)], _data_type("fp32")
    )
    # When: Existing TensorPack serialization traverses the exact logical words, with no conversion.
    var bytes = _encode("input", view)
    var actual = _decode(_input(bytes, _hash(bytes)), [UInt64(1), UInt64(2)])
    # Then: Canonical bytes and retained storage words equal the independently contiguous source.
    assert_equal(bytes, _encode("input", expected))
    assert_equal(actual.storage_bits(), expected.storage_bits())


def test_should_reject_before_inventory_when_tensor_artifact_identity_is_wrong() raises:
    # Given: One canonical input TensorPack and a wrong declared digest.
    var view = _contiguous(
        _fp32_bits([2]), [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    var bytes = _encode("input", view)
    var payload = _input(bytes, String("0") * 64)
    var code = Int32(-1)
    # When: The decoder authenticates bytes before accepting their tensor inventory.
    try:
        _ = decode_tensor_view(payload, "input", [UInt64(1), UInt64(1)], "fp32")
    except error:
        code = error.exit_code()
    # Then: The current format/artifact class is exit four, not capability refusal or caller math error.
    assert_equal(code, Int32(4))


def test_should_reject_inventory_when_tensor_shape_is_not_declared_shape() raises:
    # Given: Valid authenticated single-input bytes with an adjacent declared-shape mutation.
    var view = _contiguous(
        _fp32_bits([2]), [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    var bytes = _encode("input", view)
    var payload = _input(bytes, _hash(bytes))
    var code = Int32(-1)
    # When: Exact authentication succeeds and inventory admission sees the mismatch.
    try:
        _ = decode_tensor_view(payload, "input", [UInt64(1), UInt64(2)], "fp32")
    except error:
        code = error.exit_code()
    # Then: Valid bytes with a wrong operation shape are a configuration error, not a format error.
    assert_equal(code, Int32(2))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
