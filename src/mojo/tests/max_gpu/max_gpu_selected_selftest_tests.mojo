"""Request/selection refusal before existing MAX selftest collection begins."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu import (
    execute_private_mapped_max_gpu_selftest,
    execute_private_selected_max_gpu_selftest,
)
from tests.max_gpu.max_gpu_portable_state_tests import _request, _inputs


def test_should_refuse_selftest_when_selected_device_mapping_is_unobserved() raises:
    # Given: The selected HIP ordinal has no authenticated observed mapping.
    var request = _request(False, "fp32")
    var inputs = List[RunnerInputPayload]()
    var refusal = String("not_refused")
    # When: Selected MAX selftest preflight authenticates that device selection.
    try:
        _ = execute_private_selected_max_gpu_selftest(
            request,
            inputs,
            "/unread-fixture-root",
            PrivateMaxGpuDeviceSelection(0, "hip", False, False),
        )
    except error:
        refusal = error.message()
    # Then: Mapping refusal occurs before selftest collection or fixture reads.
    assert_equal(refusal, "max_selected_device_mapping_not_implemented")


def test_should_refuse_selftest_when_selected_api_is_not_hip() raises:
    # Given: The selected ordinal advertises CUDA rather than the admitted HIP API.
    var request = _request(False, "fp32")
    var inputs = List[RunnerInputPayload]()
    var refusal = String("not_refused")
    # When: Selected MAX selftest preflight authenticates that device selection.
    try:
        _ = execute_private_selected_max_gpu_selftest(
            request,
            inputs,
            "/unread-fixture-root",
            PrivateMaxGpuDeviceSelection(0, "cuda", True, False),
        )
    except error:
        refusal = error.message()
    # Then: The selected API is refused before selftest collection.
    assert_equal(refusal, "max_selected_device_mapping_not_implemented")


def test_should_refuse_selected_selftest_when_request_verb_is_not_selftest() raises:
    # Given: A valid bf16 nonselftest request has authenticated inputs.
    var request = _request(False, "bf16")
    var inputs = _inputs(request)
    var refusal = String("not_refused")
    # When: Selected MAX selftest admission checks the requested verb.
    try:
        _ = execute_private_selected_max_gpu_selftest(
            request,
            inputs,
            "/unread-fixture-root",
            PrivateMaxGpuDeviceSelection(0, "hip", True, False),
        )
    except error:
        refusal = error.message()
    # Then: The verb refusal wins before fixture reads.
    assert_equal(refusal, "max_selftest_verb_required")


def test_should_refuse_mapped_selftest_when_request_verb_is_not_selftest() raises:
    # Given: A valid fp32 nonselftest request has authenticated inputs.
    var request = _request(False, "fp32")
    var refusal = String("not_refused")
    # When: Mapped MAX selftest admission checks the requested verb.
    try:
        _ = execute_private_mapped_max_gpu_selftest(
            request, _inputs(request), "/unread-fixture-root"
        )
    except error:
        refusal = error.message()
    # Then: The verb refusal wins before a fresh device mapping query.
    assert_equal(refusal, "max_selftest_verb_required")


def test_should_refuse_mapped_selftest_when_authenticated_input_bytes_change() raises:
    # Given: Input bytes change after the fp32 request authenticates its inputs.
    var request = _request(False, "fp32")
    var inputs = _inputs(request)
    inputs[0]._bytes[0] ^= UInt8(1)
    var code = Int32(-1)
    # When: Mapped MAX selftest admission rechecks the retained input snapshot.
    try:
        _ = execute_private_mapped_max_gpu_selftest(
            request, inputs, "/unread-fixture-root"
        )
    except error:
        code = error.exit_code()
    # Then: Authentication fails before a fresh device mapping query.
    assert_equal(code, Int32(4))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
