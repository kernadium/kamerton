"""Host-only visibility framing controls, not GPU enumeration or acceptance."""

from std.testing import assert_equal, TestSuite
from std.ffi import external_call
from kamerton_mojo.runner.device.visibility_mapping import (
    _same_max_visibility,
    _max_visibility_environment,
    _validate_visible_device_count,
    capture_private_max_gpu_visibility_mapping,
)
from tests.ordinary.ordinary_initialization_tests import _init_request
from tests.runner.runner_dispatch_test_support import _parse


def test_should_distinguish_unset_from_empty_when_visibility_environment_is_captured() raises:
    # Given: Private process-local fixture environment names, one empty and one absent.
    # Private process-local fixture names, not the actual visibility controls.
    var suffix = String(external_call["getpid", Int32]())
    var empty_name = "KAMERTON_MAX_VISIBILITY_TEST_EMPTY_" + suffix
    var absent_name = "KAMERTON_MAX_VISIBILITY_TEST_UNSET_" + suffix
    var value = String("")
    var status = external_call["setenv", Int32](
        empty_name.as_c_string_span().ptr(),
        value.as_c_string_span().ptr(),
        Int32(1),
    )
    assert_equal(status, Int32(0))
    var empty: Optional[String]
    var absent: Optional[String]
    # When: The visibility reader captures both exact presence/value pairs.
    try:
        empty = _max_visibility_environment(empty_name)
        absent = _max_visibility_environment(absent_name)
    except error:
        _ = external_call["unsetenv", Int32](
            empty_name.as_c_string_span().ptr()
        )
        raise Error("visibility_fixture_unavailable:" + error.message())
    status = external_call["unsetenv", Int32](
        empty_name.as_c_string_span().ptr()
    )
    assert_equal(status, Int32(0))
    # Then: Present-empty differs from absent after the fixture environment is cleaned.
    assert_equal(Bool(empty), True)
    assert_equal(empty.value(), "")
    assert_equal(Bool(absent), False)


def test_should_refuse_when_visibility_presence_raw_values_or_inventory_changes() raises:
    # Given: Equal five-slot absent visibility captures and independent copies.
    # When: Presence, raw bytes and slot count are changed separately.
    # Then: Each adjacent mutation breaks exact visibility equality.
    var values = List[Optional[String]]()
    for _ in range(5):
        values.append(Optional[String]())
    var changed = values.copy()
    assert_equal(_same_max_visibility(values, changed), True)
    changed[0] = Optional(String(""))
    assert_equal(_same_max_visibility(values, changed), False)
    changed[0] = Optional(String("0"))
    assert_equal(_same_max_visibility(values, changed), False)
    changed = values.copy()
    changed.resize(4, Optional[String]())
    assert_equal(_same_max_visibility(values, changed), False)


def test_should_refuse_before_enumeration_when_request_selects_cpu() raises:
    # Given: An ordinary initialization request selecting CPU rather than MAX.
    var request = _parse(_init_request(False))
    var refusal = String("not_refused")
    # When: The private visibility capture checks selected execution.
    try:
        _ = capture_private_max_gpu_visibility_mapping(request)
    except error:
        refusal = error.message()
    # Then: Selection refusal occurs before any runtime enumeration.
    assert_equal(refusal, "max_selected_execution_not_implemented")


@fieldwise_init
struct _NonpositiveCountCase(ImplicitlyCopyable):
    var case_id: String
    var visible_count: Int


def test_should_refuse_absent_gpu_when_visible_device_count_is_nonpositive() raises:
    # Given: Zero and negative visible GPU counts reported by enumeration.
    var cases = [
        _NonpositiveCountCase("zero_visible_devices", 0),
        _NonpositiveCountCase("negative_visible_device_count", -1),
    ]
    for row in cases:
        var refusal = String("not_refused")
        var unimplemented = False
        # When: The startup GPU count validator checks the non-positive count.
        try:
            _ = _validate_visible_device_count(row.visible_count)
        except error:
            refusal = error.message()
            unimplemented = error.is_unimplemented()
        # Then: It refuses with the absent-GPU identifier and unimplemented class.
        assert_equal(unimplemented, True, row.case_id)
        assert_equal(
            refusal, "no_compatible_hip_gpu_device_visible", row.case_id
        )


def test_should_refuse_multi_gpu_when_visible_device_count_exceeds_one() raises:
    # Given: More than one visible GPU before multi-device mapping exists.
    var visible_count = 2
    var refusal = String("not_refused")
    var unimplemented = False
    # When: The startup GPU count validator checks the multi-device count.
    try:
        _ = _validate_visible_device_count(visible_count)
    except error:
        refusal = error.message()
        unimplemented = error.is_unimplemented()
    # Then: It refuses with the single-visible-device mapping requirement.
    assert_equal(unimplemented, True)
    assert_equal(refusal, "max_single_visible_device_mapping_required")


def test_should_accept_single_gpu_when_visible_device_count_is_one() raises:
    # Given: Exactly one visible GPU reported by enumeration.
    var visible_count = 1
    var accepted: Int
    # When: The startup GPU count validator checks the single-device count.
    try:
        accepted = _validate_visible_device_count(visible_count)
    except error:
        raise Error(error.message())
    # Then: It admits the single visible GPU count unchanged.
    assert_equal(accepted, 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
