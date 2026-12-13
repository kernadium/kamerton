"""Device-free typed outcome controls; these literals are not runtime evidence."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityAssessment,
    MaxGpuCapabilityDisposition,
    MaxGpuCapabilityQueryError,
    MaxGpuPredicateObservation,
    classify_max_storage_roundtrip,
)
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    unavailable_max_cache_query,
)


def _assessment() -> MaxGpuCapabilityAssessment:
    var observations = List[MaxGpuPredicateObservation]()
    for dtype in ["bf16", "fp16", "fp32"]:
        observations.append(
            MaxGpuPredicateObservation(
                dtype,
                "type_present",
                MaxGpuCapabilityDisposition.supported,
                "test_storage",
                "fixture_only",
            )
        )
        observations.append(
            MaxGpuPredicateObservation(
                dtype,
                "library_accelerated",
                MaxGpuCapabilityDisposition.unknown,
                "test_library",
                "fixture_only",
            )
        )
        observations.append(
            MaxGpuPredicateObservation(
                dtype,
                "native_matrix_core_on_this_device",
                MaxGpuCapabilityDisposition.unknown,
                "test_matrix",
                "fixture_only",
            )
        )
    return MaxGpuCapabilityAssessment(
        "hip",
        Int64(0),
        "fixture_only",
        Optional[Int](),
        observations^,
        unavailable_max_cache_query(),
    )


def _explicit_complete_schema_assessment() -> MaxGpuCapabilityAssessment:
    # Literal schema outcomes, not a conversion of unknown runtime observations.
    var observations = List[MaxGpuPredicateObservation]()
    for dtype in ["bf16", "fp16", "fp32"]:
        observations.append(
            MaxGpuPredicateObservation(
                dtype,
                "type_present",
                MaxGpuCapabilityDisposition.supported,
                "literal_storage_schema_control",
                "fixture_only",
            )
        )
        for kind in [
            "library_accelerated",
            "native_matrix_core_on_this_device",
        ]:
            observations.append(
                MaxGpuPredicateObservation(
                    dtype,
                    kind,
                    MaxGpuCapabilityDisposition.unsupported,
                    "literal_unsupported_schema_control",
                    "fixture_only",
                )
            )
    return MaxGpuCapabilityAssessment(
        "hip",
        Int64(0),
        "fixture_only",
        Optional[Int](),
        observations^,
        unavailable_max_cache_query(),
    )


def _known_value(disposition: MaxGpuCapabilityDisposition) raises -> Bool:
    try:
        return disposition.value()
    except _:
        raise Error("unexpected_literal_disposition_refusal")


def test_should_refuse_value_access_when_capability_disposition_is_unknown() raises:
    # Given: Unknown, supported and unsupported typed literal dispositions.
    var refusal = String("not_refused")
    # When: The unknown disposition is read as a Boolean value.
    try:
        _ = MaxGpuCapabilityDisposition.unknown.value()
    except error:
        refusal = error.identifier()
    # Then: Unknown refuses and the two known dispositions retain their exact values.
    assert_equal(refusal, "max_capability_observation_unavailable")
    assert_equal(_known_value(MaxGpuCapabilityDisposition.supported), True)
    assert_equal(_known_value(MaxGpuCapabilityDisposition.unsupported), False)


def test_should_retain_independent_unknown_predicates_when_storage_is_present() raises:
    # Given: A schema-only assessment with type presence but unknown library/matrix predicates.
    var assessment = _assessment()
    # When: Validation and complete-observation admission inspect independent predicates.
    try:
        assessment.validate()
    except _:
        raise Error("unexpected_literal_assessment_refusal")
    var refusal = String("not_refused")
    try:
        assessment.require_complete()
    except error:
        refusal = error.identifier()
    # Then: Completeness refuses and storage presence does not fill the unknown predicates.
    assert_equal(refusal, "max_capability_observation_unavailable")
    for index in range(3):
        assert_equal(
            _known_value(assessment.predicates[index * 3].disposition), True
        )
        assert_equal(
            assessment.predicates[index * 3 + 1].disposition
            == MaxGpuCapabilityDisposition.unknown,
            True,
        )
        assert_equal(
            assessment.predicates[index * 3 + 2].disposition
            == MaxGpuCapabilityDisposition.unknown,
            True,
        )


def test_should_reject_when_dtype_and_predicate_kind_tuple_is_duplicated() raises:
    # Given: A schema-only assessment with one duplicated dtype/kind tuple.
    var assessment = _assessment()
    assessment.predicates[4] = assessment.predicates[3]
    var refusal = String("not_refused")
    # When: The assessment validates its closed predicate inventory.
    try:
        assessment.validate()
    except error:
        refusal = error.identifier()
    # Then: The duplicate tuple is invalid observation, not unsupported capability.
    assert_equal(refusal, "max_capability_invalid_observation")


def test_should_reject_when_mandatory_dtype_predicate_is_missing() raises:
    # Given: A schema-only assessment missing its final mandatory predicate.
    var assessment = _assessment()
    _ = assessment.predicates.pop()
    var refusal = String("not_refused")
    # When: The assessment validates its closed inventory.
    try:
        assessment.validate()
    except error:
        refusal = error.identifier()
    # Then: The missing predicate is invalid observation, not unsupported capability.
    assert_equal(refusal, "max_capability_invalid_observation")


def test_should_reject_value_access_when_disposition_variant_is_invalid() raises:
    # Given: A typed disposition carrying the invalid zero variant.
    var refusal = String("not_refused")
    # When: Its Boolean value is requested.
    try:
        _ = MaxGpuCapabilityDisposition(_variant=0).value()
    except error:
        refusal = error.identifier()
    # Then: Invalid observation is refused rather than becoming false.
    assert_equal(refusal, "max_capability_invalid_observation")


def _storage_observation(
    dtype: String, words: List[UInt32]
) raises -> MaxGpuPredicateObservation:
    try:
        return classify_max_storage_roundtrip(dtype, words)
    except error:
        raise Error(
            "unexpected_storage_witness:" + dtype + ":" + error.identifier()
        )


def test_should_retain_raw_storage_witness_when_required_dtype_copy_matches() raises:
    # Given: Schema-only +0/+1/-0 raw copy witnesses, not physical device evidence.
    for dtype in [String("bf16"), "fp32"]:
        var words: List[UInt32] = [0, 0x3F800000, 0x80000000]
        var raw = String("0,1065353216,2147483648")
        if dtype == "bf16":
            words = [0, 0x3F80, 0x8000]
            raw = "0,16256,32768"
        # When: The production completed-witness classifier reads the exact words.
        var result = _storage_observation(dtype, words)
        # Then: True retains the resolving raw witness rather than just a label.
        assert_equal(_known_value(result.disposition), True, dtype)
        assert_equal(result.dtype, dtype, dtype)
        assert_equal(result.predicate_kind, "type_present", dtype)
        assert_equal(
            result.detail_identifier,
            "max_typed_storage_raw_roundtrip_verified:expected="
            + raw
            + ":observed="
            + raw,
            dtype,
        )


def test_should_return_evidenced_false_when_completed_storage_copy_changes_one_bit() raises:
    # Given: Schema-only witnesses whose negative-zero sign bit was lost.
    for dtype in [String("bf16"), "fp32"]:
        var words: List[UInt32] = [0, 0x3F800000, 0]
        var expected = String("0,1065353216,2147483648")
        var observed = String("0,1065353216,0")
        if dtype == "bf16":
            words = [0, 0x3F80, 0]
            expected = "0,16256,32768"
            observed = "0,16256,0"
        # When: The same production classifier compares all raw words after a completed copy.
        var result = _storage_observation(dtype, words)
        # Then: A bound caller can advertise false with the actual mismatching witness.
        assert_equal(_known_value(result.disposition), False, dtype)
        assert_equal(
            result.query_identifier, "max_device_buffer_raw_roundtrip_v1", dtype
        )
        assert_equal(
            result.detail_identifier,
            "max_typed_storage_raw_roundtrip_mismatch:expected="
            + expected
            + ":observed="
            + observed,
            dtype,
        )


def test_should_reject_storage_witness_when_extent_or_word_width_is_invalid() raises:
    # Given: A BF16 word outside its width and a truncated FP32 witness.
    for dtype in [String("bf16"), "fp32"]:
        var words: List[UInt32] = [0, 0x10000, 0x8000]
        if dtype == "fp32":
            words = [0, 0x3F800000]
        var refusal = String("not_refused")
        # When: The completed-witness classifier checks the extent and width.
        try:
            _ = classify_max_storage_roundtrip(dtype, words)
        except error:
            refusal = error.identifier()
        # Then: Malformed evidence is not a capability-negative observation.
        assert_equal(refusal, "max_capability_invalid_observation", dtype)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
