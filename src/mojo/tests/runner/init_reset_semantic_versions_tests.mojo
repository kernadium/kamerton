"""Current uniform init/reset metadata controls; no engine or retained-golden claims."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialRequest,
)
from kamerton_mojo.optimizer.reset.reset_types import OptimizerResetSelection
from kamerton_mojo.runner.native.native_snapshot_context import (
    actual_consumed_versions,
)
from tests.runner.init_reset_semantic_test_support import (
    _context,
    _prng_id,
    _initial_bytes,
    _initial_refusal,
    _event_bytes,
    _event_refusal,
    _keys,
    _canonical_record,
    _private_refusal,
)


def test_should_emit_exact_uniform_maps_when_current_initialization_record_is_encoded() raises:
    # Given: Current compiled meanings and a device-free literal artifact reference.
    var bytes = _initial_bytes()
    var source = String(from_utf8=bytes)
    # When: The actual encoder and authenticated decoder process the current record.
    var refusal = _initial_refusal(source)
    # Then: The unchanged format ID carries precisely the uniform3/3/1 maps.
    assert_equal(refusal, "")
    assert_equal(_canonical_record(source), source)
    assert_equal('"contract_id":"kamerton:initialization:1.0"' in source, True)
    assert_equal('"parameter_seed":"0xffffffffffffffff"' in source, True)
    assert_equal("prng_decision" in source, False)
    assert_equal(
        _keys(
            source,
            "spec_versions",
            ["graph", "initialization", "parameter_roles"],
        ),
        True,
    )
    assert_equal(
        _keys(
            source,
            "file_format_versions",
            ["configuration", "initialization_record", "tensorpack"],
        ),
        True,
    )
    assert_equal(_keys(source, "protocol_versions", ["engine"]), True)


def test_should_refuse_authenticated_map_mutations_when_initialization_record_is_current() raises:
    # Given: Current bytes with independently reauthenticated map/value mutations.
    var source = String(from_utf8=_initial_bytes())
    var versions = _context()
    var old = source.replace(
        ',"file_format_versions":' + versions.file_format_versions, ""
    )
    old = old.replace(',"protocol_versions":' + versions.protocol_versions, "")
    old = old.replace(
        ',"spec_versions":' + versions.spec_versions,
        ',"prng_decision":{"decision_id":"PRNG-001","revision":4,"sha256":"'
        + String("e") * 64
        + '"}',
    )
    var missing = source.replace(
        ',"protocol_versions":' + versions.protocol_versions, ""
    )
    var unknown = source.replace(
        '"graph":', '"extra_unknown":"unit_extra_v1","graph":'
    )
    var changed = source.replace(
        '"initialization":"h_fanin_d1_v1"', '"initialization":"unit_changed_v1"'
    )
    # When: Correct hashes admit each mutated snapshot to the same sole decoder.
    var old_refusal = _initial_refusal(old)
    var missing_refusal = _initial_refusal(missing)
    var unknown_refusal = _initial_refusal(unknown)
    var changed_refusal = _initial_refusal(changed)
    # Then: Old/missing shapes and wrong meanings fail, with no compatibility branch.
    assert_equal(
        old != source
        and missing != source
        and unknown != source
        and changed != source,
        True,
    )
    assert_equal(old_refusal, "syntax")
    assert_equal(missing_refusal, "syntax")
    assert_equal(unknown_refusal, "semantic")
    assert_equal(changed_refusal, "semantic")


def test_should_bind_uniform_reset_maps_and_other_hashes_when_current_event_round_trips() raises:
    # Given: A literal reset event with exact opaque state/action/slice hashes.
    var source = String(from_utf8=_event_bytes())
    # When: The current encoder and authenticated event admission join those bytes.
    var refusal = _event_refusal(source)
    # Then: The same event-v1 ID carries exact6/8/1 maps without replacing its other identities.
    assert_equal(refusal, "")
    assert_equal(_canonical_record(source), source)
    assert_equal('"schema":"kamerton.neuron-reset-event/v1"' in source, True)
    assert_equal("decision_sha256" in source, False)
    assert_equal(
        '"action_identity_sha256":"' + String("a") * 64 + '"' in source, True
    )
    assert_equal(
        '"post_parameter_generation_id":"' + String("d") * 64 + '"' in source,
        True,
    )
    assert_equal(
        _keys(
            source,
            "spec_versions",
            [
                "graph",
                "initialization",
                "neuron_reset_prng",
                "optimizer_age",
                "parameter_roles",
                "update_cohorts",
            ],
        ),
        True,
    )
    assert_equal(
        _keys(
            source,
            "file_format_versions",
            [
                "configuration",
                "initialization_record",
                "neuron_reset_event",
                "neuron_reset_generation_ledger",
                "optimizer_fp32",
                "optimizer_q8",
                "optimizer_state",
                "tensorpack",
            ],
        ),
        True,
    )
    assert_equal(_keys(source, "protocol_versions", ["engine"]), True)


def test_should_refuse_authenticated_old_or_changed_maps_when_reset_event_is_admitted() raises:
    # Given: A valid event and old, missing, unknown and changed-used variants.
    var source = String(from_utf8=_event_bytes())
    var versions = _context(True)
    var old = source.replace(
        ',"file_format_versions":' + versions.file_format_versions,
        ',"decision_sha256":{"OPT-AGE-001":"'
        + String("c") * 64
        + '","PRNG-001":"'
        + String("e") * 64
        + '"}',
    )
    old = old.replace(',"protocol_versions":' + versions.protocol_versions, "")
    old = old.replace(',"spec_versions":' + versions.spec_versions, "")
    var missing = source.replace(
        ',"protocol_versions":' + versions.protocol_versions, ""
    )
    var unknown = source.replace(
        '"graph":', '"extra_unknown":"unit_extra_v1","graph":'
    )
    var changed = source.replace(
        '"neuron_reset_prng":"philox4x32_10_explicit_neuron_reset_v1"',
        '"neuron_reset_prng":"unit_changed_v1"',
    )
    # When: All artifact hashes/counts are independently updated before admission.
    var old_refusal = _event_refusal(old)
    var missing_refusal = _event_refusal(missing)
    var unknown_refusal = _event_refusal(unknown)
    var changed_refusal = _event_refusal(changed)
    # Then: No old shape, inferred member or changed semantic meaning reaches reset reconstruction.
    assert_equal(
        old != source
        and missing != source
        and unknown != source
        and changed != source,
        True,
    )
    assert_equal(old_refusal, "4:incomplete_or_unknown_snapshot_json_object")
    assert_equal(
        missing_refusal, "4:incomplete_or_unknown_snapshot_json_object"
    )
    assert_equal(unknown_refusal, "4:retained_reset_semantic_versions_mismatch")
    assert_equal(changed_refusal, "4:retained_reset_semantic_versions_mismatch")


def test_should_reject_private_fingerprint_tokens_when_reset_material_context_is_current() raises:
    # Given: The actual neutral PRNG law ID and a lower-layer material request.
    var versions = _context(True)
    var identity = _prng_id(versions)
    var request = OptimizerResetMaterialRequest(
        "kamerton:configuration:1.0",
        String("a") * 64,
        String("b") * 64,
        "0x0000000000000000",
        String("c") * 64,
        List[OptimizerResetSelection](),
        identity,
        versions,
    )
    var changed = request.copy()
    changed._prng_semantics_id = String("e") * 64
    # When: Private law admission and exact request echo compare the obsolete digest.
    var valid = _private_refusal(versions, identity)
    var refused = _private_refusal(versions, changed.prng_semantics_id())
    var matched: Bool
    try:
        matched = request.matches(changed)
    except _:
        raise Error("semantic_material_echo_comparison_failed")
    # Then: The real law is retained and no revision/digest token can substitute for it.
    assert_equal(identity, "philox4x32_10_explicit_neuron_reset_v1")
    assert_equal(valid, "")
    assert_equal(refused, "invalid_reset_authority")
    assert_equal(matched, False)


def test_should_preserve_record_subset_when_known_unconsumed_build_meanings_change() raises:
    # Given: Actual family-owned build maps, not a blindly inherited full-core vector.
    var actual: RecordConsumedVersions
    try:
        var captured = actual_consumed_versions()
        actual = RecordConsumedVersions(
            captured.spec_versions,
            captured.file_format_versions,
            captured.protocol_versions,
        )
    except _:
        raise Error("semantic_build_maps_unavailable")
    var changed = RecordConsumedVersions(
        actual.spec_versions.replace(
            "cohort_bias_correction_freeze_reset_v1", "unit_unused_changed_v1"
        ),
        actual.file_format_versions.replace(
            "activation_cache_v1", "unit_unused_changed_v1"
        ),
        actual.protocol_versions,
    )
    var original: RecordConsumedVersions
    var projected: RecordConsumedVersions
    # When: Both actual and changed-unused contexts project the mandatory initialization keyset.
    try:
        original = actual.initialization()
        projected = changed.initialization()
    except _:
        raise Error("semantic_initialization_projection_failed")
    # Then: No unrelated build meaning becomes part of the uniform initialization record.
    assert_equal(original.same(projected), True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
