"""Focused BF16/FP32 owner queries; FP16 remains outside required answers."""

from std.testing import assert_equal, TestSuite
from max.gpu.host import DeviceContext
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityAssessment,
    MaxGpuCapabilityDisposition,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    MaxGpuCapabilityProvider,
    open_max_gpu_device_context,
)
from kamerton_mojo.runner.native.native_paths import native_environment
from kamerton_mojo.runner.capability.max_gpu_capability_preparation import (
    _private_max_predicate_binding,
    _private_max_unsupported_reason,
)
from kamerton_mojo.runner.device.target_tuple import (
    encode_private_max_gpu_target_tuple,
)
from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    MaxGpuTopologyObservation,
    validate_max_gpu_topology,
)
from kamerton_mojo.runner.capability.max_gpu_cache_evidence import (
    encode_private_max_cache_observation,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.capability.max_gpu_link_evidence import (
    capture_max_gpu_link_closure,
    encode_max_gpu_link_closure,
)
from kamerton_mojo.runner.capability.max_gpu_compiled_non_use import (
    capture_max_gpu_compiled_non_use,
)


def _query(context: DeviceContext) raises -> MaxGpuCapabilityAssessment:
    try:
        var facts = MaxGpuCapabilityProvider(0, "hip").query(context)
        facts.validate()
        return facts^
    except error:
        raise Error("unexpected_max_query:" + error.identifier())


def _print_selected_query(
    facts: MaxGpuCapabilityAssessment, topology: List[MaxGpuTopologyObservation]
) raises:
    var owner_bytes: List[UInt8]
    try:
        owner_bytes = encode_private_max_gpu_target_tuple(
            facts.api, facts.ordinal, facts.name
        )
    except error:
        raise Error("actual_max_owner_capture_failed:" + error.message())
    print("ACTUAL_MAX_OWNER", String(from_utf8=owner_bytes))
    assert_equal(len(topology), 9)
    for index in range(9):
        ref fact = topology[index]
        var scalar = String("unknown")
        if fact.scalar:
            scalar = String(fact.scalar.value())
        print(
            "ACTUAL_TOPOLOGY_SLOT",
            fact.slot_identifier,
            "query=",
            fact.query_identifier,
            "scope=",
            fact.observation_scope,
            "value=",
            scalar,
            "reported=",
            Bool(fact.scalar),
            "not_exposed=",
            Bool(fact.non_exposure_reason),
        )
    for observation in facts.predicates:
        var disposition = String("unknown")
        if observation.disposition == MaxGpuCapabilityDisposition.supported:
            disposition = "supported"
        elif observation.disposition == MaxGpuCapabilityDisposition.unsupported:
            disposition = "unsupported"
        print(
            "ACTUAL_DTYPE_QUERY",
            observation.dtype,
            observation.predicate_kind,
            "query=",
            observation.query_identifier,
            "outcome=",
            disposition,
            "detail=",
            observation.detail_identifier,
        )
    var cache_bytes: List[UInt8]
    try:
        cache_bytes = canonical(
            encode_private_max_cache_observation(facts.cache_query)
        )
    except error:
        raise Error("actual_cache_evidence_capture_failed:" + error.message())
    print("ACTUAL_CACHE_OBSERVATION", String(from_utf8=cache_bytes))


def _selected_query() raises -> MaxGpuCapabilityAssessment:
    var facts: MaxGpuCapabilityAssessment
    var topology: List[MaxGpuTopologyObservation]
    var cache_failure = String("")
    try:
        var selected = MaxGpuCapabilityProvider(
            0, "hip"
        ).query_selected_device()
        facts = selected.facts.copy()
        topology = selected.topology.copy()
        if facts.cache_query.failure_stage:
            cache_failure = ":" + facts.cache_query.failure_stage.value()
        facts.validate()
        validate_max_gpu_topology(topology, True)
    except error:
        raise Error(
            "unexpected_selected_max_query:"
            + error.identifier()
            + cache_failure
        )
    _print_selected_query(facts, topology)
    var closure = capture_max_gpu_link_closure()
    var closure_bytes: List[UInt8]
    try:
        closure_bytes = canonical(encode_max_gpu_link_closure(closure))
    except error:
        raise Error("actual_link_evidence_capture_failed:" + error.message())
    print("ACTUAL_POST_OWNER_LINK_EVIDENCE", String(from_utf8=closure_bytes))
    var proof = capture_max_gpu_compiled_non_use(closure)
    print(
        "ACTUAL_COMPILED_PROOF_ADMISSION",
        proof.failure_stage.value() if proof.failure_stage else String(
            "qualified"
        ),
    )
    return facts^


def _supported_value(disposition: MaxGpuCapabilityDisposition) raises -> Bool:
    try:
        return disposition.value()
    except error:
        raise Error("unexpected_max_predicate_value:" + error.identifier())


def _binding(facts: MaxGpuCapabilityAssessment, index: Int) raises -> String:
    try:
        return _private_max_predicate_binding(facts.predicates[index])
    except error:
        raise Error("unexpected_max_predicate_binding:" + error.message())


def _reason(kind: String) raises -> String:
    try:
        return _private_max_unsupported_reason(kind)
    except error:
        raise Error("unexpected_max_predicate_reason:" + error.message())


def _tuple(ordinal: Int64) raises -> List[UInt8]:
    try:
        return encode_private_max_gpu_target_tuple(
            "hip", ordinal, 'raw "é\\name\t'
        )
    except error:
        raise Error("unexpected_raw_max_tuple:" + error.message())


def test_should_retain_independent_unknown_support_when_each_dtype_is_queried() raises:
    # Given: One actual explicitly selected HIP device-zero context.
    var context = open_max_gpu_device_context(device_id=0, api="hip")
    # When: The owner performs its typed capability queries.
    var facts = _query(context)
    # Then: Actual type/owner facts are retained while independent support predicates remain unknown.
    assert_equal(facts.api, context.api())
    assert_equal(facts.ordinal, context.id())
    assert_equal(facts.name, context.name())
    assert_equal(
        facts.predicates[1].detail_identifier,
        "max_owned_bf16_projection_kat_raw_words:0:16256",
    )
    assert_equal(
        facts.predicates[4].detail_identifier,
        "fp16_outside_required_capability_denominator",
    )
    assert_equal(
        facts.predicates[7].detail_identifier,
        "max_owned_fp32_projection_kat_raw_words:0:1065353216",
    )
    for index in range(3):
        if index == 1:
            for kind_index in range(3):
                assert_equal(
                    facts.predicates[index * 3 + kind_index].disposition
                    == MaxGpuCapabilityDisposition.unknown,
                    True,
                )
            continue
        assert_equal(
            _supported_value(facts.predicates[index * 3].disposition), True
        )
        assert_equal(
            facts.predicates[index * 3 + 1].disposition
            == MaxGpuCapabilityDisposition.unknown,
            True,
        )
        assert_equal(
            facts.predicates[index * 3 + 2].disposition
            == MaxGpuCapabilityDisposition.unknown,
            True,
        )
        for kind_index in range(3):
            ref observation = facts.predicates[index * 3 + kind_index]
            assert_equal(
                _binding(facts, index * 3 + kind_index),
                "mojo.gpu_max.project_owned_max."
                + observation.dtype
                + "."
                + observation.predicate_kind,
            )
    var incomplete = False
    try:
        facts.require_complete()
    except _:
        incomplete = True
    assert_equal(incomplete, True)
    assert_equal(_reason("type_present"), "dtype_not_present")
    assert_equal(
        _reason("library_accelerated"),
        "library_acceleration_not_supported",
    )
    assert_equal(
        _reason("native_matrix_core_on_this_device"),
        "native_matrix_core_not_supported_on_this_device",
    )


def test_should_refuse_before_storage_query_when_selected_owner_differs() raises:
    # Given: One actual HIP device-zero context and mismatched provider selections.
    var context = open_max_gpu_device_context(device_id=0, api="hip")
    # When: Each provider attempts to query that different owner.
    for selection in [
        MaxGpuCapabilityProvider(1, "hip"),
        MaxGpuCapabilityProvider(0, "cuda"),
    ]:
        var refusal = String("not_refused")
        try:
            _ = selection.query(context)
        except error:
            refusal = error.identifier()
        # Then: Owner-selection refusal occurs before storage queries.
        assert_equal(refusal, "max_capability_selected_owner_unavailable")


def test_should_open_exact_owner_when_selected_query_has_no_graph_model() raises:
    # Given: The selected HIP device-zero query route without graph parameters.
    # When: Its owner is opened and queried directly.
    var facts = _selected_query()
    # Then: API, ordinal, nine predicates and nonempty actual name are retained.
    assert_equal(facts.api, "hip")
    assert_equal(facts.ordinal, Int64(0))
    assert_equal(len(facts.predicates), 9)
    assert_equal(facts.name.byte_length() > 0, True)


def test_should_apply_gpu_memory_default_when_device_context_opens() raises:
    # Given: The selected HIP device-zero route opened through the engine helper.
    comptime _MEM_ENV = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT"
    var prior: Optional[String]
    try:
        prior = native_environment(_MEM_ENV)
    except error:
        raise Error(error.message())
    # When: Opening the GPU DeviceContext via the launch-path helper.
    var context = open_max_gpu_device_context(device_id=0, api="hip")
    var effective: Optional[String]
    try:
        effective = native_environment(_MEM_ENV)
    except error:
        raise Error(error.message())
    # Then: The context opens on HIP and the memory-manager variable is populated ("0" or caller override).
    assert_equal(context.api(), "hip")
    if prior:
        assert_equal(effective.value(), prior.value())
    else:
        assert_equal(effective.value(), "0")


def test_should_preserve_raw_strings_and_lossless_ordinal_when_tuple_uses_int64_maximum() raises:
    # Given: A raw escaped non-ASCII device name and the maximum signed 64-bit ordinal.
    # When: The tuple encoder emits its exact target identity bytes.
    var bytes = _tuple(Int64(9223372036854775807))
    # Then: Raw string framing and the full ordinal survive; negative ordinal refuses.
    assert_equal(
        String(from_utf8=bytes),
        '["hip","9223372036854775807","raw \\"é\\\\name\\t"]',
    )
    var refused = False
    try:
        _ = encode_private_max_gpu_target_tuple("hip", Int64(-1), "name")
    except _:
        refused = True
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
