"""Device-free cache/route fixtures; no literal is a physical observation."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    MaxGpuCacheQueryFacts,
    MaxGpuCacheRecord,
    unavailable_max_cache_query,
)
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_topology import (
    bind_max_cache_topology_non_exposure,
)
from kamerton_mojo.engine.max_gpu.max_gpu_execution_routes import (
    max_gpu_compute_route_admitted,
)
from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    unavailable_max_gpu_topology,
)


def _fixture() -> MaxGpuCacheQueryFacts:
    return MaxGpuCacheQueryFacts(
        Optional(Int64(0)),
        Optional(String("schema-fixture-only-full-pci")),
        Optional(UInt32(1)),
        Optional(UInt32(2)),
        Optional(String("/schema-fixture-only-hip")),
        Optional(String("/schema-fixture-only-hsa")),
        Optional(UInt32(64)),
        Optional(UInt32(0)),
        [
            MaxGpuCacheRecord(
                List(String("schema-fixture-only-cache").as_bytes()),
                2,
                131072,
                0,
                0,
                0,
                Optional(UInt32(0)),
            )
        ],
        Optional[String](),
        Optional[UInt32](),
    )


def test_should_keep_cache_slots_unknown_when_query_is_missing() raises:
    # Given: Unavailable cache query facts and unavailable topology slots.
    var topology = unavailable_max_gpu_topology()
    # When: The binder receives the unavailable query.
    try:
        bind_max_cache_topology_non_exposure(
            unavailable_max_cache_query(), topology
        )
    except _:
        raise Error("unexpected_unobserved_cache_fixture_error")
    # Then: No non-exposure reason is invented for any cache slot.
    for index in range(3, 9):
        assert_equal(Bool(topology[index].non_exposure_reason), False)


def test_should_retain_raw_facts_without_synthesizing_slots_when_cache_query_is_partial() raises:
    # Given: A schema-only observed cache record and unknown topology slots.
    var facts = _fixture()
    var topology = unavailable_max_gpu_topology()
    # When: The binder projects partial query facts.
    try:
        bind_max_cache_topology_non_exposure(facts, topology)
    except _:
        raise Error("unexpected_cache_fixture_error")
    # Then: Raw values remain and every slot stays valueless with explicit non-exposure.
    assert_equal(facts.records[0].size_api_value, UInt32(131072))
    assert_equal(facts.agent_cacheline.value(), UInt32(64))
    for index in range(3, 9):
        assert_equal(Bool(topology[index].non_exposure_reason), True)
        assert_equal(Bool(topology[index].scalar), False)
        assert_equal(Bool(topology[index].bytes_per_instance), False)
        assert_equal(Bool(topology[index].instance_count), False)
        assert_equal(Bool(topology[index].sharing_scope_id), False)


def test_should_keep_cache_slots_unknown_when_attribute_query_fails() raises:
    # Given: A schema-only cache record with size query status seventeen.
    var facts = _fixture()
    facts.records[0].size_status = 17
    var topology = unavailable_max_gpu_topology()
    # When: The binder consumes the failed attribute query.
    try:
        bind_max_cache_topology_non_exposure(facts, topology)
    except _:
        raise Error("unexpected_partial_cache_fixture_error")
    # Then: No non-exposure reason is synthesized for the unknown slots.
    for index in range(3, 9):
        assert_equal(Bool(topology[index].non_exposure_reason), False)


def test_should_preserve_raw_zero_level_when_query_does_not_establish_complete_slot() raises:
    # Given: A valid schema-only cache record whose raw level is zero.
    var facts = _fixture()
    facts.records[0].level = 0
    assert_equal(facts.valid(), True)
    var topology = unavailable_max_gpu_topology()
    # When: The binder consumes the incomplete level fact.
    try:
        bind_max_cache_topology_non_exposure(facts, topology)
    except _:
        raise Error("unexpected_raw_zero_cache_fixture_error")
    # Then: The raw zero does not justify a complete slot or non-exposure claim.
    for index in range(3, 9):
        assert_equal(Bool(topology[index].non_exposure_reason), False)


def test_should_refuse_when_cache_owner_metadata_is_partial() raises:
    # Given: A schema-only cache observation missing its PCI domain.
    var facts = _fixture()
    facts.pci_domain = Optional[UInt32]()
    var topology = unavailable_max_gpu_topology()
    var refused = False
    # When: The binder validates owner completeness.
    try:
        bind_max_cache_topology_non_exposure(facts, topology)
    except _:
        refused = True
    # Then: Partial owner metadata is refused.
    assert_equal(refused, True)


def test_should_retain_partial_raw_facts_when_whole_cache_query_failed() raises:
    # Given: A failed query with retained cache records but absent owner/cacheline facts.
    var facts = _fixture()
    facts.failure_stage = Optional(String("schema_fixture_agent_enumeration"))
    facts.failure_status = Optional(UInt32(17))
    facts.pci_domain = Optional[UInt32]()
    facts.agent_cacheline = Optional[UInt32]()
    facts.agent_cacheline_status = Optional[UInt32]()
    assert_equal(facts.valid(), True)
    assert_equal(facts.observed(), False)
    var topology = unavailable_max_gpu_topology()
    # When: The binder consumes the valid unobserved failure record.
    try:
        bind_max_cache_topology_non_exposure(facts, topology)
    except _:
        raise Error("unexpected_failed_cache_fixture_error")
    # Then: Retained raw size survives and no non-exposure claim is invented.
    assert_equal(facts.records[0].size_api_value, UInt32(131072))
    for index in range(3, 9):
        assert_equal(Bool(topology[index].non_exposure_reason), False)


def test_should_refuse_fp16_compute_when_only_storage_presence_is_known() raises:
    # Given: The closed fp32/bf16 compute routes and unsupported fp16/fp64 storage labels.
    # When: Each label is queried for compute-route admission.
    # Then: Only fp32 and bf16 are admitted, independently of storage presence.
    assert_equal(max_gpu_compute_route_admitted("bf16"), True)
    assert_equal(max_gpu_compute_route_admitted("fp32"), True)
    assert_equal(max_gpu_compute_route_admitted("fp16"), False)
    assert_equal(max_gpu_compute_route_admitted("fp64"), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
