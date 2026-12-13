"""Actual production decoder, host handles only; no max.gpu/device import."""

from std.ffi import external_call
from std.testing import assert_equal, TestSuite
from std.sys.info import size_of
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    MaxGpuCacheQueryFacts,
)
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_transport_decode import (
    MaxCacheTransportHandle,
    capture_max_cache_records,
)
from kamerton_mojo.runner.capability.max_gpu_cache_evidence import (
    _append_cache_records,
)


def _decode(fixture: UInt32) raises -> MaxGpuCacheQueryFacts:
    var handle = external_call[
        "kamerton_mojo_test_cache_handle", Optional[MaxCacheTransportHandle]
    ](fixture)
    if not handle:
        raise Error("test_fixture_allocation_failed")
    var facts: MaxGpuCacheQueryFacts
    try:
        facts = capture_max_cache_records(handle.value(), 0)
    except error:
        external_call["kamerton_mojo_max_cache_release", NoneType](
            handle.value()
        )
        raise error
    external_call["kamerton_mojo_max_cache_release", NoneType](handle.value())
    return facts^


def test_should_model_absence_when_native_transport_has_no_handle() raises:
    # Given: Native allocation failure is represented by the pointer null niche.
    var handle = Optional[MaxCacheTransportHandle]()
    # When: The internal owner observes absence without constructing Pointer(0).
    var present = Bool(handle)
    # Then: The owner is absent and the pinned ABI still occupies one pointer.
    assert_equal(present, False)
    assert_equal(
        size_of[Optional[MaxCacheTransportHandle]](),
        size_of[MaxCacheTransportHandle](),
    )


def test_should_retain_no_api_status_when_library_load_fails() raises:
    # Given: The native fixture retains a failed library load without an API call.
    # When: The production decoder observes the owned transport handle.
    var facts = _decode(0)
    # Then: The load stage survives without invented status or native ordinal.
    assert_equal(facts.valid(), True)
    assert_equal(facts.observed(), False)
    assert_equal(facts.failure_stage.value(), "hip_library_load")
    assert_equal(Bool(facts.failure_status), False)
    assert_equal(Bool(facts.native_ordinal), False)


def test_should_retain_partial_pci_when_agent_query_fails() raises:
    # Given: The native fixture retains PCI identity before an agent API refusal.
    # When: The production decoder observes that partial capture.
    var facts = _decode(1)
    # Then: Exact domain, BDF and actual query status remain separately visible.
    assert_equal(facts.valid(), True)
    assert_equal(facts.observed(), False)
    assert_equal(facts.native_ordinal.value(), Int64(0))
    assert_equal(facts.pci_domain.value(), UInt32(1))
    assert_equal(facts.pci_bdf.value(), UInt32(540))
    assert_equal(facts.failure_stage.value(), "hsa_agent_full_pci_query")
    assert_equal(facts.failure_status.value(), UInt32(0x1001))


def test_should_preserve_observed_cache_fields_when_query_is_complete() raises:
    # Given: The native fixture has one complete raw cache record.
    # When: The production decoder observes the complete capture.
    var facts = _decode(2)
    # Then: Only the actually observed agent and raw record fields are retained.
    assert_equal(facts.valid(), True)
    assert_equal(facts.observed(), True)
    assert_equal(facts.agent_cacheline.value(), UInt32(64))
    assert_equal(len(facts.records), 1)
    assert_equal(
        facts.records[0].name, List(String("observed cache").as_bytes())
    )
    assert_equal(facts.records[0].level, UInt32(1))
    assert_equal(facts.records[0].size_api_value, UInt32(32768))


def test_should_preserve_raw_cache_name_when_bytes_are_not_utf8() raises:
    # Given: The native fixture retains an invalid UTF8 cache name byte sequence.
    # When: The production decoder and JSON evidence encoder consume that record.
    var facts = _decode(3)
    assert_equal(facts.valid(), True)
    assert_equal(facts.observed(), True)
    var expected: List[UInt8] = [255, 254]
    assert_equal(facts.records[0].name, expected)
    var bytes = List[UInt8]()
    _append_cache_records(bytes, facts)
    var retained = String(from_utf8=bytes)
    # Then: No Unicode name is invented and the raw bytes remain exact.
    assert_equal(
        retained,
        '[{"level":"1","level_query_status":"0","name":null,"name_raw_bytes_hex":"fffe","name_length_query_status":"0","name_query_status":"0","size_query_raw_value":"32768","size_query_status":"0"}]',
    )


def test_should_preserve_all_raw_instances_when_enumeration_exceeds_64() raises:
    # Given: seventy successful stub records, not physical cache observations.
    # When: the production transport decoder consumes them.
    var facts = _decode(4)
    # Then: every instance is retained with no topology aggregation.
    assert_equal(facts.valid(), True)
    assert_equal(facts.observed(), True)
    assert_equal(len(facts.records), 70)
    for record in facts.records:
        assert_equal(record.size_api_value, UInt32(32768))
        assert_equal(String(from_utf8=record.name), "observed cache")


def test_should_retain_partial_instances_when_host_storage_budget_exhausts() raises:
    # Given: a stub enumeration that exhausts its host-only byte budget.
    # When: the production decoder consumes the partial capture.
    var facts = _decode(5)
    # Then: preserve all captured records and explicit non-API exhaustion.
    assert_equal(facts.valid(), True)
    assert_equal(facts.observed(), False)
    assert_equal(len(facts.records), 70)
    assert_equal(facts.failure_stage.value(), "hsa_cache_storage_byte_budget")
    assert_equal(Bool(facts.failure_status), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
