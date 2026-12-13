"""Retain actual partial cache queries without manufacturing complete slots."""

from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    MaxGpuCacheQueryFacts,
)
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.types import RunnerJsonValue


def _append_runtime_file(
    mut bytes: List[UInt8], path: String
) raises OperationFailure:
    # The C query reports the actual symbol's resolved library, not a label.
    var retained = read_file(path, UInt64(128 * 1024 * 1024))
    _append_ascii(bytes, '{"byte_count":')
    _append_json_string(bytes, String(len(retained)))
    _append_ascii(bytes, ',"path":')
    _append_json_string(bytes, path)
    _append_ascii(bytes, ',"sha256":')
    _append_json_string(bytes, _digest(retained))
    _append_ascii(bytes, "}")


def _append_optional_cache_word(
    mut bytes: List[UInt8], value: Optional[UInt32]
):
    if value:
        _append_json_string(bytes, String(value.value()))
    else:
        _append_ascii(bytes, "null")


def _append_optional_cache_text(
    mut bytes: List[UInt8], value: Optional[String]
):
    if value:
        _append_json_string(bytes, value.value())
    else:
        _append_ascii(bytes, "null")


def _append_cache_name_hex(mut bytes: List[UInt8], name: List[UInt8]):
    var alphabet = String("0123456789abcdef").as_bytes()
    _append_ascii(bytes, '"')
    for value in name:
        bytes.append(alphabet[Int(value >> UInt8(4))])
        bytes.append(alphabet[Int(value & UInt8(15))])
    _append_ascii(bytes, '"')


def _append_cache_records(mut bytes: List[UInt8], facts: MaxGpuCacheQueryFacts):
    _append_ascii(bytes, "[")
    for index in range(len(facts.records)):
        if index != 0:
            _append_ascii(bytes, ",")
        ref record = facts.records[index]
        _append_ascii(bytes, '{"level":')
        if record.level_status == 0:
            _append_json_string(bytes, String(record.level))
        else:
            _append_ascii(bytes, "null")
        _append_ascii(bytes, ',"level_query_status":')
        _append_json_string(bytes, String(record.level_status))
        _append_ascii(bytes, ',"name":')
        if record.name_status and record.name_status.value() == 0:
            try:
                var name = String(from_utf8=record.name)
                _append_json_string(bytes, name)
            except _:
                _append_ascii(bytes, "null")
        else:
            _append_ascii(bytes, "null")
        # Engine-owned retained artifact, not a public wire field.
        # HSA guarantees bytes, not UTF-8. Preserve them even if unreadable.
        _append_ascii(bytes, ',"name_raw_bytes_hex":')
        if record.name_status and record.name_status.value() == 0:
            _append_cache_name_hex(bytes, record.name)
        else:
            _append_ascii(bytes, "null")
        _append_ascii(bytes, ',"name_length_query_status":')
        _append_json_string(bytes, String(record.name_length_status))
        _append_ascii(bytes, ',"name_query_status":')
        _append_optional_cache_word(bytes, record.name_status)
        _append_ascii(bytes, ',"size_query_raw_value":')
        if record.size_status == 0:
            _append_json_string(bytes, String(record.size_api_value))
        else:
            _append_ascii(bytes, "null")
        _append_ascii(bytes, ',"size_query_status":')
        _append_json_string(bytes, String(record.size_status))
        _append_ascii(bytes, "}")
    _append_ascii(bytes, "]")


def encode_private_max_cache_observation(
    facts: MaxGpuCacheQueryFacts,
) raises OperationFailure -> RunnerJsonValue:
    if not facts.valid():
        raise _usage("max_cache_query_invalid")
    var bytes = List[UInt8]()
    _append_ascii(
        bytes,
        '{"query_id":"max_hip_full_pci_to_unique_hsa_cache_records_v1","query_state":',
    )
    _append_json_string(
        bytes, "observed" if facts.observed() else "unavailable"
    )
    _append_ascii(bytes, ',"failure_stage":')
    _append_optional_cache_text(bytes, facts.failure_stage)
    _append_ascii(bytes, ',"failure_api_status":')
    _append_optional_cache_word(bytes, facts.failure_status)
    _append_ascii(bytes, ',"agent_cacheline":')
    _append_optional_cache_word(bytes, facts.agent_cacheline)
    _append_ascii(bytes, ',"agent_cacheline_query_status":')
    _append_optional_cache_word(bytes, facts.agent_cacheline_status)
    _append_ascii(bytes, ',"hip_runtime":')
    if facts.hip_library_path:
        _append_runtime_file(bytes, facts.hip_library_path.value())
    else:
        _append_ascii(bytes, "null")
    _append_ascii(bytes, ',"hsa_runtime":')
    if facts.hsa_library_path:
        _append_runtime_file(bytes, facts.hsa_library_path.value())
    else:
        _append_ascii(bytes, "null")
    _append_ascii(bytes, ',"native_ordinal":')
    if facts.native_ordinal:
        _append_json_string(bytes, String(facts.native_ordinal.value()))
    else:
        _append_ascii(bytes, "null")
    _append_ascii(bytes, ',"pci":')
    _append_optional_cache_text(bytes, facts.pci)
    _append_ascii(bytes, ',"pci_bdf":')
    _append_optional_cache_word(bytes, facts.pci_bdf)
    _append_ascii(bytes, ',"pci_domain":')
    _append_optional_cache_word(bytes, facts.pci_domain)
    _append_ascii(bytes, ',"records":')
    _append_cache_records(bytes, facts)
    _append_ascii(bytes, ',"scope":')
    _append_json_string(
        bytes,
        "selected_unique_hsa_agent_full_pci" if facts.observed() else "owner_join_or_query_incomplete",
    )
    _append_ascii(bytes, ',"queried_cache_attributes":[')
    if len(facts.records) != 0:
        _append_ascii(bytes, '"name_length","level","size"')
        for record in facts.records:
            if record.name_status:
                _append_ascii(bytes, ',"name"')
                break
    _append_ascii(
        bytes,
        '],"query_limitations":["no_capacity_instance_count","no_capacity_sharing_scope","no_per_level_line_size","no_last_level_designation"]}',
    )
    return _json_value(canonical(_json_value(bytes)))
