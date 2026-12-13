"""Actual consumed ELF code/import facts; never mnemonic/name capability inference.

These byte-derived identities must join independently qualified emitted-code
and link evidence before a route-negative predicate can be released.
"""

from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
    _append_json_string_array,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.types import RunnerJsonValue


@fieldwise_init
struct MaxGpuCodeObjectIdentity(ImplicitlyCopyable):
    var offset: UInt64
    var byte_count: UInt64
    var sha256: String


@fieldwise_init
struct MaxGpuCompiledImageFacts(Movable):
    var application_sha256: String
    var code_objects: List[MaxGpuCodeObjectIdentity]
    var undefined_symbols: List[String]
    var needed_libraries: List[String]


@fieldwise_init
struct _ElfSection(ImplicitlyCopyable):
    var kind: UInt32
    var offset: UInt64
    var size: UInt64
    var link: UInt32
    var entry_size: UInt64


def _elf_word(
    bytes: List[UInt8], offset: Int, width: Int
) raises OperationFailure -> UInt64:
    if offset < 0 or width <= 0 or width > 8 or offset > len(bytes) - width:
        raise _io("max_compiled_elf_word_extent_invalid")
    var value = UInt64(0)
    for index in range(width):
        value |= UInt64(bytes[offset + index]) << UInt64(index * 8)
    return value


def _elf_header(
    bytes: List[UInt8], start: Int, machine: UInt64
) raises OperationFailure:
    if start < 0 or start > len(bytes) - 64:
        raise _io("max_compiled_elf_header_truncated")
    var identity: List[UInt8] = [127, 69, 76, 70, 2, 1, 1]
    for index in range(len(identity)):
        if bytes[start + index] != identity[index]:
            raise _io("max_compiled_elf_encoding_unavailable")
    if _elf_word(bytes, start + 18, 2) != machine:
        raise _io("max_compiled_elf_machine_mismatch")
    if _elf_word(bytes, start + 52, 2) != 64:
        raise _io("max_compiled_elf_header_size_invalid")


def _elf_sections(
    bytes: List[UInt8], start: Int
) raises OperationFailure -> List[_ElfSection]:
    var offset = _elf_word(bytes, start + 40, 8)
    var size = _elf_word(bytes, start + 58, 2)
    var count = _elf_word(bytes, start + 60, 2)
    if size != 64 or count == 0 or count > 4096 or offset < 64:
        raise _io("max_compiled_elf_section_table_unavailable")
    if (
        offset > UInt64(len(bytes) - start)
        or count * size > UInt64(len(bytes) - start) - offset
    ):
        raise _io("max_compiled_elf_section_table_truncated")
    var sections = List[_ElfSection]()
    for index in range(Int(count)):
        var header = start + Int(offset) + index * 64
        var kind = UInt32(_elf_word(bytes, header + 4, 4))
        var at = _elf_word(bytes, header + 24, 8)
        var extent = _elf_word(bytes, header + 32, 8)
        if kind != 8 and (
            at > UInt64(len(bytes) - start)
            or extent > UInt64(len(bytes) - start) - at
        ):
            raise _io("max_compiled_elf_section_truncated")
        sections.append(
            _ElfSection(
                kind,
                at,
                extent,
                UInt32(_elf_word(bytes, header + 40, 4)),
                _elf_word(bytes, header + 56, 8),
            )
        )
    return sections^


def _code_object_extent(
    bytes: List[UInt8], start: Int
) raises OperationFailure -> Int:
    _elf_header(bytes, start, 224)
    var sections = _elf_sections(bytes, start)
    var extent = _elf_word(bytes, start + 40, 8) + UInt64(len(sections)) * 64
    for section in sections:
        if section.kind != 8 and section.offset + section.size > extent:
            extent = section.offset + section.size
    if extent > UInt64(16 * 1024 * 1024) or extent > UInt64(len(bytes) - start):
        raise _io("max_compiled_gpu_object_extent_invalid")
    return Int(extent)


def _collect_code_objects(
    bytes: List[UInt8],
) raises OperationFailure -> List[MaxGpuCodeObjectIdentity]:
    var objects = List[MaxGpuCodeObjectIdentity]()
    var index = 64
    while index <= len(bytes) - 64:
        if (
            bytes[index] == 127
            and bytes[index + 1] == 69
            and bytes[index + 2] == 76
            and bytes[index + 3] == 70
            and bytes[index + 4] == 2
            and bytes[index + 5] == 1
            and _elf_word(bytes, index + 18, 2) == 224
        ):
            var extent = _code_object_extent(bytes, index)
            var object_bytes = List[UInt8](capacity=extent)
            for at in range(extent):
                object_bytes.append(bytes[index + at])
            objects.append(
                MaxGpuCodeObjectIdentity(
                    UInt64(index), UInt64(extent), _digest(object_bytes)
                )
            )
            if len(objects) > 1024:
                raise _io("max_compiled_gpu_object_count_bound")
            index += extent
        else:
            index += 1
    return objects^


def _elf_string(
    bytes: List[UInt8], table: _ElfSection, offset: UInt64
) raises OperationFailure -> String:
    if table.kind != 3 or offset >= table.size:
        raise _io("max_compiled_elf_string_offset_invalid")
    var text = List[UInt8]()
    var index = offset
    while index < table.size:
        var value = bytes[Int(table.offset + index)]
        if value == 0:
            try:
                return String(from_utf8=text)
            except _:
                raise _io("max_compiled_elf_string_encoding_invalid")
        text.append(value)
        if len(text) > 4096:
            raise _io("max_compiled_elf_string_bound")
        index += 1
    raise _io("max_compiled_elf_string_unterminated")


def _collect_host_link_facts(
    bytes: List[UInt8], mut facts: MaxGpuCompiledImageFacts
) raises OperationFailure:
    var sections = _elf_sections(bytes, 0)
    for section in sections:
        if section.kind != 6 and section.kind != 11:
            continue
        if UInt64(section.link) >= UInt64(len(sections)):
            raise _io("max_compiled_elf_linked_string_table_invalid")
        var entry_size = UInt64(24) if section.kind == 11 else UInt64(16)
        if section.entry_size != entry_size or section.size % entry_size != 0:
            raise _io("max_compiled_elf_link_entry_size_invalid")
        ref strings = sections[Int(section.link)]
        for index in range(Int(section.size // entry_size)):
            var entry = Int(section.offset + UInt64(index) * entry_size)
            if section.kind == 11:
                var name = _elf_word(bytes, entry, 4)
                if name != 0 and _elf_word(bytes, entry + 6, 2) == 0:
                    facts.undefined_symbols.append(
                        _elf_string(bytes, strings, name)
                    )
            elif _elf_word(bytes, entry, 8) == 1:
                facts.needed_libraries.append(
                    _elf_string(bytes, strings, _elf_word(bytes, entry + 8, 8))
                )


def observe_max_gpu_compiled_image(
    bytes: List[UInt8],
) raises OperationFailure -> MaxGpuCompiledImageFacts:
    _elf_header(bytes, 0, 62)
    var facts = MaxGpuCompiledImageFacts(
        _digest(bytes),
        _collect_code_objects(bytes),
        List[String](),
        List[String](),
    )
    _collect_host_link_facts(bytes, facts)
    return facts^


def encode_max_gpu_compiled_image(
    facts: MaxGpuCompiledImageFacts,
) raises OperationFailure -> RunnerJsonValue:
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"application_sha256":')
    _append_json_string(bytes, facts.application_sha256)
    _append_ascii(bytes, ',"consumed_gpu_objects":[')
    for index in range(len(facts.code_objects)):
        if index != 0:
            _append_ascii(bytes, ",")
        ref object = facts.code_objects[index]
        _append_ascii(bytes, '{"byte_count":')
        _append_json_string(bytes, String(object.byte_count))
        _append_ascii(bytes, ',"offset":')
        _append_json_string(bytes, String(object.offset))
        _append_ascii(bytes, ',"sha256":')
        _append_json_string(bytes, object.sha256)
        _append_ascii(bytes, "}")
    _append_ascii(bytes, '],"needed_libraries":')
    _append_json_string_array(bytes, facts.needed_libraries)
    _append_ascii(
        bytes,
        ',"query_id":"max_consumed_ELF_code_and_link_columns_v1","undefined_symbols":',
    )
    _append_json_string_array(bytes, facts.undefined_symbols)
    _append_ascii(bytes, "}")
    return _json_value(canonical(_json_value(bytes)))
