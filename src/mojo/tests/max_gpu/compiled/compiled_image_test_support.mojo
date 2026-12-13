"""Authored ELF64 parser fixtures; no executable or instruction-path evidence."""

from std.collections import List
from tests.binary_fixture_words import _write_little_endian_fixture_word


# ELF64 fixture layout: header + four 64-byte section headers, a bounded
# 128-byte string-table slot, one Elf64_Sym, one Elf64_Dyn, padding, GPU ELF.
comptime _SYNTHETIC_STRING_OFFSET = 320
comptime _SYNTHETIC_SYMBOL_OFFSET = 448
comptime _SYNTHETIC_DYNAMIC_OFFSET = 480
comptime _SYNTHETIC_GPU_OFFSET = 512
comptime _SYNTHETIC_GPU_BYTES = 128


def _word(mut bytes: List[UInt8], offset: Int, width: Int, value: UInt64):
    _write_little_endian_fixture_word(bytes, offset, value, width)


def _header(
    mut bytes: List[UInt8], start: Int, machine: UInt64, sections: UInt64
):
    var magic: List[UInt8] = [127, 69, 76, 70, 2, 1, 1]
    for index in range(len(magic)):
        bytes[start + index] = magic[index]
    _word(bytes, start + 18, 2, machine)
    _word(bytes, start + 40, 8, 64)
    _word(bytes, start + 52, 2, 64)
    _word(bytes, start + 58, 2, 64)
    _word(bytes, start + 60, 2, sections)


def _section(
    mut bytes: List[UInt8],
    index: Int,
    kind: UInt64,
    offset: UInt64,
    size: UInt64,
    link: UInt64 = 0,
    entry_size: UInt64 = 0,
):
    var header = 64 + index * 64
    _word(bytes, header + 4, 4, kind)
    _word(bytes, header + 24, 8, offset)
    _word(bytes, header + 32, 8, size)
    _word(bytes, header + 40, 4, link)
    _word(bytes, header + 56, 8, entry_size)


def _synthetic_compiled_image(
    symbol: String = "unit-symbol", library: String = "libunit.so"
) raises -> List[UInt8]:
    # ELF64 layout: header, four sections, string/symbol/dynamic tables,
    # then one 128-byte embedded AMDGPU-format header + null section.
    # These format extents are deliberately tiny, not measured device limits.
    var bytes = List[UInt8](
        length=_SYNTHETIC_GPU_OFFSET + _SYNTHETIC_GPU_BYTES, fill=UInt8(0)
    )
    _header(bytes, start=0, machine=62, sections=4)
    var strings: List[UInt8] = [0]
    for character in symbol.as_bytes():
        strings.append(character)
    strings.append(0)
    var library_offset = UInt64(len(strings))
    for character in library.as_bytes():
        strings.append(character)
    strings.append(0)
    if len(strings) > _SYNTHETIC_SYMBOL_OFFSET - _SYNTHETIC_STRING_OFFSET:
        raise Error("synthetic_elf_string_table_slot_exceeded")
    for index in range(len(strings)):
        bytes[_SYNTHETIC_STRING_OFFSET + index] = strings[index]
    # SHT_STRTAB, SHT_DYNSYM (one undefined Elf64_Sym), SHT_DYNAMIC
    # (one DT_NEEDED Elf64_Dyn); sh_link points to section1's string table.
    _section(
        bytes,
        index=1,
        kind=3,
        offset=_SYNTHETIC_STRING_OFFSET,
        size=UInt64(len(strings)),
    )
    _section(
        bytes,
        index=2,
        kind=11,
        offset=_SYNTHETIC_SYMBOL_OFFSET,
        size=24,
        link=1,
        entry_size=24,
    )
    _word(bytes, offset=_SYNTHETIC_SYMBOL_OFFSET, width=4, value=1)
    _section(
        bytes,
        index=3,
        kind=6,
        offset=_SYNTHETIC_DYNAMIC_OFFSET,
        size=16,
        link=1,
        entry_size=16,
    )
    _word(bytes, offset=_SYNTHETIC_DYNAMIC_OFFSET, width=8, value=1)
    _word(
        bytes,
        offset=_SYNTHETIC_DYNAMIC_OFFSET + 8,
        width=8,
        value=library_offset,
    )
    _header(bytes, start=_SYNTHETIC_GPU_OFFSET, machine=224, sections=1)
    return bytes^
