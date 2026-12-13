"""Pure uniform init/reset record meanings; values come from the family reader."""

from std.collections import List

from kamerton_mojo.configuration.canonical_json import (
    _CanonicalJsonCursor,
    _ordered_after,
    _utf16_units,
)
from kamerton_mojo.configuration.errors import ConfigurationError


@fieldwise_init
struct _VersionMember(ImplicitlyCopyable):
    var name: String
    var value: String
    var encoded: String


def _version_identifier(value: String) -> Bool:
    if value.byte_length() == 0:
        return False
    var decimal_only = True
    var hex_only = True
    for byte in value.as_bytes():
        if byte < 0x21 or byte > 0x7E:
            return False
        decimal_only = decimal_only and byte >= 0x30 and byte <= 0x39
        hex_only = hex_only and (
            (byte >= 0x30 and byte <= 0x39) or (byte >= 0x61 and byte <= 0x66)
        )
    return not decimal_only and not (
        hex_only and (value.byte_length() == 40 or value.byte_length() == 64)
    )


def _version_members(
    source: String,
) raises ConfigurationError -> List[_VersionMember]:
    var bytes = List[UInt8]()
    for byte in source.as_bytes():
        bytes.append(byte)
    var cursor = _CanonicalJsonCursor(bytes)
    cursor.expect("{")
    var members = List[_VersionMember]()
    var previous = List[UInt16]()
    while not cursor.starts_with("}"):
        if len(members) != 0:
            cursor.expect(",")
        var name = cursor.string_value()
        var units = _utf16_units(name)
        if name.byte_length() == 0 or (
            len(members) != 0 and not _ordered_after(previous, units)
        ):
            raise ConfigurationError.semantic
        previous = units^
        cursor.expect(":")
        var start = cursor._offset
        var value = cursor.string_value()
        if not _version_identifier(value):
            raise ConfigurationError.semantic
        var encoded = List[UInt8]()
        for index in range(start, cursor._offset):
            encoded.append(cursor._bytes[index])
        var spelling: String
        try:
            spelling = String(from_utf8=encoded)
        except _:
            raise ConfigurationError.syntax
        members.append(_VersionMember(name, value, spelling))
    cursor.expect("}")
    if not cursor.finished():
        raise ConfigurationError.syntax
    return members^


def validate_version_map(source: String) raises ConfigurationError:
    _ = _version_members(source)


def require_version_map(
    mut cursor: _CanonicalJsonCursor, expected: String
) raises ConfigurationError:
    var start = cursor._offset
    cursor._value(1)
    var bytes = List[UInt8]()
    for index in range(start, cursor._offset):
        bytes.append(cursor._bytes[index])
    var source: String
    try:
        source = String(from_utf8=bytes)
    except _:
        raise ConfigurationError.syntax
    validate_version_map(source)
    if source != expected:
        raise ConfigurationError.semantic


def _project_version_map(
    source: String, names: List[String]
) raises ConfigurationError -> String:
    var members = _version_members(source)
    var result = String("{")
    var previous = String("")
    for name in names:
        if name <= previous:
            raise ConfigurationError.semantic
        var found = False
        for member in members:
            if member.name == name:
                if previous != "":
                    result += ","
                result += '"' + name + '":' + member.encoded
                found = True
        if not found:
            raise ConfigurationError.semantic
        previous = name
    return result + "}"


@fieldwise_init
struct RecordConsumedVersions(ImplicitlyCopyable):
    """Owned canonical maps, independent of runners, files, devices and policy digests."""

    var spec_versions: String
    var file_format_versions: String
    var protocol_versions: String

    def validate(self) raises ConfigurationError:
        validate_version_map(self.spec_versions)
        validate_version_map(self.file_format_versions)
        validate_version_map(self.protocol_versions)

    def _project(
        self, spec: List[String], formats: List[String]
    ) raises ConfigurationError -> Self:
        return Self(
            _project_version_map(self.spec_versions, spec),
            _project_version_map(self.file_format_versions, formats),
            _project_version_map(self.protocol_versions, ["engine"]),
        )

    def initialization(self) raises ConfigurationError -> Self:
        return self._project(
            ["graph", "initialization", "parameter_roles"],
            ["configuration", "initialization_record", "tensorpack"],
        )

    def neuron_reset(self) raises ConfigurationError -> Self:
        return self._project(
            [
                "graph",
                "initialization",
                "neuron_reset_prng",
                "optimizer_age",
                "parameter_roles",
                "update_cohorts",
            ],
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
        )

    def require_exact(self, expected: Self) raises ConfigurationError:
        self.validate()
        expected.validate()
        if (
            self.spec_versions != expected.spec_versions
            or self.file_format_versions != expected.file_format_versions
            or self.protocol_versions != expected.protocol_versions
        ):
            raise ConfigurationError.semantic

    def same(self, other: Self) -> Bool:
        return (
            self.spec_versions == other.spec_versions
            and self.file_format_versions == other.file_format_versions
            and self.protocol_versions == other.protocol_versions
        )

    def spec_identity(self, name: String) raises ConfigurationError -> String:
        for member in _version_members(self.spec_versions):
            if member.name == name:
                return member.value
        raise ConfigurationError.semantic
