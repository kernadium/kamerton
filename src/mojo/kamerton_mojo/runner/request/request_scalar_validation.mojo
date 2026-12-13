"""Closed scalar grammars shared by runner admission and report checks."""

from std.collections import List

from kamerton_mojo.runner.errors import RunnerDispatchError


def _is_lower_or_digit(byte: UInt8) -> Bool:
    return (byte >= UInt8(ord("a")) and byte <= UInt8(ord("z"))) or (
        byte >= UInt8(ord("0")) and byte <= UInt8(ord("9"))
    )


def _is_request_id(value: String) -> Bool:
    var bytes = value.as_bytes()
    if len(bytes) == 0 or len(bytes) > 128 or not _is_lower_or_digit(bytes[0]):
        return False
    for index in range(1, len(bytes)):
        var byte = bytes[index]
        if not (
            _is_lower_or_digit(byte)
            or byte == UInt8(ord("."))
            or byte == UInt8(ord("_"))
            or byte == UInt8(ord("-"))
        ):
            return False
    return True


def _is_artifact_name(value: String) -> Bool:
    var bytes = value.as_bytes()
    if (
        len(bytes) == 0
        or bytes[0] < UInt8(ord("a"))
        or bytes[0] > UInt8(ord("z"))
    ):
        return False
    for byte in bytes:
        if not (_is_lower_or_digit(byte) or byte == UInt8(ord("_"))):
            return False
    return True


def _is_nonempty_path(value: String) -> Bool:
    var bytes = value.as_bytes()
    if len(bytes) == 0:
        return False
    var has_visible = False
    for byte in bytes:
        if byte == 0:
            return False
        if byte != 0x20 and byte != 0x09 and byte != 0x0A and byte != 0x0D:
            has_visible = True
    return has_visible


def _is_canonical_decimal(bytes: List[UInt8], start: Int, end: Int) -> Bool:
    if end <= start or end - start > 1 and bytes[start] == UInt8(ord("0")):
        return False
    for index in range(start, end):
        var byte = bytes[index]
        if byte < UInt8(ord("0")) or byte > UInt8(ord("9")):
            return False
    return True


def _is_contract_version(bytes: List[UInt8], separator: Int) -> Bool:
    var dot = -1
    for index in range(separator + 1, len(bytes)):
        if bytes[index] == UInt8(ord(".")):
            if dot != -1:
                return False
            dot = index
    return (
        dot > separator + 1
        and dot < len(bytes) - 1
        and _is_canonical_decimal(bytes, separator + 1, dot)
        and _is_canonical_decimal(bytes, dot + 1, len(bytes))
    )


def _is_contract_id(value: String) -> Bool:
    var bytes = List[UInt8]()
    for byte in value.as_bytes():
        bytes.append(byte)
    comptime prefix = "kamerton:"
    var prefix_byte_count = prefix.byte_length()
    if len(bytes) <= prefix_byte_count:
        return False
    for index in range(prefix_byte_count):
        if bytes[index] != prefix.as_bytes()[index]:
            return False
    var name_start = prefix_byte_count
    var separator = -1
    for index in range(name_start, len(bytes)):
        var byte = bytes[index]
        if byte == UInt8(ord(":")):
            separator = index
            break
        if (
            index == name_start
            and (byte < UInt8(ord("a")) or byte > UInt8(ord("z")))
        ) or not (_is_lower_or_digit(byte) or byte == UInt8(ord("_"))):
            return False
    if separator <= name_start or separator == len(bytes) - 1:
        return False
    return _is_contract_version(bytes, separator)


def _is_media_token(bytes: List[UInt8], start: Int, end: Int) -> Bool:
    if end <= start or not _is_lower_or_digit(bytes[start]):
        return False
    for index in range(start, end):
        var byte = bytes[index]
        if not (
            _is_lower_or_digit(byte)
            or byte == UInt8(ord("."))
            or byte == UInt8(ord("+"))
            or byte == UInt8(ord("-"))
        ):
            return False
    return True


def _is_media_type(value: String) -> Bool:
    var bytes = List[UInt8]()
    for byte in value.as_bytes():
        bytes.append(byte)
    var slash = -1
    for index in range(len(bytes)):
        if bytes[index] == UInt8(ord("/")):
            if slash != -1:
                return False
            slash = index
    return (
        slash > 0
        and slash < len(bytes) - 1
        and _is_media_token(bytes, 0, slash)
        and _is_media_token(bytes, slash + 1, len(bytes))
    )


def _positive_byte_count(value: String) raises RunnerDispatchError -> UInt64:
    var bytes = value.as_bytes()
    if len(bytes) == 0 or bytes[0] == UInt8(ord("0")):
        raise RunnerDispatchError.invalid_request
    var result = UInt64(0)
    for byte in bytes:
        if byte < UInt8(ord("0")) or byte > UInt8(ord("9")):
            raise RunnerDispatchError.invalid_request
        var digit = UInt64(byte - UInt8(ord("0")))
        if result > (UInt64.MAX - digit) // UInt64(10):
            raise RunnerDispatchError.invalid_request
        result = result * UInt64(10) + digit
    return result
