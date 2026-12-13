"""Regular no-symlink native input capture with exact bounded EOF snapshots."""

from std.collections import List
from std.ffi import external_call

from kamerton_mojo.runner.operation_failure import OperationFailure, _io


def read_fd(
    fd: Int32, maximum_bytes: UInt64
) raises OperationFailure -> List[UInt8]:
    var count = external_call["kamerton_mojo_fs_size", Int64](fd)
    if (
        count < 0
        or UInt64(count) > maximum_bytes
        or UInt64(count) > UInt64(Int.MAX)
    ):
        raise _io("native_file_extent_invalid")
    var bytes = List[UInt8](length=Int(count), fill=0)
    var offset = Int64(0)
    while offset < count:
        var read = external_call["kamerton_mojo_fs_read", Int64](
            fd,
            bytes.unsafe_ptr().unsafe_offset(Int(offset)),
            UInt64(count - offset),
        )
        if read <= 0 or read > count - offset:
            raise _io("native_file_snapshot_truncated")
        offset += read
    var eof: List[UInt8] = [UInt8(0)]
    if (
        external_call["kamerton_mojo_fs_read", Int64](
            fd, eof.unsafe_ptr(), UInt64(1)
        )
        != 0
    ):
        raise _io("native_file_snapshot_has_trailing_bytes")
    return bytes^


def read_file(
    var absolute: String, maximum_bytes: UInt64
) raises OperationFailure -> List[UInt8]:
    var fd = external_call["kamerton_mojo_fs_open_read", Int32](
        absolute.as_c_string_span().ptr()
    )
    if fd < 0:
        raise _io("native_regular_input_unavailable")
    var bytes: List[UInt8]
    try:
        bytes = read_fd(fd, maximum_bytes)
    except error:
        _ = external_call["kamerton_mojo_fs_close", Int32](fd)
        raise error
    if external_call["kamerton_mojo_fs_close", Int32](fd) != 0:
        raise _io("native_input_close_failed")
    return bytes^
