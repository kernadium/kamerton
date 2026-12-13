"""Bounded binary pipe frames; native stdout is diverted before provider work."""

from std.ffi import external_call
from kamerton_mojo.runner.operation_failure import OperationFailure, _io

# contract: existing ordinary request-byte bound; the prefix is network-order u32.
comptime MAXIMUM_SESSION_FRAME_BYTES = 16 * 1024 * 1024


def read_exact(fd: Int32, count: Int) raises OperationFailure -> List[UInt8]:
    var bytes = List[UInt8]()
    bytes.resize(count, UInt8(0))
    var offset = 0
    while offset < count:
        var observed = external_call["kamerton_mojo_fs_read", Int64](
            fd, bytes.unsafe_ptr().unsafe_offset(offset), UInt64(count - offset)
        )
        if observed <= 0 or observed > Int64(count - offset):
            raise _io("session_frame_truncated_or_read_failed")
        offset += Int(observed)
    return bytes^


def write_all(fd: Int32, bytes: List[UInt8]) raises OperationFailure:
    var offset = 0
    while offset < len(bytes):
        var observed = external_call["kamerton_mojo_fs_write", Int64](
            fd,
            bytes.unsafe_ptr().unsafe_offset(offset),
            UInt64(len(bytes) - offset),
        )
        if observed <= 0 or observed > Int64(len(bytes) - offset):
            raise _io("session_frame_write_failed")
        offset += Int(observed)


def read_frame(fd: Int32) raises OperationFailure -> List[UInt8]:
    var prefix = read_exact(fd, 4)
    var count = UInt32(0)
    for byte in prefix:
        count = (count << 8) | UInt32(byte)
    if count == 0 or count > MAXIMUM_SESSION_FRAME_BYTES:
        raise _io("session_frame_extent_invalid")
    return read_exact(fd, Int(count))


def write_frame(fd: Int32, bytes: List[UInt8]) raises OperationFailure:
    if len(bytes) < 1 or len(bytes) > MAXIMUM_SESSION_FRAME_BYTES:
        raise _io("session_frame_extent_invalid")
    var count = UInt32(len(bytes))
    var prefix: List[UInt8] = [
        UInt8(count >> 24),
        UInt8(count >> 16),
        UInt8(count >> 8),
        UInt8(count),
    ]
    write_all(fd, prefix)
    # Unbuffered descriptor writes complete before this function returns.
    write_all(fd, bytes)


def require_end(fd: Int32) raises OperationFailure:
    var byte: List[UInt8] = [UInt8(0)]
    if (
        external_call["kamerton_mojo_fs_read", Int64](
            fd, byte.unsafe_ptr(), UInt64(1)
        )
        != 0
    ):
        raise _io("session_finish_requires_eof")


struct SessionChannels(Movable):
    var input: Int32
    var output: Int32

    def __init__(out self) raises OperationFailure:
        var input = external_call["kamerton_mojo_session_duplicate", Int32](
            Int32(0)
        )
        if input < 0:
            raise _io("session_input_capture_failed")
        var output = external_call["kamerton_mojo_session_duplicate", Int32](
            Int32(1)
        )
        if output < 0:
            _ = external_call["kamerton_mojo_fs_close", Int32](input)
            raise _io("session_output_capture_failed")
        if external_call["kamerton_mojo_session_redirect_stdout", Int32]() != 0:
            _ = external_call["kamerton_mojo_fs_close", Int32](input)
            _ = external_call["kamerton_mojo_fs_close", Int32](output)
            raise _io("session_stdout_redirection_failed")
        self.input = input
        self.output = output

    def __deinit__(deinit self):
        _ = external_call["kamerton_mojo_fs_close", Int32](self.input)
        _ = external_call["kamerton_mojo_fs_close", Int32](self.output)
