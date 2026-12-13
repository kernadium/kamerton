"""Real pipe framing rejects truncated/oversized bytes and requires terminal EOF."""

from std.ffi import external_call
from std.testing import TestSuite, assert_equal
from kamerton_mojo.runner.session.transport import (
    SessionChannels,
    read_exact,
    read_frame,
    write_frame,
    write_all,
    require_end,
)
from kamerton_mojo.runner.operation_failure import OperationFailure


def _pipe() raises -> List[Int32]:
    var descriptors: List[Int32] = [Int32(-1), Int32(-1)]
    if external_call["pipe", Int32](descriptors.unsafe_ptr()) != 0:
        raise Error("session_pipe_fixture_failed")
    return descriptors^


def _close(fd: Int32) raises:
    if external_call["kamerton_mojo_fs_close", Int32](fd) != 0:
        raise Error("session_pipe_fixture_close_failed")


def _exit_child(code: Int32):
    # A fork fixture must not run the inherited test runtime's shutdown hooks.
    external_call["_exit", NoneType](code)


def _shutdown_tail(fd: Int32) raises -> List[UInt8]:
    var bytes = List[UInt8]()
    bytes.resize(4096, UInt8(0))
    var count = external_call["kamerton_mojo_fs_read", Int64](
        fd, bytes.unsafe_ptr(), UInt64(len(bytes))
    )
    if count < 0 or count > Int64(len(bytes)):
        raise Error("session_fixture_shutdown_read_failed")
    bytes.resize(Int(count), UInt8(0))
    return bytes^


def _tail_text(channel: String, bytes: List[UInt8]) -> String:
    var text = channel + "_tail_decimal:"
    for byte in bytes:
        text += String(Int(byte)) + ","
    return text^


def test_should_round_trip_binary_frame_when_pipe_delivers_completed_bytes() raises:
    # Given: A real pipe and a payload including NUL and non-ASCII bytes.
    var descriptors = _pipe()
    var payload: List[UInt8] = [UInt8(0), UInt8(255), UInt8(13), UInt8(10)]
    # When: The production writer sends its network-order length and body.
    try:
        write_frame(descriptors[1], payload)
    except _:
        raise Error("session_frame_fixture_write_failed")
    _close(descriptors[1])
    var received: List[UInt8]
    try:
        received = read_frame(descriptors[0])
        require_end(descriptors[0])
    except _:
        raise Error("valid_session_frame_refused")
    # Then: The exact frame is consumed and the terminal half-close is visible.
    assert_equal(received, payload)
    _close(descriptors[0])


def test_should_reject_frame_mutations_when_prefix_or_payload_is_incomplete() raises:
    # Given: Empty, short-prefix, zero-length, oversized and short-body pipes.
    var fixtures = List[List[UInt8]]()
    fixtures.append(List[UInt8]())
    fixtures.append([UInt8(0), UInt8(0)])
    fixtures.append([UInt8(0), UInt8(0), UInt8(0), UInt8(0)])
    fixtures.append([UInt8(1), UInt8(0), UInt8(0), UInt8(1)])
    fixtures.append([UInt8(0), UInt8(0), UInt8(0), UInt8(2), UInt8(123)])
    for ordinal in range(len(fixtures)):
        var descriptors = _pipe()
        try:
            write_all(descriptors[1], fixtures[ordinal])
        except _:
            raise Error("session_mutation_fixture_write_failed")
        _close(descriptors[1])
        var refused = False
        # When: The ordinary frame reader attempts one bounded read.
        try:
            _ = read_frame(descriptors[0])
        except error:
            refused = error.exit_code() == 4
        _close(descriptors[0])
        # Then: Every mutated extent is I/O4, without scanning for another prefix.
        assert_equal(refused, True, String(ordinal))


def test_should_reject_trailing_byte_when_finish_requires_half_close() raises:
    # Given: One trailing byte after the controller's FINISH frame.
    var descriptors = _pipe()
    try:
        write_all(descriptors[1], [UInt8(0)])
    except _:
        raise Error("session_trailing_fixture_write_failed")
    _close(descriptors[1])
    var refused = False
    # When: The real terminal EOF guard executes before publication.
    try:
        require_end(descriptors[0])
    except error:
        refused = error.exit_code() == 4
    _close(descriptors[0])
    # Then: No FINISH caller can silently ignore a second command or other bytes.
    assert_equal(refused, True)


def _write_provider_output(
    channels: SessionChannels, leak: Bool
) raises OperationFailure:
    # The borrow keeps the owner, and so both captured descriptors, open for
    # every write, as run_session does through _serve_commands. A last read of
    # channels.output in the caller would let ASAP destruction close it first.
    write_all(Int32(1), [UInt8(100), UInt8(98), UInt8(103)])
    write_frame(channels.output, [UInt8(123), UInt8(125)])
    if leak:
        # Negative control bypasses stdout diversion on purpose.
        write_all(channels.output, [UInt8(100)])


def _assert_provider_stdout_isolated(leak: Bool) raises:
    # Given: Independent parent pipes for the child's original stdout and diagnostics.
    var protocol = _pipe()
    var diagnostics = _pipe()
    var child = external_call["fork", Int32]()
    if child < 0:
        raise Error("session_channel_fork_failed")
    if child == 0:
        if (
            external_call["dup2", Int32](protocol[1], Int32(1)) < 0
            or external_call["dup2", Int32](diagnostics[1], Int32(2)) < 0
        ):
            _exit_child(Int32(127))
        for fd in [protocol[0], protocol[1], diagnostics[0], diagnostics[1]]:
            _ = external_call["kamerton_mojo_fs_close", Int32](fd)
        try:
            var channels = SessionChannels()
            # When: A provider writes native stdout after protocol capture.
            _write_provider_output(channels, leak)
        except _:
            _exit_child(Int32(126))
        _exit_child(Int32(0))
    _close(protocol[1])
    _close(diagnostics[1])
    var frame = List[UInt8]()
    var diagnostic = List[UInt8]()
    var protocol_tail = List[UInt8]()
    var diagnostic_tail = List[UInt8]()
    var failure = String("")
    try:
        frame = read_frame(protocol[0])
        diagnostic = read_exact(diagnostics[0], 3)
    except error:
        failure = "session_provider_stdout_not_isolated:" + error.message()
    # Retain the actual offending bytes, rather than discarding the first byte
    # in an EOF assertion. A nonempty bounded tail always fails after reaping.
    if failure == "":
        try:
            protocol_tail = _shutdown_tail(protocol[0])
            diagnostic_tail = _shutdown_tail(diagnostics[0])
        except error:
            failure = String(error)
    # Neither a read nor a close failure may bypass closing both descriptors
    # and joining the child. Preserve the original read diagnostic afterward.
    var protocol_closed = external_call["kamerton_mojo_fs_close", Int32](
        protocol[0]
    )
    var diagnostic_closed = external_call["kamerton_mojo_fs_close", Int32](
        diagnostics[0]
    )
    var status: List[Int32] = [Int32(-1)]
    var waited = external_call["waitpid", Int32](
        child, status.unsafe_ptr(), Int32(0)
    )
    if failure != "":
        raise Error(failure)
    assert_equal(protocol_closed, Int32(0))
    assert_equal(diagnostic_closed, Int32(0))
    assert_equal(waited, child)
    assert_equal(status[0], Int32(0))
    # Then: Framed protocol remains clean and native stdout arrives only on stderr.
    assert_equal(frame, [UInt8(123), UInt8(125)])
    assert_equal(diagnostic, [UInt8(100), UInt8(98), UInt8(103)])
    assert_equal(
        protocol_tail, List[UInt8](), _tail_text("protocol", protocol_tail)
    )
    assert_equal(
        diagnostic_tail,
        List[UInt8](),
        _tail_text("diagnostic", diagnostic_tail),
    )


def test_should_isolate_provider_stdout_when_session_captures_protocol_channel() raises:
    # Given: The same fork fixture with ordinary and deliberately contaminated output.
    # When: Native stdout is diverted and both pipe shutdown tails are checked.
    _assert_provider_stdout_isolated(False)
    var refused_leak = False
    try:
        _assert_provider_stdout_isolated(True)
    except error:
        refused_leak = "protocol_tail_decimal:100," in String(error)
    # Then: The positive fixture is clean and a planted protocol leak is detected.
    assert_equal(refused_leak, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
