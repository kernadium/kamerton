"""Real-pipe fork/execv driver for delayed-completion session control tests."""

from std.collections import List
from std.ffi import ErrNo, external_call, get_errno
from std.memory import Pointer

from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.session.transport import read_frame, write_frame
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _NativeArtifactFixture,
)
from tests.ordinary.ordinary_cyclic_train_pipe_support import (
    _any_declared_output_present,
    _cleanup_session_directory,
    _close,
    _exit_child,
    _pipe,
    _read_error_pipe,
    _read_optional,
    _source_binding_bytes,
    _stage_session_directory,
)
from tests.ordinary.ordinary_cyclic_train_test_support import ascii_bytes


@fieldwise_init
struct _PollFd(Movable):
    var fd: Int32
    var events: Int16
    var revents: Int16


def _poll_readable(fd: Int32, timeout_ms: Int32) -> Int32:
    var pfd = _PollFd(fd, Int16(1), Int16(0))
    return external_call["poll", Int32](Pointer(to=pfd), UInt64(1), timeout_ms)


def parse_fd_arg(text: String) raises -> Int32:
    """Parse one non-negative decimal descriptor passed to the execv child."""
    var value = Int32(0)
    var bytes = text.as_bytes()
    if len(bytes) == 0:
        raise Error("delayed_session_invalid_fd")
    for byte in bytes:
        if byte < UInt8(48) or byte > UInt8(57):
            raise Error("delayed_session_invalid_fd")
        value = value * Int32(10) + Int32(byte - UInt8(48))
    return value


struct DelayedSessionResult(Movable):
    """Observed exit, sync-hold proof, ACK/finish frames, and outputs."""

    var exit_code: Int32
    var failure_message: String
    var held_sync_count: Int
    var ack_premature: Bool
    var wrote_early: Bool
    var no_extra: Bool
    var ack_text: String
    var finish_text: String
    var output_bytes: List[List[UInt8]]

    def __init__(
        out self,
        *,
        exit_code: Int32,
        failure_message: String,
        held_sync_count: Int,
        ack_premature: Bool,
        wrote_early: Bool,
        no_extra: Bool,
        ack_text: String,
        finish_text: String,
        var output_bytes: List[List[UInt8]],
    ):
        self.exit_code = exit_code
        self.failure_message = failure_message
        self.held_sync_count = held_sync_count
        self.ack_premature = ack_premature
        self.wrote_early = wrote_early
        self.no_extra = no_extra
        self.ack_text = ack_text
        self.finish_text = finish_text
        self.output_bytes = output_bytes^


def _require_dup2(source_fd: Int32, target_fd: Int32):
    if external_call["dup2", Int32](source_fd, target_fd) < 0:
        _exit_child(Int32(127))


def _apply_child_workdir_and_binding(
    var directory: String, var env_ref: String
):
    if external_call["chdir", Int32](directory.as_c_string_span().ptr()) != 0:
        _exit_child(Int32(126))
    var binding_var = String("KAMERTON_SOURCE_BINDING_REFERENCE")
    var rc = external_call["setenv", Int32](
        binding_var.as_c_string_span().ptr(),
        env_ref.as_c_string_span().ptr(),
        Int32(1),
    )
    if rc != 0:
        _exit_child(Int32(125))


def _exec_delayed_child(
    to_child: List[Int32],
    from_child: List[Int32],
    err_pipe: List[Int32],
    entered_pipe: List[Int32],
    release_pipe: List[Int32],
    *,
    var mode: String,
    var directory: String,
    var env_ref: String,
):
    _require_dup2(to_child[0], Int32(0))
    _require_dup2(from_child[1], Int32(1))
    _require_dup2(err_pipe[1], Int32(3))
    var entered_w = entered_pipe[1]
    var release_r = release_pipe[0]
    for fd in [
        to_child[0],
        to_child[1],
        from_child[0],
        from_child[1],
        err_pipe[0],
        err_pipe[1],
        entered_pipe[0],
        release_pipe[1],
    ]:
        if fd > 3 and fd != entered_w and fd != release_r:
            _close(fd)
    _apply_child_workdir_and_binding(directory^, env_ref^)
    var self_exe = String("/proc/self/exe")
    var flag = String("--run-delayed-child")
    var entered_str = String(entered_w)
    var release_str = String(release_r)
    var argv_ptrs: List[Int] = [
        Int(self_exe.as_c_string_span().ptr()),
        Int(flag.as_c_string_span().ptr()),
        Int(mode.as_c_string_span().ptr()),
        Int(entered_str.as_c_string_span().ptr()),
        Int(release_str.as_c_string_span().ptr()),
        0,
    ]
    _ = external_call["execv", Int32](
        self_exe.as_c_string_span().ptr(), argv_ptrs.unsafe_ptr()
    )
    _ = (
        self_exe.byte_length()
        + flag.byte_length()
        + mode.byte_length()
        + entered_str.byte_length()
        + release_str.byte_length()
    )
    _exit_child(Int32(124))


def _utf8_or_empty(bytes: List[UInt8]) -> String:
    try:
        return String(from_utf8=bytes)
    except _:
        return ""


def _drive_delayed_parent(
    *,
    to_child_fd: Int32,
    from_child_fd: Int32,
    entered_fd: Int32,
    release_fd: Int32,
    open_frame: String,
    run_count: Int,
    directory: String,
    fixture: _NativeArtifactFixture,
) -> Tuple[Int, Bool, Bool, String, String]:
    var held = 0
    var premature = False
    var wrote_early = False
    var ack_bytes = List[UInt8]()
    var finish_bytes = List[UInt8]()
    try:
        write_frame(to_child_fd, ascii_bytes(open_frame))
        _ = read_frame(from_child_fd)
        var run_cmd = (
            '{"kind":"run","sequence":1,"work_count":' + String(run_count) + "}"
        )
        write_frame(to_child_fd, ascii_bytes(run_cmd))
        var signal: List[UInt8] = [UInt8(0)]
        var release_byte: List[UInt8] = [UInt8(82)]
        for _ in range(run_count):
            var got = external_call["kamerton_mojo_fs_read", Int64](
                entered_fd, signal.unsafe_ptr(), UInt64(1)
            )
            if got != 1 or signal[0] != UInt8(83):
                break
            held += 1
            if _poll_readable(from_child_fd, Int32(50)) != 0:
                premature = True
            if _any_declared_output_present(directory, fixture):
                wrote_early = True
            _ = external_call["kamerton_mojo_fs_write", Int64](
                release_fd, release_byte.unsafe_ptr(), UInt64(1)
            )
        ack_bytes = read_frame(from_child_fd)
        write_frame(to_child_fd, ascii_bytes('{"kind":"finish","sequence":2}'))
        _close(to_child_fd)
        finish_bytes = read_frame(from_child_fd)
    except _:
        pass
    return (
        held,
        premature,
        wrote_early,
        _utf8_or_empty(ack_bytes),
        _utf8_or_empty(finish_bytes),
    )


def _open_frame_json(
    fixture: _NativeArtifactFixture, work_limit: Int
) raises -> String:
    var req_bytes: List[UInt8]
    try:
        req_bytes = _canonical_request_bytes(fixture.request)
    except error:
        raise Error("delayed_req_failed:" + error.identifier())
    return (
        String('{"kind":"open","request":')
        + String(from_utf8=req_bytes)
        + ',"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":'
        + String(work_limit)
        + "}"
    )


def _collect_outputs(
    directory: String, fixture: _NativeArtifactFixture
) -> List[List[UInt8]]:
    var outputs = List[List[UInt8]]()
    for decl in fixture.request.expected_outputs():
        var data = _read_optional(directory + "/" + decl.path())
        if data:
            outputs.append(data.take())
    return outputs^


def decode_child_wait_status(
    *,
    expected_pid: Int32,
    waited_pid: Int32,
    raw_status: Int32,
) raises -> Int32:
    """Decode waitpid output, refusing wait errors and non-normal exits."""
    if expected_pid <= 0 or waited_pid <= 0 or waited_pid != expected_pid:
        raise Error(
            "delayed_child_waitpid_failed:expected="
            + String(expected_pid)
            + ":waited="
            + String(waited_pid)
        )
    var term_signal = raw_status & Int32(0x7F)
    if term_signal != 0:
        if term_signal == Int32(0x7F):
            raise Error(
                "delayed_child_stopped_or_continued:status="
                + String(raw_status)
            )
        raise Error("delayed_child_signaled:signal=" + String(term_signal))
    if (raw_status & Int32(0x80)) != 0 or (raw_status >> 16) != 0:
        raise Error("delayed_child_invalid_wait_status:" + String(raw_status))
    return (raw_status >> 8) & Int32(0xFF)


def require_clean_child_exit(
    *,
    expected_pid: Int32,
    waited_pid: Int32,
    raw_status: Int32,
    failure_message: String = "",
) raises -> Int32:
    """Require waitpid match, normal WIFEXITED exit, and exit status 0."""
    var exit_code: Int32
    try:
        exit_code = decode_child_wait_status(
            expected_pid=expected_pid,
            waited_pid=waited_pid,
            raw_status=raw_status,
        )
    except error:
        if failure_message != "":
            raise Error(String(error) + ":" + failure_message)
        raise error^
    if exit_code != 0:
        var detail = "delayed_child_nonzero_exit:" + String(exit_code)
        if failure_message != "":
            detail += ":" + failure_message
        raise Error(detail)
    return exit_code


def _wait_child_raw(child: Int32) -> Tuple[Int32, Int32]:
    var status: List[Int32] = [Int32(-1)]
    while True:
        var waited = external_call["waitpid", Int32](
            child, status.unsafe_ptr(), Int32(0)
        )
        if waited < 0 and get_errno() == ErrNo.EINTR:
            continue
        return (waited, status[0])


def _close_descriptors(fds: List[Int32]):
    for fd in fds:
        _close(fd)


def _session_directory(tag: String) raises -> String:
    var pid = external_call["getpid", Int32]()
    try:
        return (
            native_cwd()
            + "/build/mojo/delayed-session-"
            + String(pid)
            + "-"
            + tag
        )
    except error:
        raise Error("delayed_cwd_failed:" + error.message())


def run_delayed_session(
    *,
    tag: String,
    mode: String,
    fixture: _NativeArtifactFixture,
    work_limit: Int,
    run_count: Int,
) raises -> DelayedSessionResult:
    """Spawn a fresh session child holding completion syncs over real pipes."""
    var directory = _session_directory(tag)
    var binding = _source_binding_bytes()
    var written_paths = _stage_session_directory(
        directory, fixture, binding.bytes, ""
    )
    var open_frame = _open_frame_json(fixture, work_limit)
    var to_child = _pipe()
    var from_child = _pipe()
    var err_pipe = _pipe()
    var entered_pipe = _pipe()
    var release_pipe = _pipe()
    var child = external_call["fork", Int32]()
    if child < 0:
        _ = _cleanup_session_directory(directory, written_paths, fixture)
        raise Error("delayed_fork_failed")
    if child == 0:
        _exec_delayed_child(
            to_child,
            from_child,
            err_pipe,
            entered_pipe,
            release_pipe,
            mode=mode,
            directory=directory,
            env_ref=binding.env_ref,
        )
    _close_descriptors(
        [
            to_child[0],
            from_child[1],
            err_pipe[1],
            entered_pipe[1],
            release_pipe[0],
        ]
    )
    var held, premature, wrote_early, ack_text, finish_text = (
        _drive_delayed_parent(
            to_child_fd=to_child[1],
            from_child_fd=from_child[0],
            entered_fd=entered_pipe[0],
            release_fd=release_pipe[1],
            open_frame=open_frame,
            run_count=run_count,
            directory=directory,
            fixture=fixture,
        )
    )
    _close_descriptors(
        [to_child[1], from_child[0], entered_pipe[0], release_pipe[1]]
    )
    var failure_msg = _read_error_pipe(err_pipe[0])
    _close(err_pipe[0])
    var waited_pid, raw_status = _wait_child_raw(child)
    var outputs = _collect_outputs(directory, fixture)
    var no_extra = _cleanup_session_directory(directory, written_paths, fixture)
    var exit_code = require_clean_child_exit(
        expected_pid=child,
        waited_pid=waited_pid,
        raw_status=raw_status,
        failure_message=failure_msg,
    )
    return DelayedSessionResult(
        exit_code=exit_code,
        failure_message=failure_msg,
        held_sync_count=held,
        ack_premature=premature,
        wrote_early=wrote_early,
        no_extra=no_extra,
        ack_text=ack_text,
        finish_text=finish_text,
        output_bytes=outputs^,
    )
