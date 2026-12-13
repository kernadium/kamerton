"""Real-pipe run_session execution harness for cyclic train-session tests."""

from std.collections import List
from std.ffi import external_call

from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.native.native_snapshot_context import _build_metadata
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.session.prepared_operation import admit_session_inputs
from kamerton_mojo.runner.session.process import run_session
from kamerton_mojo.runner.session.transport import (
    read_frame,
    write_all,
    write_frame,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical, field
from kamerton_mojo.runner.types import EngineRequest
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _NativeArtifactFixture,
)
from tests.native.native_process_support import _directory, _write_fixture
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.ordinary.ordinary_cyclic_train_test_support import ascii_bytes


struct PipeSessionResult(Movable):
    """Observed exit code, wire frames, failure text, report, outputs, and write guards."""

    var exit_code: Int32
    var frames: List[List[UInt8]]
    var failure_message: String
    var report_bytes: Optional[List[UInt8]]
    var output_bytes: List[List[UInt8]]
    var wrote_before_finish: Bool
    var no_extra_output_files: Bool

    def __init__(
        out self,
        exit_code: Int32,
        var frames: List[List[UInt8]],
        failure_message: String,
        var report_bytes: Optional[List[UInt8]],
        var output_bytes: List[List[UInt8]],
        wrote_before_finish: Bool,
        no_extra_output_files: Bool,
    ):
        self.exit_code = exit_code
        self.frames = frames^
        self.failure_message = failure_message
        self.report_bytes = report_bytes^
        self.output_bytes = output_bytes^
        self.wrote_before_finish = wrote_before_finish
        self.no_extra_output_files = no_extra_output_files


def _pipe() raises -> List[Int32]:
    var fds: List[Int32] = [Int32(-1), Int32(-1)]
    if external_call["pipe", Int32](fds.unsafe_ptr()) != 0:
        raise Error("cyclic_pipe_create_failed")
    return fds^


def _close(fd: Int32):
    _ = external_call["kamerton_mojo_fs_close", Int32](fd)


def _exit_child(code: Int32):
    external_call["_exit", NoneType](code)


def _unlink_if_present(var path: String):
    _ = external_call["unlink", Int32](path.as_c_string_span().ptr())


def _rmdir_if_present(var path: String) -> Bool:
    return external_call["rmdir", Int32](path.as_c_string_span().ptr()) == 0


def _path_exists(var path: String) -> Bool:
    return (
        external_call["access", Int32](path.as_c_string_span().ptr(), Int32(0))
        == 0
    )


def _any_declared_output_present(
    directory: String, fixture: _NativeArtifactFixture
) -> Bool:
    if _path_exists(directory + "/outputs/report.json"):
        return True
    for decl in fixture.request.expected_outputs():
        if _path_exists(directory + "/" + decl.path()):
            return True
    return False


@fieldwise_init
struct _SourceBinding(Movable):
    var bytes: List[UInt8]
    var env_ref: String


def _source_binding_bytes() raises -> _SourceBinding:
    var fmt_bytes: List[UInt8]
    var proto_bytes: List[UInt8]
    var commit_bytes: List[UInt8]
    var roots_bytes: List[UInt8]
    var tree_bytes: List[UInt8]
    var spec_bytes: List[UInt8]
    try:
        var meta = _build_metadata()
        var source = field(meta, "source")
        fmt_bytes = canonical(field(meta, "file_format_versions"))
        proto_bytes = canonical(field(meta, "protocol_versions"))
        commit_bytes = canonical(field(source, "commit"))
        roots_bytes = canonical(field(source, "roots"))
        tree_bytes = canonical(field(source, "tree"))
        spec_bytes = canonical(field(meta, "spec_versions"))
    except error:
        raise Error("cyclic_source_meta_failed:" + error.message())
    var body = (
        String('{"file_format_versions":')
        + String(from_utf8=fmt_bytes)
        + ',"protocol_versions":'
        + String(from_utf8=proto_bytes)
        + ',"source_commit":'
        + String(from_utf8=commit_bytes)
        + ',"source_input_paths":'
        + String(from_utf8=roots_bytes)
        + ',"source_object_format":"sha1","source_tree":'
        + String(from_utf8=tree_bytes)
        + ',"spec_versions":'
        + String(from_utf8=spec_bytes)
        + "}"
    )
    var binding: List[UInt8]
    try:
        binding = canonical(_json_value(ascii_bytes(body)))
    except error:
        raise Error("cyclic_source_binding_canonical_failed:" + error.message())
    var env_ref = (
        '{"byte_count":'
        + String(len(binding))
        + ',"path":"source-binding.json","sha256":"'
        + _hash(binding)
        + '"}'
    )
    return _SourceBinding(binding^, env_ref)


def _read_optional(path: String) -> Optional[List[UInt8]]:
    try:
        return Optional(read_file(path, 16 * 1024 * 1024))
    except _:
        return Optional[List[UInt8]]()


def _read_error_pipe(fd: Int32) -> String:
    var buf = List[UInt8](length=1024, fill=UInt8(0))
    var bytes_read = external_call["kamerton_mojo_fs_read", Int64](
        fd, buf.unsafe_ptr(), UInt64(len(buf))
    )
    if bytes_read <= 0:
        return ""
    buf.resize(Int(bytes_read), UInt8(0))
    try:
        return String(from_utf8=buf)
    except _:
        return ""


def _stage_session_directory(
    directory: String,
    fixture: _NativeArtifactFixture,
    binding_bytes: List[UInt8],
    omit_input_role: String,
) raises -> List[String]:
    _directory(directory + "/outputs")
    var writes = List[ArtifactWrite]()
    var paths = List[String]()
    for index in range(len(fixture.inputs)):
        var reference = fixture.inputs[index].reference()
        if reference.name() == omit_input_role:
            continue
        writes.append(
            ArtifactWrite(
                reference.path(), fixture.inputs[index].bytes(), False
            )
        )
        paths.append(directory + "/" + reference.path())
    writes.append(
        ArtifactWrite("source-binding.json", binding_bytes.copy(), True)
    )
    paths.append(directory + "/source-binding.json")
    _write_fixture(directory, writes^)
    return paths^


def _cleanup_session_directory(
    directory: String,
    written_paths: List[String],
    fixture: _NativeArtifactFixture,
) -> Bool:
    for path in written_paths:
        _unlink_if_present(path)
    for decl in fixture.request.expected_outputs():
        _unlink_if_present(directory + "/" + decl.path())
    _unlink_if_present(directory + "/outputs/report.json")
    var outputs_empty = _rmdir_if_present(directory + "/outputs")
    var root_empty = _rmdir_if_present(directory)
    return outputs_empty and root_empty


def run_child_session_entrypoint() -> Int32:
    """Fresh execv child entry point running real run_session with a 60s alarm."""
    _ = external_call["alarm", UInt32](UInt32(60))
    var args: List[String] = [
        "kamerton-engine-mojo",
        "train",
        "--session",
        "--report",
        "outputs/report.json",
    ]
    try:
        return run_session(args)
    except error:
        try:
            write_all(Int32(3), ascii_bytes(error.message()))
        except _:
            pass
        return error.exit_code()


def _exec_session_child(
    to_child: List[Int32],
    from_child: List[Int32],
    err_pipe: List[Int32],
    var directory: String,
    var env_ref: String,
):
    if (
        external_call["dup2", Int32](to_child[0], Int32(0)) < 0
        or external_call["dup2", Int32](from_child[1], Int32(1)) < 0
        or external_call["dup2", Int32](err_pipe[1], Int32(3)) < 0
    ):
        _exit_child(Int32(127))
    for fd in [
        to_child[0],
        to_child[1],
        from_child[0],
        from_child[1],
        err_pipe[0],
        err_pipe[1],
    ]:
        if fd > 3:
            _close(fd)
    if external_call["chdir", Int32](directory.as_c_string_span().ptr()) != 0:
        _exit_child(Int32(126))
    var env_key = String("KAMERTON_SOURCE_BINDING_REFERENCE")
    if (
        external_call["setenv", Int32](
            env_key.as_c_string_span().ptr(),
            env_ref.as_c_string_span().ptr(),
            Int32(1),
        )
        != 0
    ):
        _exit_child(Int32(125))
    var exe_path = String("/proc/self/exe")
    var flag = String("--run-child-session")
    var argv_ptrs: List[Int] = [
        Int(exe_path.as_c_string_span().ptr()),
        Int(flag.as_c_string_span().ptr()),
        0,
    ]
    _ = external_call["execv", Int32](
        exe_path.as_c_string_span().ptr(),
        argv_ptrs.unsafe_ptr(),
    )
    _ = exe_path.byte_length() + flag.byte_length()
    _exit_child(Int32(124))


struct _ParentExchange(Movable):
    var frames: List[List[UInt8]]
    var wrote_before_finish: Bool

    def __init__(
        out self, var frames: List[List[UInt8]], wrote_before_finish: Bool
    ):
        self.frames = frames^
        self.wrote_before_finish = wrote_before_finish

    def into_frames(deinit self) -> List[List[UInt8]]:
        return self.frames^


def _drive_session_parent(
    to_child_fd: Int32,
    from_child_fd: Int32,
    open_frame: String,
    commands: List[String],
    directory: String,
    fixture: _NativeArtifactFixture,
) -> _ParentExchange:
    var frames = List[List[UInt8]]()
    var wrote_early = False
    try:
        write_frame(to_child_fd, ascii_bytes(open_frame))
        var ready = read_frame(from_child_fd)
        frames.append(ready^)
        for idx in range(len(commands)):
            var cmd = commands[idx]
            write_frame(to_child_fd, ascii_bytes(cmd))
            if idx == len(commands) - 1:
                _close(to_child_fd)
            frames.append(read_frame(from_child_fd))
            if '"kind":"run"' in cmd and _any_declared_output_present(
                directory, fixture
            ):
                wrote_early = True
    except _:
        pass
    return _ParentExchange(frames^, wrote_early)


def probe_train_control_preflight(
    tag: String,
    request: EngineRequest,
    control_bytes: List[UInt8],
    expected_work_limit: Int,
) raises -> Tuple[Int32, String]:
    """Stage only train_sequence_control (no TensorPacks) and probe admit_session_inputs."""
    var pid = external_call["getpid", Int32]()
    var cwd: String
    try:
        cwd = native_cwd()
    except error:
        raise Error("cyclic_ctrl_cwd_failed:" + error.message())
    var directory = cwd + "/build/mojo/cyclic-ctrl-" + String(pid) + "-" + tag
    _directory(directory)
    var ctrl_path = String("train_sequence_control.bin")
    for reference in request.inputs():
        if reference.name() == "train_sequence_control":
            ctrl_path = reference.path()
            break
    var writes = List[ArtifactWrite]()
    writes.append(ArtifactWrite(ctrl_path, control_bytes.copy(), True))
    _write_fixture(directory, writes^)
    var code = Int32(0)
    var msg = String("")
    try:
        _ = admit_session_inputs(
            request,
            directory,
            expected_work_limit,
        )
    except error:
        code = error.exit_code()
        msg = error.message()
    _unlink_if_present(directory + "/" + ctrl_path)
    _ = _rmdir_if_present(directory)
    return (code, msg)


def run_train_session_over_pipes(
    tag: String,
    fixture: _NativeArtifactFixture,
    work_limit: Int,
    commands: List[String],
    omit_input_role: String = "",
) raises -> PipeSessionResult:
    """Execute real run_session over POSIX pipes in a clean build/mojo scratch dir."""
    var pid = external_call["getpid", Int32]()
    var cwd: String
    try:
        cwd = native_cwd()
    except error:
        raise Error("cyclic_pipe_cwd_failed:" + error.message())
    var directory = (
        cwd + "/build/mojo/cyclic-session-" + String(pid) + "-" + tag
    )
    var binding = _source_binding_bytes()
    var written_paths = _stage_session_directory(
        directory, fixture, binding.bytes, omit_input_role
    )
    var req_bytes: List[UInt8]
    try:
        req_bytes = _canonical_request_bytes(fixture.request)
    except error:
        _ = _cleanup_session_directory(directory, written_paths, fixture)
        raise Error("cyclic_pipe_req_failed:" + error.identifier())
    var open_frame = (
        String('{"kind":"open","request":')
        + String(from_utf8=req_bytes)
        + ',"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":'
        + String(work_limit)
        + "}"
    )
    var to_child = _pipe()
    var from_child = _pipe()
    var err_pipe = _pipe()
    var child = external_call["fork", Int32]()
    if child < 0:
        _ = _cleanup_session_directory(directory, written_paths, fixture)
        raise Error("cyclic_pipe_fork_failed")
    if child == 0:
        _exec_session_child(
            to_child, from_child, err_pipe, directory, binding.env_ref
        )
    _close(to_child[0])
    _close(from_child[1])
    _close(err_pipe[1])
    var exchange = _drive_session_parent(
        to_child[1], from_child[0], open_frame, commands, directory, fixture
    )
    _close(to_child[1])
    _close(from_child[0])
    var failure_msg = _read_error_pipe(err_pipe[0])
    _close(err_pipe[0])
    var status: List[Int32] = [Int32(-1)]
    _ = external_call["waitpid", Int32](child, status.unsafe_ptr(), Int32(0))
    var exit_code = (status[0] >> 8) & Int32(0xFF)
    var report = _read_optional(directory + "/outputs/report.json")
    var outputs = List[List[UInt8]]()
    for decl in fixture.request.expected_outputs():
        var data = _read_optional(directory + "/" + decl.path())
        if data:
            outputs.append(data.take())
    var no_extra = _cleanup_session_directory(directory, written_paths, fixture)
    var wrote_early = exchange.wrote_before_finish
    return PipeSessionResult(
        exit_code,
        exchange^.into_frames(),
        failure_msg,
        report^,
        outputs^,
        wrote_early,
        no_extra,
    )
