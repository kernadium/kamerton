"""Actual current-image/loaded-file closure candidates, not capability verdicts.

The Linux native port compares immutable mapped file extents to an opened
backing artifact. Its kernel-reported path has a last-component no-symlink
guard; descriptor/path identity and metadata-visible changes are checked.
Writable LOADs and unmapped bytes are not authenticated as mapped content.
Missing captures remain explicit; no label establishes support or non-use.
"""

from std.ffi import external_call
from std.memory import Pointer
from kamerton_mojo.cryptography.sha256 import _Sha256Stream
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_files import read_fd
from kamerton_mojo.runner.capability.max_gpu_link_authentication import (
    _MAPPED_LINK_QUERY_ID,
    capture_mapped_file_authentication,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.types import RunnerJsonValue
from kamerton_mojo.runner.capability.max_gpu_compiled_image import (
    observe_max_gpu_compiled_image,
    encode_max_gpu_compiled_image,
)


# Process-local opaque C allocation; never dereferenced or serialized by Mojo.
comptime MaxLinkTransportHandle = Pointer[UInt8, MutAnyOrigin]


# reference: baseline JIT process executable size observed at 142215032 bytes.
# Retain at most 256MiB for the existing random-access ELF/code-object consumers,
# leaving 126220424 bytes of tool-image growth margin. This is an input-memory
# bound (1/64 of the 16GiB developer virtual limit), not the 128MiB output-file
# limit, a capability fact, or a numerical parameter. Changing it changes which
# complete authenticated application snapshots can be captured, never EOF rules.
# Every linked image must fit this unchanged bound or refuse; that
# reference size is not a current-image measurement or permission to grow it.
comptime _MAX_APPLICATION_SNAPSHOT_BYTES = UInt64(256 * 1024 * 1024)


@fieldwise_init
struct MaxGpuLinkedImage(ImplicitlyCopyable):
    var path: String
    var byte_count: UInt64
    var sha256: String


@fieldwise_init
struct MaxGpuActualLinkClosure(Movable):
    var application_bytes: List[UInt8]
    var images: List[MaxGpuLinkedImage]
    var virtual_system_images: List[MaxGpuLinkedImage]
    var mapped_file_authentication: List[UInt8]
    var failure_stage: Optional[String]

    def copy(self) -> Self:
        return Self(
            self.application_bytes.copy(),
            self.images.copy(),
            self.virtual_system_images.copy(),
            self.mapped_file_authentication.copy(),
            self.failure_stage,
        )


def _link_text(
    handle: MaxLinkTransportHandle, field: UInt32, index: UInt32
) raises OperationFailure -> String:
    var bytes = List[UInt8](length=4096, fill=UInt8(0))
    var count = external_call["kamerton_mojo_max_link_bytes", Int64](
        handle, field, index, bytes.unsafe_ptr(), UInt64(len(bytes))
    )
    if count < 0 or count > 4096:
        raise _io("max_link_text_extent_invalid")
    bytes.resize(Int(count), UInt8(0))
    try:
        return String(from_utf8=bytes)
    except _:
        raise _io("max_link_path_encoding_unavailable")


def _read_link_fd(fd: Int32) raises OperationFailure -> List[UInt8]:
    return _read_link_fd_with_limit(fd, _MAX_APPLICATION_SNAPSHOT_BYTES)


def _read_link_fd_with_limit(
    fd: Int32, maximum: UInt64
) raises OperationFailure -> List[UInt8]:
    # Private owning reader seam; shipping always supplies its fixed application
    # cap above. Small owned unit files test the identical bound/close branch.
    if fd < 0:
        raise _io("max_link_mapped_image_fd_unavailable")
    var bytes: List[UInt8]
    try:
        bytes = read_fd(fd, maximum)
    except error:
        _ = external_call["kamerton_mojo_fs_close", Int32](fd)
        raise error
    if external_call["kamerton_mojo_fs_close", Int32](fd) != 0:
        raise _io("max_link_mapped_image_fd_close_failed")
    return bytes^


def _virtual_link_image(
    handle: MaxLinkTransportHandle, index: UInt32, path: String
) raises OperationFailure -> MaxGpuLinkedImage:
    var size = external_call["kamerton_mojo_max_link_word", Int64](
        UInt32(3), handle, index
    )
    if size <= 0 or size > 128 * 1024:
        raise _io("max_virtual_link_extent_unavailable")
    var bytes = List[UInt8](length=Int(size), fill=UInt8(0))
    if (
        external_call["kamerton_mojo_max_link_virtual_bytes", Int64](
            handle, index, bytes.unsafe_ptr(), UInt64(size)
        )
        != size
    ):
        raise _io("max_virtual_link_bytes_unavailable")
    return MaxGpuLinkedImage(path, UInt64(size), _digest(bytes))


def _hash_open_link_fd(
    fd: Int32,
    size: UInt64,
    remaining_budget: UInt64,
) raises OperationFailure -> String:
    if fd < 0 or size > remaining_budget or size > UInt64(Int64.MAX):
        raise _io("max_link_file_byte_budget_or_fd_invalid")
    if external_call["kamerton_mojo_fs_size", Int64](fd) != Int64(size):
        raise _io("max_link_file_extent_changed")
    # Fixed 64KiB input buffer. No complete DSO allocation or output file.
    var buffer = List[UInt8](length=65536, fill=UInt8(0))
    var stream = _Sha256Stream()
    var remaining = size
    while remaining != 0:
        var request = min(remaining, UInt64(len(buffer)))
        var count = external_call["kamerton_mojo_fs_read", Int64](
            fd,
            buffer.unsafe_ptr(),
            request,
        )
        if count <= 0 or UInt64(count) > request:
            raise _io("max_link_file_snapshot_truncated")
        try:
            stream.update(buffer, Int(count))
        except error:
            raise _io("max_link_file_stream:" + String(error))
        remaining -= UInt64(count)
    if (
        external_call["kamerton_mojo_fs_read", Int64](
            fd,
            buffer.unsafe_ptr(),
            UInt64(1),
        )
        != 0
    ):
        raise _io("max_link_file_snapshot_has_trailing_bytes")
    if external_call["kamerton_mojo_fs_size", Int64](fd) != Int64(size):
        raise _io("max_link_file_extent_changed")
    try:
        return stream.finish_hex()
    except error:
        raise _io("max_link_file_stream:" + String(error))


def _capture_link_file(
    handle: MaxLinkTransportHandle,
    index: UInt32,
    path: String,
    size: UInt64,
    budget: UInt64,
) raises OperationFailure -> MaxGpuLinkedImage:
    var fd = external_call["kamerton_mojo_max_link_open", Int32](handle, index)
    var sha: String
    try:
        sha = _hash_open_link_fd(fd, size, budget)
        if (
            external_call["kamerton_mojo_max_link_fd_matches", Int32](
                handle,
                index,
                fd,
            )
            != 1
        ):
            raise _io("max_link_mapped_file_identity_changed")
    except error:
        if fd >= 0:
            _ = external_call["kamerton_mojo_fs_close", Int32](fd)
        raise _io(error.message() + ":path=" + path + ":extent=" + String(size))
    if external_call["kamerton_mojo_fs_close", Int32](fd) != 0:
        raise _io(
            "max_link_file_close:path=" + path + ":extent=" + String(size)
        )
    return MaxGpuLinkedImage(path, size, sha)


def _capture_loaded_files(
    mut result: MaxGpuActualLinkClosure, handle: MaxLinkTransportHandle
) raises OperationFailure:
    var failed = external_call["kamerton_mojo_max_link_word", Int64](
        UInt32(1), handle, UInt32(0)
    )
    if failed != 0:
        var stage = _link_text(handle, 1, 0)
        raise _io(
            stage if stage.byte_length() != 0 else "max_link_capture_invalid"
        )
    var count = external_call["kamerton_mojo_max_link_word", Int64](
        UInt32(0), handle, UInt32(0)
    )
    if count <= 0 or count > 64:
        raise _io("max_link_image_count_invalid")
    # Bounded total selected closure bytes, not whole-file storage. The fixed
    # streaming buffer keeps the physical16GiB/output128MiB limits unchanged.
    var remaining_budget = UInt64(8 * 1024 * 1024 * 1024)
    _append_ascii(result.mapped_file_authentication, "[")
    var authentication_count = 0
    for index in range(Int(count)):
        var path = _link_text(handle, 0, UInt32(index))
        var kind = external_call["kamerton_mojo_max_link_word", Int64](
            UInt32(2), handle, UInt32(index)
        )
        if kind == 1:
            result.virtual_system_images.append(
                _virtual_link_image(handle, UInt32(index), path)
            )
        elif kind == 0:
            var size = external_call["kamerton_mojo_max_link_word", Int64](
                UInt32(3), handle, UInt32(index)
            )
            if size < 0:
                raise _io(
                    "max_link_file_extent_invalid:path="
                    + path
                    + ":extent="
                    + String(size)
                )
            var image = _capture_link_file(
                handle, UInt32(index), path, UInt64(size), remaining_budget
            )
            if authentication_count != 0:
                _append_ascii(result.mapped_file_authentication, ",")
            for value in capture_mapped_file_authentication(
                handle, UInt32(index), image.path, image.sha256
            ):
                result.mapped_file_authentication.append(value)
            authentication_count += 1
            result.images.append(image)
            remaining_budget -= UInt64(size)
        else:
            raise _io("max_link_image_kind_invalid")
    _append_ascii(result.mapped_file_authentication, "]")


def capture_max_gpu_link_closure() -> MaxGpuActualLinkClosure:
    var result = MaxGpuActualLinkClosure(
        List[UInt8](),
        List[MaxGpuLinkedImage](),
        List[MaxGpuLinkedImage](),
        List[UInt8](),
        Optional[String](),
    )
    var handle = Optional[MaxLinkTransportHandle]()
    try:
        var fd = external_call[
            "kamerton_mojo_fs_open_executed_application", Int32
        ]()
        result.application_bytes = _read_link_fd(fd)
        handle = external_call[
            "kamerton_mojo_max_link_capture",
            Optional[MaxLinkTransportHandle],
        ]()
        if not handle:
            raise _io("max_link_capture_allocation_unavailable")
        _capture_loaded_files(result, handle.value())
    except error:
        result.failure_stage = Optional(error.message())
    if handle:
        external_call["kamerton_mojo_max_link_release", NoneType](
            handle.value()
        )
    return result^


def _append_mapped_authentication(
    mut bytes: List[UInt8], result: MaxGpuActualLinkClosure
):
    _append_ascii(bytes, '],"mapped_file_authentication":')
    # A failed capture may leave an unfinished array or trailing comma. Never
    # let diagnostic partial bytes mask its original typed failure in parsing.
    if not result.failure_stage and len(result.mapped_file_authentication) != 0:
        for value in result.mapped_file_authentication:
            bytes.append(value)
    else:
        _append_ascii(bytes, "[]")
    _append_ascii(bytes, ',"query_id":')
    _append_json_string(bytes, _MAPPED_LINK_QUERY_ID)
    _append_ascii(bytes, ',"virtual_system_images":[')


def encode_max_gpu_link_closure(
    result: MaxGpuActualLinkClosure,
) raises OperationFailure -> RunnerJsonValue:
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"application_sha256":')
    if len(result.application_bytes) != 0:
        _append_json_string(bytes, _digest(result.application_bytes))
    else:
        _append_ascii(bytes, "null")
    _append_ascii(bytes, ',"consumed_image":')
    if len(result.application_bytes) != 0:
        var image = observe_max_gpu_compiled_image(result.application_bytes)
        for value in canonical(encode_max_gpu_compiled_image(image)):
            bytes.append(value)
    else:
        _append_ascii(bytes, "null")
    _append_ascii(bytes, ',"failure_stage":')
    if result.failure_stage:
        _append_json_string(bytes, result.failure_stage.value())
    else:
        _append_ascii(bytes, "null")
    _append_ascii(bytes, ',"loaded_files":[')
    for index in range(len(result.images)):
        if index != 0:
            _append_ascii(bytes, ",")
        ref image = result.images[index]
        _append_ascii(bytes, '{"byte_count":')
        _append_json_string(bytes, String(image.byte_count))
        _append_ascii(bytes, ',"path":')
        _append_json_string(bytes, image.path)
        _append_ascii(bytes, ',"sha256":')
        _append_json_string(bytes, image.sha256)
        _append_ascii(bytes, "}")
    _append_mapped_authentication(bytes, result)
    for index in range(len(result.virtual_system_images)):
        if index != 0:
            _append_ascii(bytes, ",")
        ref image = result.virtual_system_images[index]
        _append_ascii(bytes, '{"byte_count":')
        _append_json_string(bytes, String(image.byte_count))
        _append_ascii(bytes, ',"loader_name":')
        _append_json_string(bytes, image.path)
        _append_ascii(bytes, ',"readable_load_segment_sha256":')
        _append_json_string(bytes, image.sha256)
        _append_ascii(bytes, "}")
    _append_ascii(bytes, "]}")
    return _json_value(canonical(_json_value(bytes)))
