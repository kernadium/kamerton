"""Request-relative lexical paths and component-boundary publication containment."""

from std.collections import List
from std.ffi import external_call
from std.sys import get_defined_string, is_defined

from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _unimplemented,
)

comptime MAXIMUM_ENVIRONMENT_BYTE_COUNT = 4096


def build_repository_root(
    unavailable_reason: String,
) raises OperationFailure -> String:
    comptime if is_defined["KAMERTON_REPOSITORY_ROOT"]():
        return String(get_defined_string["KAMERTON_REPOSITORY_ROOT"]())
    else:
        raise _unimplemented(unavailable_reason)


def apply_default_max_gpu_memory_manager_env() raises OperationFailure:
    """Apply the single-source, set-once MAX AsyncRT memory-manager default."""
    if (
        external_call[
            "kamerton_mojo_max_gpu_apply_default_memory_policy", Int32
        ]()
        != 0
    ):
        raise _io("native_environment_unavailable")


def native_environment(
    var variable_name: String,
) raises OperationFailure -> Optional[String]:
    """Copy exact environment presence/bytes through the existing bounded native seam."""
    # Preserve the existing finite native-environment transport capacity.
    var value_bytes = List[UInt8]()
    value_bytes.resize(MAXIMUM_ENVIRONMENT_BYTE_COUNT, UInt8(0))
    var byte_count = external_call["kamerton_mojo_environment_copy", Int64](
        variable_name.as_c_string_span().ptr(),
        value_bytes.unsafe_ptr(),
        UInt64(len(value_bytes)),
    )
    if byte_count == -2:
        return Optional[String]()
    if byte_count < 0 or UInt64(byte_count) > UInt64(len(value_bytes)):
        raise _io("native_environment_unavailable")
    value_bytes.resize(Int(byte_count), UInt8(0))
    try:
        return Optional(String(from_utf8=value_bytes))
    except _:
        raise _io("native_environment_unavailable")


def answer_directory(
    repository_root: String, logical_root: String
) raises OperationFailure -> String:
    """Relocate current data only; read_file retains regular/no-symlink byte custody."""
    var configured = native_environment("KAMERTON_ANSWERS_ROOT")
    var root = repository_root.copy()
    if configured:
        root = configured.value().copy()
    return _answer_directory_from_root(root, logical_root)


def _answer_directory_from_root(
    root: String, logical_root: String
) raises OperationFailure -> String:
    """Validate physical placement; actual reads still own filesystem custody and hashes."""
    if (
        logical_root != "docs/evidence/goldens/v1"
        and logical_root != "docs/evidence/goldens/tolerance-calibration"
    ):
        raise _io("foreign_answer_store")
    if absolute_path("/", root) != root:
        raise _io("answer_root_must_be_absolute")
    return absolute_path(root, logical_root)


def native_cwd() raises OperationFailure -> String:
    var bytes = List[UInt8](length=4096, fill=0)
    var count = external_call["kamerton_mojo_fs_cwd", Int64](
        bytes.unsafe_ptr(), UInt64(len(bytes))
    )
    if count < 0:
        raise _io("current_directory_unavailable")
    try:
        return String(from_utf8=bytes[: Int(count)])
    except _:
        raise _io("current_directory_not_utf8")


def _append_path_component(
    mut components: List[String], component: String
) raises OperationFailure:
    if component == "..":
        if len(components) == 0:
            raise _io("native_path_escapes_filesystem_root")
        _ = components.pop()
    elif component != "" and component != ".":
        components.append(component)


def absolute_path(
    base: String, declared: String
) raises OperationFailure -> String:
    var declared_bytes = declared.as_bytes()
    if len(declared_bytes) == 0:
        raise _io("empty_native_path")
    var joined = declared if declared_bytes[0] == 47 else base + "/" + declared
    var bytes = joined.as_bytes()
    if len(bytes) == 0 or bytes[0] != 47:
        raise _io("native_path_base_not_absolute")
    var components = List[String]()
    var start = 1
    for index in range(1, len(bytes) + 1):
        if index < len(bytes) and bytes[index] == 0:
            raise _io("native_path_contains_nul")
        if index == len(bytes) or bytes[index] == 47:
            var component_bytes = List[UInt8]()
            for position in range(start, index):
                component_bytes.append(bytes[position])
            var component: String
            try:
                component = String(from_utf8=component_bytes)
            except _:
                raise _io("native_path_not_utf8")
            _append_path_component(components, component)
            start = index + 1
    var result = String("")
    for component in components:
        result += "/" + component
    return "/" if result == "" else result


def parent_path(absolute: String) raises OperationFailure -> String:
    var bytes = absolute.as_bytes()
    var separator = -1
    for index in range(len(bytes)):
        if bytes[index] == 47:
            separator = index
    if separator < 0 or separator == len(bytes) - 1:
        raise _io("native_artifact_has_no_filename")
    if separator == 0:
        return "/"
    var parent = List[UInt8]()
    for index in range(separator):
        parent.append(bytes[index])
    try:
        return String(from_utf8=parent)
    except _:
        raise _io("native_parent_not_utf8")


def require_contained(
    root: String, destination: String
) raises OperationFailure:
    var root_bytes = root.as_bytes()
    var destination_bytes = destination.as_bytes()
    if root == "/":
        if len(destination_bytes) > 1:
            return
    elif (
        len(destination_bytes) > len(root_bytes)
        and destination_bytes[len(root_bytes)] == 47
    ):
        var matches = True
        for index in range(len(root_bytes)):
            matches = matches and root_bytes[index] == destination_bytes[index]
        if matches:
            return
    raise _io("publication_path_escapes_output_directory")
