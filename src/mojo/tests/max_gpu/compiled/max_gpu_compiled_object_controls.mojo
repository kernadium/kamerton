"""Host controls over real routine-build GPU objects; never hardware evidence."""

from std.sys import argv
from std.testing import assert_equal
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.capability.max_gpu_compiled_image import (
    MaxGpuCompiledImageFacts,
    observe_max_gpu_compiled_image,
    encode_max_gpu_compiled_image,
)
from kamerton_mojo.runner.capability.max_gpu_compiled_non_use import (
    _require_non_matrix_decode,
    _has_bytes,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical


def _non_matrix_refusal(report: String) -> String:
    try:
        _require_non_matrix_decode(report)
    except error:
        return error.message()
    return ""


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error(
            "usage: compiled-object-controls inspect IMAGE | decode REPORT"
        )
    # Same bound as the actual application snapshot owner, not an object-size
    # inference or a new capability admission. Reports fit this bound as well.
    var bytes: List[UInt8]
    try:
        bytes = read_file(args[2], UInt64(256 * 1024 * 1024))
    except error:
        raise Error("compiled_object_read_refused:" + error.message())
    if args[1] == "inspect":
        var image: MaxGpuCompiledImageFacts
        try:
            image = observe_max_gpu_compiled_image(bytes)
        except error:
            raise Error("compiled_object_image_refused:" + error.message())
        assert_equal(len(image.code_objects) > 0, True)
        var encoded: List[UInt8]
        try:
            encoded = canonical(encode_max_gpu_compiled_image(image))
        except error:
            raise Error("compiled_object_encoding_refused:" + error.message())
        print(String(from_utf8=encoded))
    elif args[1] == "decode":
        var report = String(from_utf8=bytes)
        # Real producer compatibility must be a COMPLETE successful decode.
        # Unlike a non-use refusal control, unknown instructions cannot pass.
        assert_equal(_has_bytes(bytes, "Disassembly of section .text:"), True)
        assert_equal(_has_bytes(bytes, "<unknown>"), False)
        assert_equal(_has_bytes(bytes, "error:"), False)
        var refusal = _non_matrix_refusal(report)
        if refusal.byte_length() != 0:
            # A fully decoded actual matrix instruction MUST refuse non-use;
            # retaining that refusal does not infer that a kernel executed.
            assert_equal(
                refusal,
                "max_compiled_route_non_matrix_decode_unresolved: matrix instructions or incomplete decoding block a non-use proof. Inspect the complete current-object disassembly and resolve the route or decoder; do not replace it with a source label or infer execution.",
            )
            print(
                "real_object_decode_complete non_use=unresolved execution=NoEvidence"
            )
            return
        print(
            "real_object_decode_complete non_use=decode_only execution=NoEvidence"
        )
    else:
        raise Error("unknown compiled-object control; use inspect or decode")
