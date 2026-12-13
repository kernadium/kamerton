"""CPU ELF parser controls over authored bytes; no device or emitted-code proof."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.capability.max_gpu_compiled_image import (
    MaxGpuCompiledImageFacts,
    observe_max_gpu_compiled_image,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.capability.max_gpu_link_evidence import (
    capture_max_gpu_link_closure,
)
from tests.max_gpu.compiled.compiled_image_test_support import (
    _synthetic_compiled_image,
    _SYNTHETIC_GPU_OFFSET,
    _SYNTHETIC_GPU_BYTES,
)


def test_should_parse_real_host_columns_when_routine_build_output_is_running() raises:
    # Given: This test image freshly compiled by the registered host target, not a stored ELF.
    var current = capture_max_gpu_link_closure()
    if current.failure_stage:
        raise Error(
            "current_compiler_output_capture_failed:"
            + current.failure_stage.value()
        )
    # When: The same production parser consumes the actual running image.
    var observed: MaxGpuCompiledImageFacts
    try:
        observed = observe_max_gpu_compiled_image(current.application_bytes)
    except error:
        raise Error("actual_compiled_image_parse_failed:" + error.message())
    # Then: Real compiler/import-table compatibility passes, without a device-use inference.
    assert_equal(
        observed.application_sha256, _sha256_hex(current.application_bytes)
    )
    assert_equal(len(observed.needed_libraries) > 0, True)
    assert_equal(len(observed.undefined_symbols) > 0, True)


def test_should_parse_objects_and_imports_when_synthetic_elf_tables_are_complete() raises:
    # Given: An authored x86-64 ELF containing one AMDGPU object and two import columns.
    var bytes = _synthetic_compiled_image()
    var observed: MaxGpuCompiledImageFacts
    # When: the narrow consumed-image supplier reads real ELF columns.
    try:
        observed = observe_max_gpu_compiled_image(bytes)
    except error:
        raise Error("actual_compiled_image_parse_failed:" + error.message())
    # Then: Exact fixture offsets/columns and per-invocation byte identities are observed.
    assert_equal(observed.application_sha256, _sha256_hex(bytes))
    assert_equal(len(observed.code_objects), 1)
    assert_equal(observed.code_objects[0].offset, UInt64(_SYNTHETIC_GPU_OFFSET))
    assert_equal(
        observed.code_objects[0].byte_count, UInt64(_SYNTHETIC_GPU_BYTES)
    )
    var object = List[UInt8]()
    for index in range(
        _SYNTHETIC_GPU_OFFSET, _SYNTHETIC_GPU_OFFSET + _SYNTHETIC_GPU_BYTES
    ):
        object.append(bytes[index])
    assert_equal(observed.code_objects[0].sha256, _sha256_hex(object))
    assert_equal(observed.needed_libraries, [String("libunit.so")])
    assert_equal(observed.undefined_symbols, [String("unit-symbol")])


def test_should_refuse_image_when_required_elf_tables_are_invalid() raises:
    # Given: Three bounded corruptions of the same authored format fixture.
    var bytes = _synthetic_compiled_image()
    for mode in range(3):
        var invalid = bytes.copy()
        if mode == 0:
            invalid.resize(12, UInt8(0))
        elif mode == 1:
            for index in range(40, 48):
                invalid[index] = 255
        else:
            invalid[58] = 0
        var refused = False
        # When: the observed image cannot expose its required table columns.
        try:
            _ = observe_max_gpu_compiled_image(invalid)
        except _:
            refused = True
        # Then: no fabricated or incomplete code identity is admitted.
        assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
