"""Dispatch preflight controls; no enumeration or model step executes."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.dispatch.operation_dispatch import (
    prepare_operation_artifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from tests.max_gpu.max_gpu_portable_state_tests import _request, _inputs
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)


def test_should_refuse_dispatch_when_gpu_request_substitutes_cpu_backend() raises:
    # Given: A canonical GPU target request whose backend is substituted with CPU scalar.
    var gpu = _request(False, "fp32")
    var bytes = (
        String(from_utf8=gpu._source_snapshot())
        .replace("gpu_max", "cpu_scalar")
        .replace("project_owned_max", "project_owned_scalar")
        .replace("hip_gpu0", "host_cpu")
    )
    var request = _parse(bytes)
    var inputs = _inputs(request)
    var value = _value(_fixture())
    var refusal = String("not_refused")
    # When: Operation dispatch authenticates the selected execution route.
    try:
        _ = prepare_operation_artifacts(
            request,
            inputs,
            Optional(admit_mojo_snapshot_producer(value)),
            SnapshotConsumedVersions(
                '{"graph":"unit_graph_v1"}',
                '{"tensorpack":"kamerton:tensorpack:1.0"}',
                '{"engine":"kamerton:engine_protocol:1.0"}',
            ),
        )
    except error:
        refusal = error.message()
    # Then: CPU backend substitution under GPU target refuses before any runtime mapping query.
    assert_equal(refusal, "max_selected_execution_not_implemented")


def test_should_refuse_dispatch_when_bound_input_bytes_change() raises:
    # Given: Input bytes change after the bf16 request authenticates its inputs.
    var request = _request(False, "bf16")
    var inputs = _inputs(request)
    inputs[0]._bytes[0] ^= UInt8(1)
    var value = _value(_fixture())
    var code = Int32(-1)
    # When: Operation dispatch rechecks those retained bytes.
    try:
        _ = prepare_operation_artifacts(
            request,
            inputs,
            Optional(admit_mojo_snapshot_producer(value)),
            SnapshotConsumedVersions(
                '{"graph":"unit_graph_v1"}',
                '{"tensorpack":"kamerton:tensorpack:1.0"}',
                '{"engine":"kamerton:engine_protocol:1.0"}',
            ),
        )
    except error:
        code = error.exit_code()
    # Then: Input authentication fails before any runtime mapping query.
    assert_equal(code, Int32(4))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
