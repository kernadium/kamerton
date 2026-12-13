"""Device-free cold-state MAX adapters; no fabricated GPU numerical producer."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.dispatch.dispatch_types import (
    DispatchRoute,
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.dispatch.operation_dispatch import (
    _dispatch_operation_route,
    _prepare_initialization_for_target,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import EngineRequest
from tests.byte_support import _bytes
from tests.engine.engine_state_dump_tests import _dump
from tests.graph.graph_forward_support import _initialize, _model
from tests.ordinary.ordinary_initialization_tests import _init_request
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)


def _request(training: Bool, dtype: String) raises -> EngineRequest:
    var bytes = (
        _init_request(training)
        .replace("cpu_scalar", "gpu_max")
        .replace("project_owned_scalar", "project_owned_max")
        .replace("host_cpu", "hip_gpu0")
    )
    bytes = bytes.replace(
        "mojo_gpu_max_dtype_conversion_test",
        "mojo_gpu_max_" + dtype,
    )
    bytes = bytes.replace('"target_id":"cpu"', '"target_id":"gpu"')
    bytes = bytes.replace(
        '"compute_dtype":"fp32"', '"compute_dtype":"' + dtype + '"'
    )
    bytes = bytes.replace(
        '"storage_dtype":"fp32"', '"storage_dtype":"' + dtype + '"'
    )
    # The shared init shape fixture uses a synthetic seed digest. Bind
    # these tests to the actual immutable seed bytes before invoking admission.
    bytes = bytes.replace(
        "53d8c1acaaac7930dc43c64a7fdadf2d3169ffcd2a75a8facfc93d1343b89584",
        _hash(_bytes('{"parameter_seed":"0x0000000000000001"}')),
    )
    return _parse(bytes)


def _inputs(request: EngineRequest) -> List[RunnerInputPayload]:
    var inputs = List[RunnerInputPayload]()
    inputs.append(
        RunnerInputPayload(
            request.inputs()[0],
            _bytes('{"parameter_seed":"0x0000000000000001"}'),
        )
    )
    return inputs^


def _exercise(training: Bool) raises:
    var independent = _initialize(_model(), 1)
    var expected = _dump(independent).bytes()
    for dtype in ["fp32", "bf16"]:
        var request = _request(training, dtype)
        var inputs = _inputs(request)
        var outputs: List[RunnerOutputPayload]
        var provenance: Bool
        try:
            var actual = _prepare_initialization_for_target(
                request,
                inputs,
                ExecutionTarget.max_gpu(
                    Optional(
                        PrivateMaxGpuDeviceSelection(0, "hip", True, False)
                    )
                ),
            )
            outputs = actual.outputs()
            provenance = Bool(actual.provenance())
        except error:
            raise Error("unexpected_private_max_init:" + error.message())
        assert_equal(len(outputs), 5 if training else 2)
        assert_equal(outputs[0].bytes(), expected)
        assert_equal(provenance, False)


def test_should_prepare_private_graph_init_when_max_state_is_cold() raises:
    # Given: Authenticated seed bytes and independent graph parameter expectations.
    # When: The backend-free private MAX initializer prepares both dtype routes.
    _exercise(False)
    # Then: Both graph artifacts match the CPU-family bytes without device execution.


def test_should_prepare_private_training_init_when_max_state_is_cold() raises:
    # Given: Authenticated seed bytes and OPT-STATE-001 initialization expectations.
    # When: The backend-free private MAX initializer prepares both dtype routes.
    _exercise(True)
    # Then: All five artifacts remain producer-free without device execution.


def test_should_refuse_before_prng_state_when_max_initialization_input_changes() raises:
    # Given: A correctly bound private MAX seed input whose retained bytes are changed.
    var request = _request(False, "fp32")
    var inputs = _inputs(request)
    inputs[0]._bytes[0] ^= UInt8(1)
    var code = Int32(-1)
    # When: The initialization adapter authenticates that changed input.
    try:
        _ = _prepare_initialization_for_target(
            request,
            inputs,
            ExecutionTarget.max_gpu(
                Optional(PrivateMaxGpuDeviceSelection(0, "hip", True, False))
            ),
        )
    except error:
        code = error.exit_code()
    # Then: Digest refusal occurs before PRNG state is produced.
    assert_equal(code, Int32(4))


def test_should_refuse_without_fabricated_producer_when_max_dump_mapping_is_unobserved() raises:
    # Given: A private MAX dump request and schema-only producer with unobserved mapping.
    var request = _request(False, "fp32")
    var inputs = _inputs(request)
    var value = _value(_fixture())
    var refusal = String("not_refused")
    # When: The dispatch dump route checks the selected device mapping.
    try:
        _ = _dispatch_operation_route(
            DispatchRoute.dump_activations,
            ExecutionTarget.max_gpu(
                Optional(PrivateMaxGpuDeviceSelection(0, "hip", False, False))
            ),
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
    # Then: Unobserved mapping refuses without a fabricated numerical producer.
    assert_equal(refusal, "max_selected_device_mapping_not_implemented")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
