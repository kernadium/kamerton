"""Fail-closed ExecutionTarget resolution for CPU, MAX GPU, and unknown targets."""

from std.ffi import external_call
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    apply_default_max_gpu_memory_manager_policy,
)
from kamerton_mojo.runner.dispatch.operation_dispatch import (
    prepare_operation_artifacts,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.native.native_paths import (
    apply_default_max_gpu_memory_manager_env,
    native_environment,
)
from kamerton_mojo.runner.session.process import run_session
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from tests.max_gpu.max_gpu_portable_state_tests import _inputs, _request
from tests.ordinary.ordinary_initialization_tests import _init_request
from tests.runner.runner_dispatch_test_support import _parse

comptime _MEMORY_MANAGER_ENV = (
    "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT"
)


def test_should_resolve_cpu_and_gpu_targets_when_target_id_is_supported() raises:
    # Given: Canonical CPU and MAX GPU initialization requests.
    var cpu_request = _parse(_init_request(False))
    var gpu_request = _request(False, "fp32")
    # When: ExecutionTarget.from_request resolves each supported target_id.
    var cpu_target: ExecutionTarget
    var gpu_target: ExecutionTarget
    try:
        cpu_target = ExecutionTarget.from_request(cpu_request)
        gpu_target = ExecutionTarget.from_request(gpu_request)
    except error:
        raise Error("supported_execution_target_refused:" + error.message())
    # Then: Only "cpu" resolves CPU and "gpu" resolves MAX GPU.
    assert_equal(cpu_target.is_cpu(), True)
    assert_equal(gpu_target.is_cpu(), False)


def test_should_refuse_unknown_target_ids_when_resolving_execution_target() raises:
    # Given: Requests whose target_id is neither "cpu" nor "gpu".
    var base = String(from_utf8=_request(False, "fp32")._source_snapshot())
    for unknown in [String("tpu"), String(""), String("cuda")]:
        var mutated = base.replace(
            '"target_id":"gpu"', '"target_id":"' + unknown + '"'
        )
        var request = _parse(mutated)
        var refused = False
        var exit_code = Int32(0)
        var unimplemented = False
        var message = String("")
        # When: ExecutionTarget.from_request inspects each unsupported target_id.
        try:
            _ = ExecutionTarget.from_request(request)
        except error:
            refused = True
            exit_code = error.exit_code()
            unimplemented = error.is_unimplemented()
            message = error.message()
        # Then: Each unsupported target fails closed with exit 1 and the exact target_id.
        assert_equal(refused, True, unknown)
        assert_equal(exit_code, Int32(1), unknown)
        assert_equal(unimplemented, True, unknown)
        assert_equal(
            message, "unsupported_execution_target:target_id=" + unknown
        )


def test_should_refuse_unknown_target_before_gpu_visibility_when_dispatching_operation() raises:
    # Given: An authenticated initialization request with an unsupported target_id.
    var base = String(from_utf8=_request(False, "fp32")._source_snapshot())
    var request = _parse(base.replace('"target_id":"gpu"', '"target_id":"tpu"'))
    var inputs = _inputs(request)
    var refused = False
    var exit_code = Int32(0)
    var message = String("")
    # When: Operation dispatch admits the request and resolves its target.
    try:
        _ = prepare_operation_artifacts(
            request,
            inputs,
            Optional[MojoSnapshotProducerIdentity](),
            SnapshotConsumedVersions(
                '{"graph":"unit_graph_v1"}',
                '{"tensorpack":"kamerton:tensorpack:1.0"}',
                '{"engine":"kamerton:engine_protocol:1.0"}',
            ),
        )
    except error:
        refused = True
        exit_code = error.exit_code()
        message = error.message()
    # Then: Dispatch fails closed with unsupported_execution_target before any device query.
    assert_equal(refused, True)
    assert_equal(exit_code, Int32(1))
    assert_equal(message, "unsupported_execution_target:target_id=tpu")


def _configure_memory_policy_env(
    var key: String, preset: Optional[String]
) -> Bool:
    if preset:
        var value = preset.value().copy()
        return (
            external_call["setenv", Int32](
                key.as_c_string_span().ptr(),
                value.as_c_string_span().ptr(),
                Int32(1),
            )
            == 0
        )
    return external_call["unsetenv", Int32](key.as_c_string_span().ptr()) == 0


def _invoke_memory_policy_route(route: Int) -> Int32:
    if route == 0:
        try:
            apply_default_max_gpu_memory_manager_policy()
            return 0
        except _:
            return 12
    if route == 1:
        try:
            apply_default_max_gpu_memory_manager_env()
            return 0
        except _:
            return 13
    try:
        _ = run_session(List[String]())
        return 14
    except error:
        return 0 if error.message() == "invalid_session_invocation" else 17


def _run_memory_policy_child_body(
    route: Int, preset: Optional[String], expected: String
) -> Int32:
    if not _configure_memory_policy_env(_MEMORY_MANAGER_ENV, preset):
        return 10
    var invoked = _invoke_memory_policy_route(route)
    if invoked != 0:
        return invoked
    try:
        var observed = native_environment(_MEMORY_MANAGER_ENV)
        if not observed or observed.value() != expected:
            return 15
    except _:
        return 16
    return 0


def _run_memory_policy_child(
    route: Int, preset: Optional[String], expected: String
) raises -> Int32:
    var pid = external_call["fork", Int32]()
    if pid < 0:
        raise Error("memory_policy_child_fork_failed")
    if pid == 0:
        external_call["_exit", NoneType](
            _run_memory_policy_child_body(route, preset, expected)
        )
    var status: List[Int32] = [Int32(-1)]
    var waited = external_call["waitpid", Int32](
        pid, status.unsafe_ptr(), Int32(0)
    )
    if waited != pid:
        raise Error("memory_policy_child_wait_failed")
    return status[0]


def test_should_default_gpu_memory_policy_to_zero_when_env_is_unset() raises:
    # Given: Fresh child processes with MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT unset.
    var unset = Optional[String]()
    # When: Engine policy, runner env, and direct run_session entry paths apply the default.
    var policy_status = _run_memory_policy_child(0, unset, "0")
    var runner_status = _run_memory_policy_child(1, unset, "0")
    var session_status = _run_memory_policy_child(2, unset, "0")
    # Then: Every Mojo entry path populates the memory-manager variable with "0".
    assert_equal(policy_status, Int32(0))
    assert_equal(runner_status, Int32(0))
    assert_equal(session_status, Int32(0))


def test_should_preserve_gpu_memory_policy_override_when_env_is_preset() raises:
    # Given: Fresh child processes with an explicit caller memory-manager percentage set.
    # When: Engine policy, runner env, and direct run_session entry paths apply the default.
    var policy_status = _run_memory_policy_child(
        0, Optional(String("25")), "25"
    )
    var runner_status = _run_memory_policy_child(
        1, Optional(String("35")), "35"
    )
    var session_status = _run_memory_policy_child(
        2, Optional(String("40")), "40"
    )
    # Then: Every Mojo entry path preserves the caller override verbatim.
    assert_equal(policy_status, Int32(0))
    assert_equal(runner_status, Int32(0))
    assert_equal(session_status, Int32(0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
