"""Device-free route admission and execution-failure classification controls."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.configuration import ExecutionRoute
from kamerton_mojo.engine.device_backend import ModelExecutionFailure
from kamerton_mojo.runner.optimizer.model_trainer import (
    model_trainer_error,
    model_trainer_failure,
)
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
    admit_private_max_gpu_selected_execution,
)
from kamerton_mojo.runner.types import RequestedExecution


def _execution(compute: String) -> RequestedExecution:
    return RequestedExecution(
        ExecutionRoute(
            "mojo",
            "gpu_max",
            "project_owned_max",
            "mojo_gpu_max_" + compute,
            "gpu",
            "hip_gpu0",
        ),
        "fp32",
        compute,
        "fp32",
        compute,
        "forbid",
    )


def _refusal(
    execution: RequestedExecution, selection: PrivateMaxGpuDeviceSelection
) -> String:
    try:
        admit_private_max_gpu_selected_execution(execution, selection)
    except error:
        return error.message()
    return "not_refused"


def test_should_admit_exact_private_max_rows_when_visible_mapping_is_supplied() raises:
    # Given: Both exact proposed execution identities and the observed single-HIP map.
    var selection = PrivateMaxGpuDeviceSelection(0, "hip", True, False)
    # When: Backend-free route admission runs without constructing any device.
    for compute in ["bf16", "fp32"]:
        var result = _refusal(_execution(compute), selection)
        # Then: Admission neither substitutes a route nor manufactures evidence.
        assert_equal(result, "not_refused")


def test_should_refuse_unselected_private_max_rows_when_identity_field_differs() raises:
    # Given: One-at-a-time exact row mutations, including fp16 and CPU substitution.
    var selection = PrivateMaxGpuDeviceSelection(0, "hip", True, False)
    var cases = List[RequestedExecution]()
    var execution = _execution("fp32")
    execution._route._engine_id = "different"
    cases.append(execution)
    execution = _execution("fp32")
    execution._route._backend_id = "cpu_scalar"
    cases.append(execution)
    execution = _execution("fp32")
    execution._route._provider_id = "different"
    cases.append(execution)
    execution = _execution("fp32")
    execution._route._configuration_id = "different"
    cases.append(execution)
    execution = _execution("fp32")
    execution._route._target_id = "cpu"
    cases.append(execution)
    execution = _execution("fp32")
    execution._route._device_id = "hip_gpu1"
    cases.append(execution)
    execution = _execution("fp32")
    execution._master_dtype = "bf16"
    cases.append(execution)
    execution = _execution("fp32")
    execution._compute_dtype = "fp16"
    cases.append(execution)
    execution = _execution("fp32")
    execution._accumulation_dtype = "bf16"
    cases.append(execution)
    execution = _execution("fp32")
    execution._storage_dtype = "bf16"
    cases.append(execution)
    execution = _execution("fp32")
    execution._materialization_permission = "permit"
    cases.append(execution)
    # When: Every requested execution field is independently changed.
    for candidate in cases:
        # Then: No unselected route reaches an engine or a false capability result.
        assert_equal(
            _refusal(candidate, selection),
            "max_selected_execution_not_implemented",
        )


def test_should_refuse_private_max_selection_when_mapping_or_identity_scope_is_invalid() raises:
    # Given: Wrong ordinal/API, absent mapping, and persistent physical-ID requirement.
    var execution = _execution("fp32")
    var cases: List[PrivateMaxGpuDeviceSelection] = [
        PrivateMaxGpuDeviceSelection(-1, "hip", True, False),
        PrivateMaxGpuDeviceSelection(1, "hip", True, False),
        PrivateMaxGpuDeviceSelection(0, "cuda", True, False),
        PrivateMaxGpuDeviceSelection(0, "", True, False),
        PrivateMaxGpuDeviceSelection(0, "hip", False, False),
        PrivateMaxGpuDeviceSelection(0, "hip", True, True),
    ]
    # When: Each supplied mapping is checked without any hardware call.
    for selection in cases:
        # Then: Ambiguous or stronger-than-supported identity requirements refuse.
        assert_equal(
            _refusal(execution, selection),
            "max_selected_device_mapping_not_implemented",
        )


def test_should_keep_unknown_execution_failures_when_diagnostics_resemble_known_errors() raises:
    # Given: Untyped vendor errors whose text resembles known diagnostic strings.
    for spelling in [
        "max_gpu_graph:non_finite",
        "max_gpu_graph:class_index_out_of_range",
        "allocation failed",
        "launch failed",
        "synchronization failed",
    ]:
        # When: The execution boundary receives an untyped error.
        var failure = model_trainer_error(Error(spelling))
        # Then: Diagnostic text never changes execution exit 1 into usage, I/O, or numerics.
        assert_equal(failure.exit_code(), 1)
        assert_equal(failure.message(), spelling)


def test_should_preserve_typed_categories_when_diagnostic_spelling_changes() raises:
    # Given: Categories established at origin, including a nonstandard nonfinite message.
    var failures: List[ModelExecutionFailure] = [
        ModelExecutionFailure.execution("execution detail"),
        ModelExecutionFailure.usage("class_index_out_of_range"),
        ModelExecutionFailure.non_finite("nonfinite origin detail"),
    ]
    # When: Each category crosses the runner boundary without erasure.
    for index in range(len(failures)):
        var mapped = model_trainer_failure(failures[index])
        # Then: The protocol category and its actual cause are preserved.
        assert_equal(mapped.exit_code(), Int32(index + 1))
        assert_equal(mapped.message(), failures[index].message())


def _vendor_failure() raises -> Int:
    raise Error("max_gpu_graph:non_finite")


def test_should_classify_vendor_failure_when_untyped_boundary_converts_it() raises:
    # Given: A vendor call with no typed semantic classification.
    var observed = Int32(0)
    # When: The synchronous execution boundary catches that call's Error.
    try:
        _ = _vendor_failure()
    except error:
        observed = model_trainer_error(error).exit_code()
    # Then: Matching text cannot fabricate a nonfinite category.
    assert_equal(observed, 1)


def _typed_nonfinite_failure() raises ModelExecutionFailure:
    raise ModelExecutionFailure.non_finite("typed origin")


def test_should_preserve_nonfinite_failure_when_typed_calls_propagate_directly() raises:
    # Given: A semantic non-finite check classified at its source.
    var observed = Int32(0)
    # When: The typed call propagates directly rather than through an Error callback.
    try:
        _typed_nonfinite_failure()
    except error:
        observed = model_trainer_failure(error).exit_code()
    # Then: The runner retains the nonfinite exit.
    assert_equal(observed, 3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
