"""Protocol-five ordinary-forward composition and retention boundaries."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from pytest import MonkeyPatch

import kamerton_canonical.engine.inference as inference_module
import kamerton_canonical.kernels.graph_elementary as elementary_module
import kamerton_canonical.kernels.graph_losses as loss_module
from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type import Float64Tensor, FloatTensor, NumericMode, Target
from kamerton_canonical.engine import BackwardRequest, backward, parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.graph_losses import loss_gradient
from kamerton_canonical.kernels.numeric_trace import NumericTraceRecorder
from kamerton_canonical.kernels.operators import NumericContext
from kamerton_canonical.runner.artifacts.activation_cache_artifacts import (
    activation_cache_records,
    validate_activation_cache_records,
)
from kamerton_canonical.runner.scenarios.ordinary_forward import (
    OrdinaryForwardResult,
    execute_ordinary_forward,
)
from tests.configuration.configuration_authority_support import produced_configuration_authority


def _forward_boundary_arguments(configuration: ConfigurationRecord) -> dict[str, Any]:
    payload, count, digest = produced_configuration_authority(configuration)
    return {
        "configuration_payload": payload,
        "configuration_byte_count": count,
        "configuration_digest": digest,
        "parameter_registry": _parameters(configuration.model_configuration),
        "input_tensor": np.asarray([[0.5, -0.25], [0.125, 0.75]], dtype=np.float32),
        "target": None,
        "batch_identity": "ordinary-forward-boundary",
        "retain_activation_cache": False,
    }


def _configuration(
    loss_identity: str | None, numeric_mode: NumericMode = "fp32"
) -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=2,
            model_width=2,
            intermediate_width=3,
            block_count=1,
            output_width=2,
            rms_epsilon=1.0e-6,
            output_bias=True,
        ),
        workload_configuration=WorkloadConfiguration(
            batch_size=2,
            loss_identity=cast(LossIdentity | None, loss_identity),
        ),
        optimizer_configuration=None,
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id=f"ordinary_forward_{numeric_mode}",
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype=numeric_mode,
            accumulation_dtype="fp64",
            storage_dtype=numeric_mode,
            materialization_permission="none",
        ),
    )


def _parameters(configuration: ModelConfiguration) -> dict[str, FloatTensor]:
    return {
        spec.name: np.full(spec.shape, 0.25, dtype=np.float32)
        for spec in parameter_specs(configuration)
    }


def _target(loss_identity: str | None) -> Target | None:
    if loss_identity == "mean_squared_error":
        return np.asarray([[0.25, -0.5], [0.75, 0.125]], dtype=np.float32)
    if loss_identity == "softmax_cross_entropy":
        return np.asarray([0, 1], dtype=np.uint32)
    return None


def _execute(
    loss_identity: str | None,
    retain_cache: bool,
    numeric_mode: NumericMode = "fp32",
) -> tuple[ConfigurationRecord, str, OrdinaryForwardResult]:
    configuration = _configuration(loss_identity, numeric_mode)
    payload, byte_count, digest = produced_configuration_authority(configuration)
    return (
        configuration,
        digest,
        execute_ordinary_forward(
            configuration_payload=payload,
            configuration_byte_count=byte_count,
            configuration_digest=digest,
            parameter_registry=_parameters(configuration.model_configuration),
            input_tensor=np.asarray([[0.5, -0.25], [0.125, 0.75]], dtype=np.float32),
            target=_target(loss_identity),
            batch_identity="ordinary-forward-batch",
            retain_activation_cache=retain_cache,
        ),
    )


@pytest.mark.parametrize(
    ("loss_identity", "retain_cache"),
    (
        pytest.param(None, False, id="output"),
        pytest.param("mean_squared_error", False, id="output-loss"),
        pytest.param(None, True, id="output-cache"),
        pytest.param("mean_squared_error", True, id="output-loss-cache"),
        pytest.param("softmax_cross_entropy", False, id="cross-entropy-loss"),
        pytest.param("softmax_cross_entropy", True, id="cross-entropy-loss-cache"),
    ),
)
@pytest.mark.parametrize("numeric_mode", ("fp32", "bf16"), ids=("fp32", "bf16"))
def test_should_return_each_forward_result_when_independently_selected(
    loss_identity: str | None, retain_cache: bool, numeric_mode: NumericMode
) -> None:
    # Given: an authenticated ordinary configuration selects target and cache independently
    # When: ordinary forward executes those selections
    configuration, digest, result = _execute(loss_identity, retain_cache, numeric_mode)

    # Then: output is mandatory while loss and the native cache match those two selections
    assert result.output.shape == (2, 2)
    assert result.output.dtype == np.dtype(np.float32)
    if numeric_mode == "bf16":
        assert not bool((result.output.view(np.uint32) & np.uint32(0xFFFF)).any())
    assert (result.loss is not None) is (loss_identity is not None)
    assert (result.activation_cache is not None) is retain_cache
    if result.loss is not None:
        expected, _ = loss_gradient(
            configuration.model_configuration,
            cast(WorkloadConfiguration, configuration.workload_configuration),
            result.output,
            cast(Target, _target(loss_identity)),
            NumericContext(numeric_mode, None),
        )
        assert result.loss.tobytes() == expected.tobytes()
    if result.activation_cache is not None:
        assert result.activation_cache.activation_record.configuration_sha256 == digest
        assert not result.activation_cache.capture_numeric_trace
        assert result.activation_cache.numeric_trace is None
        records = activation_cache_records(
            configuration.model_configuration,
            cast(WorkloadConfiguration, configuration.workload_configuration),
            result.activation_cache.activation_record,
        )
        validate_activation_cache_records(
            configuration.model_configuration,
            cast(WorkloadConfiguration, configuration.workload_configuration),
            records,
            numeric_mode=numeric_mode,
            capture_numeric_trace=False,
            batch_identity="ordinary-forward-batch",
            parameter_generation_id=(
                result.activation_cache.activation_record.parameter_generation_id
            ),
            configuration_sha256=digest,
        )


def test_should_make_a_loss_cache_available_when_backward_uses_the_exact_configuration() -> None:
    # Given: ordinary forward returns both the requested loss and retained native cache
    configuration, digest, result = _execute("mean_squared_error", True)
    cache = result.activation_cache
    assert cache is not None

    # When: backward consumes that cache under the same complete configuration identity
    backward_result = backward(
        configuration.model_configuration,
        cast(WorkloadConfiguration, configuration.workload_configuration),
        _parameters(configuration.model_configuration),
        cache,
        BackwardRequest(cast(Target, _target("mean_squared_error")), digest),
    )

    # Then: the separately returned forward loss and cached-backward loss are identical stores
    assert result.loss is not None
    assert backward_result.loss.tobytes() == result.loss.tobytes()


def test_should_refuse_a_cache_when_complete_configuration_differs() -> None:
    # Given: a backward-capable ordinary cache bound to one authenticated full configuration
    configuration, digest, result = _execute("mean_squared_error", True)
    cache = result.activation_cache
    assert cache is not None
    workload = cast(WorkloadConfiguration, configuration.workload_configuration)
    parameters = _parameters(configuration.model_configuration)
    target = cast(Target, _target("mean_squared_error"))

    # When: backward receives the same graph values under another complete configuration digest
    # Then: it refuses before consumption, and the exact authenticated configuration can retry
    with pytest.raises(ValueError, match="different complete configuration"):
        backward(
            configuration.model_configuration,
            workload,
            parameters,
            cache,
            BackwardRequest(target, "d" * 64),
        )
    retried = backward(
        configuration.model_configuration,
        workload,
        parameters,
        cache,
        BackwardRequest(target, digest),
    )
    assert np.isfinite(retried.loss)


@pytest.mark.parametrize(
    "loss_identity",
    (None, "mean_squared_error", "softmax_cross_entropy"),
    ids=("no-loss", "mse", "cross-entropy"),
)
def test_should_not_construct_reverse_records_when_cache_is_absent(
    loss_identity: str | None, monkeypatch: MonkeyPatch
) -> None:
    # Given: every reverse-record constructor is replaced by an observable refusal
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("reverse-only state was constructed")

    monkeypatch.setattr(elementary_module, "RmsCache", forbidden)
    monkeypatch.setattr(inference_module, "BlockActivationRecord", forbidden)
    monkeypatch.setattr(inference_module, "ActivationRecord", forbidden)
    monkeypatch.setattr(inference_module, "_ActivationCacheAuthority", forbidden)

    # When: either output-only or loss-producing forward explicitly omits its cache
    _, _, result = _execute(loss_identity, False)

    # Then: graph execution succeeds without constructing and discarding reverse-only state
    assert result.activation_cache is None


@pytest.mark.parametrize(
    "loss_identity",
    ("mean_squared_error", "softmax_cross_entropy"),
    ids=("mse", "cross-entropy"),
)
def test_should_omit_the_output_gradient_when_forward_loss_is_selected(
    loss_identity: str, monkeypatch: MonkeyPatch
) -> None:
    # Given: loss store calls remain observable while any gradient-store attempt is forbidden
    original = cast(
        Callable[[Float64Tensor, NumericMode, NumericTraceRecorder | None, str], FloatTensor],
        loss_module.__dict__["store_activation"],
    )

    def observed_store(
        value: Float64Tensor,
        numeric_mode: NumericMode,
        recorder: NumericTraceRecorder | None,
        site: str,
    ) -> FloatTensor:
        if site == "output_gradient":
            raise AssertionError("ordinary forward constructed an output gradient")
        return original(value, numeric_mode, recorder, site)

    monkeypatch.setattr(loss_module, "store_activation", observed_store)

    # When: each configured loss route executes without a backward-gradient store
    _, _, result = _execute(loss_identity, False)
    # Then: its requested loss is still returned
    assert result.loss is not None


@pytest.mark.parametrize(
    ("loss_identity", "target"),
    (
        pytest.param(None, np.zeros((2, 2), dtype=np.float32), id="target-without-loss"),
        pytest.param("mean_squared_error", None, id="loss-without-target"),
    ),
)
def test_should_refuse_the_selection_when_target_and_loss_disagree(
    loss_identity: str | None, target: Target | None
) -> None:
    # Given: authenticated configuration and target presence select contradictory result shapes
    configuration = _configuration(loss_identity)
    payload, byte_count, digest = produced_configuration_authority(configuration)

    # When: admission compares target presence with the selected loss
    # Then: the disagreement refuses before graph execution
    with pytest.raises(ValueError, match="target presence must match"):
        execute_ordinary_forward(
            configuration_payload=payload,
            configuration_byte_count=byte_count,
            configuration_digest=digest,
            parameter_registry=_parameters(configuration.model_configuration),
            input_tensor=np.zeros((2, 2), dtype=np.float32),
            target=target,
            batch_identity="ordinary-forward-batch",
            retain_activation_cache=False,
        )


@pytest.mark.parametrize("mutation", ("missing", "unknown"), ids=("missing", "unknown"))
def test_should_refuse_ordinary_forward_when_the_argument_set_is_not_closed(mutation: str) -> None:
    # Given: a complete ordinary-forward call with one missing or unknown argument
    arguments = _forward_boundary_arguments(_configuration(None))
    before = arguments["input_tensor"].tobytes()
    if mutation == "missing":
        arguments.pop("target")
    else:
        arguments["unknown"] = None

    # When: operation admission checks the exact argument set
    # Then: the closed-argument refusal leaves the caller input unchanged
    with pytest.raises(CanonicalReferenceError, match="arguments are incomplete or unknown"):
        execute_ordinary_forward(**arguments)
    assert arguments["input_tensor"].tobytes() == before


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    (
        pytest.param("workload_configuration", None, "requires workload_configuration", id="init"),
        pytest.param("compute_dtype", "bf16", "requires matching", id="mixed-compute-storage"),
        pytest.param("accumulation_dtype", "fp32", "requires matching", id="fp32-accumulation"),
        pytest.param("storage_dtype", "fp16", "requires matching", id="fp16-storage"),
    ),
)
def test_should_refuse_ordinary_forward_when_admitted_configuration_exceeds_its_scope(
    field: str, replacement: object, message: str
) -> None:
    # Given: an admitted configuration outside the ordinary canonical forward operation's scope
    configuration = _configuration(None)
    if field == "workload_configuration":
        configuration = replace(configuration, workload_configuration=None)
    else:
        configuration = replace(
            configuration,
            execution_configuration=replace(
                configuration.execution_configuration, **cast(dict[str, Any], {field: replacement})
            ),
        )
    arguments = _forward_boundary_arguments(configuration)
    registry = arguments["parameter_registry"]
    before = {name: value.tobytes() for name, value in registry.items()}
    input_before = arguments["input_tensor"].tobytes()

    # When: authenticated configuration reaches operation-specific admission
    # Then: it refuses without changing the live parameter registry or input tensor
    with pytest.raises(CanonicalReferenceError, match=message):
        execute_ordinary_forward(**arguments)
    assert {name: value.tobytes() for name, value in registry.items()} == before
    assert arguments["input_tensor"].tobytes() == input_before


@pytest.mark.parametrize("selection", (0, 1, "false"), ids=("zero", "one", "text"))
def test_should_refuse_ordinary_forward_when_cache_selection_is_not_boolean(
    selection: object,
) -> None:
    # Given: authenticated forward authority with a nonboolean cache-selection value
    arguments = _forward_boundary_arguments(_configuration(None))
    arguments["retain_activation_cache"] = selection
    before = arguments["input_tensor"].tobytes()

    # When: operation admission validates cache retention independently of the loss
    # Then: integer or textual truthiness cannot silently select reverse-state allocation
    with pytest.raises(CanonicalReferenceError, match="retain_activation_cache must be a boolean"):
        execute_ordinary_forward(**arguments)
    assert arguments["input_tensor"].tobytes() == before


@pytest.mark.parametrize("operation", ("value", "gradient"), ids=("value", "gradient"))
def test_should_refuse_loss_evaluation_when_the_workload_explicitly_selects_no_loss(
    operation: str,
) -> None:
    # Given: an admitted no-loss workload and otherwise valid output and target tensors
    configuration = _configuration(None)
    workload = configuration.workload_configuration
    assert workload is not None
    output = np.asarray([[0.5, -0.25], [0.125, 0.75]], dtype=np.float32)
    target = np.zeros_like(output)
    before = output.copy()

    # When: either public loss-only or loss-gradient evaluation receives the no-loss selection
    # Then: it refuses explicitly without interpreting the target or modifying output values
    with pytest.raises(CanonicalReferenceError, match="requires a nonnull loss_identity"):
        if operation == "value":
            loss_module.loss_value(
                configuration.model_configuration, workload, output, target, "fp32"
            )
        else:
            loss_gradient(
                configuration.model_configuration,
                workload,
                output,
                target,
                NumericContext("fp32", None),
            )
    np.testing.assert_array_equal(output, before)
    np.testing.assert_array_equal(target, np.zeros_like(target))
