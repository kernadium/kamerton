"""Load-once library and ordinary option-B source controls; explicit CPU storage standing."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import jax
import numpy as np
import pytest
import rfc8785
from kamerton_canonical.configuration import WorkloadConfiguration
from kamerton_canonical.runner.protocol.report_records import EngineReport
from runner.graph.test_current_ordinary_graph import (
    _execute_host_source,
    _graph_document,
    _reference,
    _standing,
)

from engine.graph_test_support import (
    graph_configuration,
    graph_input,
    independently_rounded_bfloat16_input,
    initialize_graph_for_test,
)
from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine._differentiable_graph import ParameterArrays
from kamerton_jax.engine._execution_route import UnsupportedExecutionRouteError
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine.errors import GraphForwardError
from kamerton_jax.engine.forward import forward
from kamerton_jax.engine.parameters.parameter_registry import ParameterRegistry
from kamerton_jax.engine.prediction.prediction_owner import ResidentPredictionOwner
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.runner.__main__ import execute_ordinary_operation
from kamerton_jax.runner._ordinary_graph import tensor_records


def _owners(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ConfigurationRecord, ParameterRegistry, ParameterRegistry, TensorView]:
    """Existing graph fixtures on explicit CPU storage standing, not physical qualification."""
    _standing(monkeypatch)
    anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
    configuration = replace(
        graph_configuration(),
        workload_configuration=WorkloadConfiguration(batch_size=2, loss_identity=None),
    )
    return (
        configuration,
        initialize_graph_for_test(configuration, anchor, parameter_seed=11),
        initialize_graph_for_test(configuration, anchor, parameter_seed=12),
        graph_input(anchor),
    )


@pytest.mark.parametrize("fault", ("generation", "weights"), ids=("generation", "weights"))
def test_should_refuse_unadopted_state_when_a_loaded_owner_is_tampered(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: two actual independent stored generations, with a planted private-state fault.
    configuration, parameters, changed, batch = _owners(monkeypatch)
    with ResidentPredictionOwner(configuration, parameters) as owner:
        if fault == "generation":
            owner._parameters = changed
        else:
            object.__setattr__(
                parameters._entries[0], "_tensor_view", changed._entries[0].tensor_view
            )
        # When: the real owner authenticates its retained generation and prepared storage.
        with pytest.raises(ValueError, match=f"{fault}.*changed without adoption"):
            owner.predict(batch)
        # Then: no completion is counted for work performed against stale weights.
        assert owner.completed_forward_count == 0


def test_should_refresh_only_weights_when_an_explicit_new_generation_is_adopted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one actual owner, two actual parameter generations and its original callable.
    configuration, parameters, changed, batch = _owners(monkeypatch)
    with ResidentPredictionOwner(configuration, parameters) as owner:
        program, arrays = owner._prediction, owner._arrays
        before = np.asarray(jax_backend.copy_to_host(owner.predict(batch)))
        # When: explicit adoption prepares new compute arrays without recompiling the model.
        owner.adopt_parameters(changed)
        after = np.asarray(jax_backend.copy_to_host(owner.predict(batch)))
        with ResidentPredictionOwner(configuration, changed) as independent:
            expected = np.asarray(jax_backend.copy_to_host(independent.predict(batch)))
        # Then: exact own-path bytes follow the adopted generation, not the cached old one.
        assert owner._prediction is program
        assert all(actual is not old for actual, old in zip(owner._arrays, arrays, strict=True))
        assert owner.completed_forward_count == 2
        np.testing.assert_array_equal(after.view(np.uint32), expected.view(np.uint32))
        assert not np.array_equal(before.view(np.uint32), after.view(np.uint32))


def test_should_keep_owner_unchanged_when_adoption_repeats_the_current_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the exact currently adopted registry, not a new training update.
    configuration, parameters, _changed, _batch = _owners(monkeypatch)
    with ResidentPredictionOwner(configuration, parameters) as owner:
        program, arrays = owner._prediction, owner._arrays
        # When: adoption requests the same generation.
        with pytest.raises(ValueError, match="requires a new parameter generation"):
            owner.adopt_parameters(parameters)
        # Then: neither prepared resources nor successful completion count changes.
        assert owner._prediction is program and owner._arrays is arrays
        assert owner.completed_forward_count == 0


def test_should_keep_prepared_weights_when_new_generation_admission_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an actual loaded owner and a candidate whose complete inventory is corrupted.
    configuration, parameters, changed, batch = _owners(monkeypatch)
    with ResidentPredictionOwner(configuration, parameters) as owner:
        program, arrays, views = owner._prediction, owner._arrays, owner._parameter_views
        object.__setattr__(changed, "_entries", changed._entries[:-1])
        # When: explicit adoption cannot authenticate the candidate's descriptor denominator.
        with pytest.raises(GraphForwardError):
            owner.adopt_parameters(changed)
        # Then: no partial preparation replaces the previously adopted model.
        assert owner._parameters is parameters and owner._arrays is arrays
        assert owner._parameter_views is views and owner._prediction is program
        owner.predict(batch)
        assert owner.completed_forward_count == 1


def test_should_release_owned_resources_when_close_repeats_after_context_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an explicitly bounded loaded model lifetime.
    configuration, parameters, changed, batch = _owners(monkeypatch)
    with ResidentPredictionOwner(configuration, parameters) as owner:
        assert owner._arrays
    owner.close()
    # When: a caller tries to predict or adopt after resources have been released.
    with pytest.raises(RuntimeError, match="closed"):
        owner.predict(batch)
    with pytest.raises(RuntimeError, match="closed"):
        owner.adopt_parameters(changed)
    # Then: no weights, compute arrays or prepared callable remain owned.
    assert owner._parameters is None and not owner._arrays and owner._prediction is None


@pytest.mark.parametrize("boundary", ("construction", "adoption"), ids=("prepare", "adopt"))
def test_should_refuse_nonfinite_compute_when_owner_prepares_a_parameter_generation(
    monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    # Given: a usable owner and a planted nonfinite value at compute-store materialization.
    configuration, parameters, changed, batch = _owners(monkeypatch)
    original = GraphNumericRoute.matrix_parameter_operand

    def nonfinite(route: GraphNumericRoute, source: jax.Array) -> jax.Array:
        return jax.numpy.full_like(original(route, source), jax.numpy.nan)

    with ResidentPredictionOwner(configuration, parameters) as owner:
        arrays = owner._arrays
        operation = (
            (lambda: ResidentPredictionOwner(configuration, changed))
            if boundary == "construction"
            else (lambda: owner.adopt_parameters(changed))
        )
        # When: either owner boundary authenticates the newly materialized compute stores.
        with monkeypatch.context() as fault:
            fault.setattr(GraphNumericRoute, "matrix_parameter_operand", nonfinite)
            with pytest.raises(KernelError) as refused:
                operation()
        # Then: finite admission fails atomically and the original model remains usable.
        assert refused.value.code is KernelErrorCode.NONFINITE
        assert owner._parameters is parameters and owner._arrays is arrays
        owner.predict(batch)
        assert owner.completed_forward_count == 1


def test_should_omit_immutable_weight_scans_when_prepared_prediction_is_traced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an actual owner whose immutable compute stores passed preparation checks.
    configuration, parameters, _changed, batch = _owners(monkeypatch)
    with ResidentPredictionOwner(configuration, parameters) as owner:
        program = owner._prediction
        assert program is not None
        # When: the existing JAX tracer records the owned prediction's per-pass operations.
        graph = (
            cast(jax.stages.Wrapped, program)
            .trace(owner._arrays, jax_backend.logical_array(batch))
            .jaxpr.jaxpr
        )
        # Then: input/intermediate checks remain, but no immutable parameter is re-scanned.
        assert any(equation.primitive.name == "is_finite" for equation in graph.eqns)
        assert not any(
            equation.primitive.name == "is_finite"
            and any(operand is parameter for parameter in graph.invars[:-1])
            for equation in graph.eqns
            for operand in equation.invars
        )


def test_should_reject_fp16_when_the_public_owner_has_no_supported_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: unsupported FP16, not a removed execution-mode selector.
    configuration, parameters, _changed, _batch = _owners(monkeypatch)
    configuration = replace(
        configuration,
        execution_configuration=replace(
            configuration.execution_configuration, compute_dtype="fp16", storage_dtype="fp16"
        ),
    )
    # When: numeric route admission refuses before compute materialization.
    # Then: the public owner's narrow error retains the precise route refusal as its cause.
    with pytest.raises(GraphForwardError, match="does not implement") as caught:
        ResidentPredictionOwner(configuration, parameters)
    assert isinstance(caught.value.__cause__, UnsupportedExecutionRouteError)
    assert "bf16 or fp32" in str(caught.value.__cause__)


def test_should_round_nonexact_bf16_input_when_a_fused_prediction_consumes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: non-BF16-exact FP32 input and an independently rounded canonical store.
    configuration, parameters, _changed, _batch = _owners(monkeypatch)
    configuration = replace(
        configuration,
        execution_configuration=replace(
            configuration.execution_configuration,
            compute_dtype="bf16",
            storage_dtype="bf16",
        ),
    )
    values = np.asarray(((0.1, 0.3, -0.7), (0.9, -0.2, 0.6)), dtype=np.float32)
    rounded = independently_rounded_bfloat16_input(values)
    assert not np.array_equal(values.view(np.uint32), rounded.view(np.uint32))
    source = jax_backend.admit_host_array(values)
    expected = forward(
        configuration,
        parameters,
        jax_backend.admit_host_array(rounded),
        batch_identity="independently-rounded-input",
    ).output
    with ResidentPredictionOwner(configuration, parameters) as owner:
        # When: one owned compiled graph consumes the original unrounded FP32 source.
        actual = owner.predict(source)
        program = owner._prediction
        assert program is not None
        graph = (
            cast(jax.stages.Wrapped, program)
            .trace(owner._arrays, jax_backend.logical_array(source))
            .jaxpr.jaxpr
        )
        input_variable = graph.invars[len(owner._arrays)]
        input_rounds = [
            equation
            for equation in graph.eqns
            if equation.primitive.name == "reduce_precision"
            and len(equation.invars) == 1
            and equation.invars[0] is input_variable
        ]
        # Then: the input keeps a semantic e8m7 round, not just an elidable dtype cast.
        assert len(input_rounds) == 1
        assert input_rounds[0].params["exponent_bits"] == 8
        assert input_rounds[0].params["mantissa_bits"] == 7
        np.testing.assert_array_equal(
            np.asarray(jax_backend.copy_to_host(actual)).view(np.uint16),
            np.asarray(jax_backend.copy_to_host(expected)).view(np.uint16),
        )


def _sequence(
    directory: Path,
    count: int,
    compute: Literal["fp32", "bf16"],
) -> dict[str, Any]:
    document = _graph_document(directory, "forward", None, compute)
    first = next(source for source in document["inputs"] if source["name"] == "input")
    # Keep the first encoded role as 'input'; only the request role is numbered.
    (directory / "first.tpk").write_bytes((directory / "input.tpk").read_bytes())
    first["path"] = "first.tpk"
    first["name"] = "step_00000000_input"
    sources = [first]
    for ordinal, values in enumerate(
        (
            ((0.5, 0.25), (-0.25, 0.5)),
            ((-1.0, 0.75), (0.125, -0.375)),
            ((0.25, -0.5), (0.875, -0.125)),
        ),
        start=1,
    ):
        source = _reference(directory, "input", np.array(values, dtype="<f4"))
        name = f"input-{ordinal}.tpk"
        (directory / name).write_bytes((directory / "input.tpk").read_bytes())
        sources.append({**source, "name": f"step_{ordinal:08d}_input", "path": name})
    control = rfc8785.dumps(
        {"schema": "kamerton.forward-sequence-control/v1", "forward_count": count}
    )
    (directory / "control.json").write_bytes(control)
    document["inputs"] = [
        *(source for source in document["inputs"] if source["name"] == "parameters"),
        *sources,
        {
            "name": "forward_sequence_control",
            "contract_id": document["contract_id"],
            "media_type": "application/json",
            "path": "control.json",
            "byte_count": str(len(control)),
            "sha256": hashlib.sha256(control).hexdigest(),
        },
    ]
    return document


def _run(document: dict[str, Any], directory: Path, report_path: Path) -> EngineReport:
    return execute_ordinary_operation(json.dumps(document).encode(), directory, report_path)


@pytest.mark.parametrize(
    "compute",
    [
        pytest.param("fp32", id="fp32"),
        pytest.param("bf16", id="bf16-public-source"),
    ],
)
@pytest.mark.parametrize("count", (7, 10), ids=("last-input-two", "last-input-one"))
def test_should_finish_every_forward_when_one_loaded_owner_cycles_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compute: Literal["fp32", "bf16"],
    count: int,
) -> None:
    # Given: distinct authenticated inputs; explicit CPU standing is not GPU evidence.
    _standing(monkeypatch)
    document = _sequence(tmp_path, count, compute)
    calls: list[object] = []
    prepares: list[object] = []
    original_predict = ResidentPredictionOwner.predict
    original_prepare = ResidentPredictionOwner._prepare

    def prepare(owner: ResidentPredictionOwner, parameters: ParameterRegistry) -> ParameterArrays:
        prepares.append(parameters)
        return original_prepare(owner, parameters)

    def predict(owner: ResidentPredictionOwner, input_tensor: TensorView) -> TensorView:
        calls.append(input_tensor)
        return original_predict(owner, input_tensor)

    monkeypatch.setattr(ResidentPredictionOwner, "_prepare", prepare)
    monkeypatch.setattr(ResidentPredictionOwner, "predict", predict)
    # When: four distinct inputs cycle through seven or ten completed forwards.
    report = _run(document, tmp_path, tmp_path / "graph-outputs/report.json")
    # Then: the independent final input is never input zero, nor a reused first output.
    assert report.exit_code == 0, report
    assert len(prepares) == 1
    assert len(calls) == count
    assert len({id(call) for call in calls}) == 4
    assert all(call is calls[ordinal % 4] for ordinal, call in enumerate(calls))
    assert len(report.outputs) == 1
    reference = report.outputs[0]
    payload = (tmp_path / reference.path).read_bytes()
    assert tensor_records(payload, reference.sha256)[0].shape == (2, 2)
    ordinary = copy.deepcopy(document)
    ordinary["inputs"] = [source for source in ordinary["inputs"] if source["name"] == "parameters"]
    ordinary["inputs"].append({**document["inputs"][1 + (count - 1) % 4], "name": "input"})
    ordinary["output_directory"] = "single-output"
    ordinary["expected_outputs"][0]["path"] = "single-output/output.tpk"
    single = _run(ordinary, tmp_path, tmp_path / "single-output/report.json")
    assert single.exit_code == 0, single
    assert (tmp_path / single.outputs[0].path).read_bytes() == payload
    ordinary["inputs"][-1] = {**document["inputs"][1], "name": "input"}
    ordinary["output_directory"] = "first-output"
    ordinary["expected_outputs"][0]["path"] = "first-output/output.tpk"
    first = _run(ordinary, tmp_path, tmp_path / "first-output/report.json")
    assert first.exit_code == 0, first
    assert (tmp_path / first.outputs[0].path).read_bytes() != payload


@pytest.mark.parametrize("completed", (0, 2), ids=("completion-not-advanced", "completion-skipped"))
def test_should_fail_without_output_when_a_resident_sequence_breaks_its_owner_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed: int
) -> None:
    # Given: actual host graph work with one planted owner-boundary violation.
    _standing(monkeypatch)
    document = _sequence(tmp_path, 7, "fp32")
    monkeypatch.setattr(
        ResidentPredictionOwner, "completed_forward_count", property(lambda _: completed)
    )
    # When: the actual sequence adapter checks each completed result.
    report = _execute_host_source(document, tmp_path, tmp_path / "graph-outputs/report.json")
    # Then: invariant failure publishes no misleading final numerical output.
    assert report.exit_code == 1
    assert not report.outputs


@pytest.mark.parametrize(
    "count",
    [
        pytest.param(1, id="below-input-count"),
        pytest.param(4097, id="above-limit"),
        pytest.param(True, id="boolean"),
    ],
)
def test_should_reject_invalid_count_when_no_model_has_been_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    # Given: the ordinary sequence control has an invalid integer/count boundary.
    _standing(monkeypatch)
    document = _sequence(tmp_path, count, "fp32")
    # When: ordinary admission authenticates the closed control.
    report = _execute_host_source(document, tmp_path, tmp_path / "graph-outputs/report.json")
    # Then: usage refusal publishes no numerical output.
    assert report.exit_code == 2
    assert not report.outputs
