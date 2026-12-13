"""Resident forward-sequence rows executed on the CPU route: support evidence only, no timing."""

import hashlib
from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.route_selection import route_identity

from kamerton_jax import engine
from kamerton_jax._internal import execution_device, jax_backend, ordinary_runtime
from kamerton_jax._internal.execution_device import JAX_CPU_ROUTE
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import ParameterRegistry
from kamerton_jax.engine.prediction import prediction_owner
from kamerton_jax.engine.prediction.prediction_owner import ResidentPredictionOwner
from kamerton_jax.runner.capabilities import resident_forward_sequence
from kamerton_jax.runner.capabilities.prepared_capability_roster import PREPARED_EXECUTION_ROUTES


@pytest.fixture
def cpu_anchor(monkeypatch: pytest.MonkeyPatch) -> Iterator[TensorView]:
    """Select the CPU route's device class and admit a real anchor on its device zero."""
    monkeypatch.setattr(execution_device._SELECTION, "current", execution_device.CPU_DEVICE)
    yield ordinary_runtime.create_device_anchor()


def _digest(row: dict[str, object]) -> str:
    return hashlib.sha256(rfc8785.dumps(cast(Any, row["resolved_execution"]))).hexdigest()


def _cpu_execution() -> RequestedExecution:
    return next(
        execution
        for execution in PREPARED_EXECUTION_ROUTES
        if route_identity(execution) == JAX_CPU_ROUTE
    )


class WhenTheCpuRouteObservesResidentForwardSequences:
    def should_execute_each_admitted_route_and_leave_the_other_device_not_started(
        self, cpu_anchor: TensorView, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a real CPU-route anchor, the complete prepared roster and a count of real probes
        probed: list[str] = []
        real_probe = engine.resident_forward_sequence_supported

        def counted_probe(
            configuration: ConfigurationRecord,
            parameters: ParameterRegistry,
            inputs: tuple[TensorView, ...],
        ) -> None:
            real_probe(configuration, parameters, inputs)
            probed.append(configuration.execution_configuration.configuration_id)

        monkeypatch.setattr(engine, "resident_forward_sequence_supported", counted_probe)

        # When: the resident probe runs the cycle for every route of the admitted CPU route
        rows = resident_forward_sequence.resident_forward_sequence_rows(cpu_anchor, JAX_CPU_ROUTE)

        # Then: one row per prepared route in digest order; only the admitted routes executed
        assert len(rows) == len(PREPARED_EXECUTION_ROUTES)
        assert [_digest(row) for row in rows] == sorted({_digest(row) for row in rows})
        for row in rows:
            execution = cast(dict[str, str], row["resolved_execution"])
            admitted = (execution["backend_id"], execution["device_id"]) == ("cpu_jax", "cpu")
            assert row["status"] == ("implemented" if admitted else "not_started")
        assert sum(row["status"] == "implemented" for row in rows) == 2
        assert sorted(probed) == ["jax_grad", "jax_grad"]


class WhenTheResidentProbeIsDeceived:
    def should_refuse_a_cached_return_when_the_owner_skips_device_work(
        self, cpu_anchor: TensorView, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an owner whose later calls return the first output without completing new work
        cached: list[TensorView] = []
        original = ResidentPredictionOwner.predict

        def cached_predict(owner: ResidentPredictionOwner, batch: TensorView) -> TensorView:
            if not cached:
                cached.append(original(owner, batch))
            return cached[0]

        monkeypatch.setattr(ResidentPredictionOwner, "predict", cached_predict)

        # When: the real resident probe runs the CPU route
        with pytest.raises(RuntimeError, match="completion count") as failure:
            resident_forward_sequence._observe_route(cpu_anchor, _cpu_execution())

        # Then: the missing completion is refused, never advertised as resident support
        assert "ordered work" in str(failure.value)

    def should_refuse_rebuilt_resources_when_a_call_replaces_the_compiled_program(
        self, cpu_anchor: TensorView, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an owner that rebuilds its compiled callable during the cycle
        original = ResidentPredictionOwner.predict

        def rebuilding_predict(owner: ResidentPredictionOwner, batch: TensorView) -> TensorView:
            output = original(owner, batch)
            owner._prediction = None
            return output

        monkeypatch.setattr(ResidentPredictionOwner, "predict", rebuilding_predict)

        # When: the real resident probe runs the CPU route
        with pytest.raises(RuntimeError, match="changed loaded compute/program") as failure:
            resident_forward_sequence._observe_route(cpu_anchor, _cpu_execution())

        # Then: a rebuilt owner is not a resident owner
        assert isinstance(failure.value, RuntimeError)

    def should_refuse_one_store_used_twice_when_two_distinct_inputs_are_required(
        self, cpu_anchor: TensorView
    ) -> None:
        # Given: the same admitted input store offered as both cycle inputs
        single = jax_backend.admit_host_array_on_device(
            np.array(((0.25, -0.5),), dtype=np.float32), cpu_anchor
        )

        # When: the engine probe checks its inputs before loading anything
        with pytest.raises(ValueError, match="two distinct input stores") as failure:
            prediction_owner.resident_forward_sequence_supported(
                cast(Any, None), cast(Any, None), (single, single)
            )

        # Then: a reused store cannot stand in for the distinct-input cycle
        assert isinstance(failure.value, ValueError)
