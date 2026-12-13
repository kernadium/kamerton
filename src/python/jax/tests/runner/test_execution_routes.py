"""The JAX route table: one shared model code, each admitted route on its own device class."""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Never

import jax
import pytest
import rfc8785
from jax._src import xla_bridge
from jax.extend.backend import register_backend_factory
from kamerton_canonical.runner.protocol.request_records import RequestedExecution

from kamerton_jax._internal import execution_device, jax_backend, ordinary_runtime
from kamerton_jax.data_type import TensorView
from kamerton_jax.runner.__main__ import execute_ordinary_operation
from kamerton_jax.runner._ordinary_admission import resolved_execution, select_route_device
from kamerton_jax.runner.ordinary_init import execute_ordinary_init
from runner.capabilities.test_current_capability_observation import _capability_request
from runner.capabilities.test_repeatability_host import _fresh_control_completed
from runner.test_current_ordinary_init import _document

_CPU_ROUTE_FIELDS = {"backend_id": "cpu_jax", "target_id": "cpu", "device_id": "cpu"}
_STAND_IN_ACCELERATOR = "kamerton_test_accelerator"
# The pinned JAX leaves Config.update untyped; the test names it once with its types.
_update_jax_configuration: Callable[[str, str | None], None] = jax.config.update


def _on_cpu_route(document: dict[str, Any]) -> dict[str, Any]:
    """Move one GPU-route request document, including its configuration, onto the CPU route."""
    document["requested_execution"].update(_CPU_ROUTE_FIELDS)
    if document["configuration"]:
        document["configuration"]["execution_configuration"].update(_CPU_ROUTE_FIELDS)
    return document


class WhenTheRouteTableResolvesARequest:
    def should_resolve_the_cpu_route_to_itself_when_its_identity_is_requested(
        self, tmp_path: Path
    ) -> None:
        # Given: a capabilities request naming the CPU route's exact identity.
        request = _capability_request(tmp_path)
        request = replace(
            request, requested_execution=replace(request.requested_execution, **_CPU_ROUTE_FIELDS)
        )
        # When: the route table resolves the requested execution.
        resolved = resolved_execution(request)
        # Then: the admitted route resolves to itself and nothing is substituted.
        assert resolved == request.requested_execution

    @pytest.mark.parametrize(
        "fields",
        (
            pytest.param({"backend_id": "cpu_jax"}, id="cpu-backend-on-gpu-device"),
            pytest.param({"device_id": "cpu"}, id="gpu-backend-on-cpu-device"),
            pytest.param({**_CPU_ROUTE_FIELDS, "provider_id": "other"}, id="foreign-provider"),
        ),
    )
    def should_resolve_to_the_gpu_route_when_the_identity_is_not_admitted(
        self, tmp_path: Path, fields: dict[str, str]
    ) -> None:
        # Given: a request whose route fields match neither admitted route.
        request = _capability_request(tmp_path)
        request = replace(
            request, requested_execution=replace(request.requested_execution, **fields)
        )
        # When: the route table resolves the requested execution.
        resolved = resolved_execution(request)
        # Then: it resolves to the GPU route, so the caller's equality check refuses it.
        assert resolved != request.requested_execution
        assert (resolved.backend_id, resolved.device_id) == ("gpu_jax", "hip_gpu0")


class WhenAdmissionSelectsTheRouteDevice:
    @pytest.mark.parametrize(
        ("fields", "device"),
        (
            pytest.param({}, execution_device.ROCM_DEVICE, id="gpu-route"),
            pytest.param(_CPU_ROUTE_FIELDS, execution_device.CPU_DEVICE, id="cpu-route"),
        ),
    )
    def should_select_the_route_device_class_when_its_route_is_admitted(
        self,
        tmp_path: Path,
        fields: dict[str, str],
        device: execution_device.ExecutionDevice,
    ) -> None:
        # Given: one admitted route identity.
        request = _capability_request(tmp_path)
        execution: RequestedExecution = replace(request.requested_execution, **fields)
        # When: admission selects that route's device class for the process.
        select_route_device(execution)
        # Then: every later device check compares views with exactly that class.
        assert jax_backend.selected_execution_device() is device

    def should_refuse_a_device_class_when_it_is_not_one_of_the_route_devices(self) -> None:
        # Given: a device class that no route of the table names.
        foreign = replace(execution_device.CPU_DEVICE, platform="tpu")
        # When: it is offered for selection.
        with pytest.raises(ValueError, match="not one of the engine's route choices"):
            execution_device.select_execution_device(foreign)
        # Then: the process keeps its existing selection.
        assert execution_device.selected_execution_device() is execution_device.ROCM_DEVICE

    def should_refuse_another_route_device_when_the_process_already_selected_one(self) -> None:
        # Given: a one-request process whose admission selected the CPU route's device class.
        execution_device.select_execution_device(execution_device.CPU_DEVICE)
        # When: a second admission offers the GPU route's device class.
        with pytest.raises(ValueError, match="already selected another route"):
            execution_device.select_execution_device(execution_device.ROCM_DEVICE)
        # Then: the first selection stands; selecting it again changes nothing.
        execution_device.select_execution_device(execution_device.CPU_DEVICE)
        assert execution_device.selected_execution_device() is execution_device.CPU_DEVICE


class WhenTheCpuRouteStartsJax:
    def should_start_only_the_cpu_backend_when_another_accelerator_backend_is_available(
        self, request: pytest.FixtureRequest, tmp_path: Path
    ) -> None:
        if _fresh_control_completed(request):
            return
        # Given: a fresh process whose JAX has started no backend and has no platform limit,
        # plus a registered stand-in accelerator backend that records any start-up.
        assert not xla_bridge.backends_are_initialized()
        _update_jax_configuration("jax_platforms", None)
        started: list[str] = []

        def stand_in_accelerator() -> Never:
            started.append(_STAND_IN_ACCELERATOR)
            raise RuntimeError("the CPU route started an accelerator backend")

        register_backend_factory(
            _STAND_IN_ACCELERATOR, stand_in_accelerator, priority=1000, fail_quietly=False
        )
        document = _on_cpu_route(_document(tmp_path, "adamw32"))
        # When: a real CPU-route init runs through the owned runner.
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: only the CPU backend started; the stand-in accelerator was never initialized.
        assert report.exit_code == 0, (tmp_path / "outputs/report.json").read_text()
        assert started == []
        assert jax.default_backend() == "cpu"

    def should_refuse_the_device_anchor_when_a_non_cpu_backend_started_before_admission(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the CPU route selected in a process whose JAX already made a GPU its default.
        monkeypatch.setattr(execution_device._SELECTION, "current", execution_device.CPU_DEVICE)
        monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
        # When: the CPU route places its start-up device anchor.
        with pytest.raises(RuntimeError, match="started a non-CPU backend before its admission"):
            ordinary_runtime.create_device_anchor()
        # Then: no anchor is placed for a process whose default backend is not the CPU.
        assert execution_device.selected_execution_device() is execution_device.CPU_DEVICE


class WhenTheCpuRouteRunsOrdinaryInitialization:
    def should_publish_initialization_on_the_cpu_device_when_no_device_double_is_used(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a real CPU-route init request; the anchor is recorded, never replaced.
        document = _on_cpu_route(_document(tmp_path, "adamw32"))
        anchors: list[TensorView] = []
        original = ordinary_runtime.create_device_anchor

        def recorded_anchor() -> TensorView:
            anchors.append(original())
            return anchors[-1]

        monkeypatch.setattr(ordinary_runtime, "create_device_anchor", recorded_anchor)
        # When: the owned runner admits, executes and publishes the ordinary init.
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: the start-up anchor is the host CPU device and every output is published.
        assert report.exit_code == 0 and len(report.outputs) == len(document["expected_outputs"])
        assert [jax_backend.device_identity(anchor) for anchor in anchors] == [("kDLCPU", 0)]
        assert report.resolved_execution == report.requested_execution
        assert report.resolved_execution.device_id == "cpu"


class WhenTheCpuRouteRequestsCapabilities:
    def should_publish_its_own_device_tuple_and_predicates_when_the_cpu_device_executes(
        self, tmp_path: Path
    ) -> None:
        # Given: a closed CPU-route capabilities envelope; no device or probe is doubled.
        document = _on_cpu_route(json.loads(_capability_request(tmp_path).canonical_json))
        # When: the actual ordinary dispatcher runs the capabilities verb on the CPU device.
        report = execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: the CPU route publishes its own jax_cpu_device_tuple and route-named answers.
        published = json.loads((tmp_path / "outputs/report.json").read_bytes())
        assert report.exit_code == 0, published
        capabilities = published["capabilities"]
        (row,) = capabilities["device_rows"]
        device = jax.devices("cpu")[0]
        assert (row["backend_id"], row["device_id"]) == ("cpu_jax", "cpu")
        assert row["target_identity"] == {
            "scheme": "jax_cpu_device_tuple",
            "value": rfc8785.dumps(["cpu", device.device_kind, "0"]).decode(),
        }
        values = {
            answer["predicate_id"]: answer["predicate_value"]
            for answer in capabilities["predicate_rows"]
        }
        route = "python_jax.cpu_jax.project_owned_jax"
        assert values.pop(f"{route}.target_identity_observed") is True
        for dtype in ("bf16", "fp32"):
            # The executed CPU dtype witness is proof; no vendor call or tile proof is claimed.
            assert values.pop(f"{route}.{dtype}.type_present") is True
            assert values.pop(f"{route}.{dtype}.library_accelerated") == "not_claimed"
            assert values.pop(f"{route}.{dtype}.native_matrix_core_on_this_device") == "not_claimed"
        assert values == {}
        topology = row["topology"]
        caches = topology.pop("cache_hierarchy")
        slots = [
            *topology.values(),
            *(slot for level in caches.values() for slot in level.values()),
        ]
        assert len(slots) == 9 and {slot["slot_state"] for slot in slots} == {"not_exposed"}
        # One engine roster: the residency rows cover both routes' two executions each.
        assert len(capabilities["training_state_residency"]) == 4
