"""CPU boundary controls for inactive target observation, never capability/GPU evidence."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request

from kamerton_jax._internal import (
    capability_runtime,
    execution_device,
    jax_backend,
    ordinary_runtime,
)
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine.capability.capability_observation import (
    JAX_COMPUTE_CAPABILITY_SCHEME,
    JAX_CPU_DEVICE_TUPLE_SCHEME,
    CapabilityRuntimeDevice,
    CapabilityTargetNotObservedError,
    jax_cpu_device_tuple,
    observe_capability_target,
    require_capability_device,
)
from kamerton_jax.runner.__main__ import execute_ordinary_operation
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner._ordinary_publication import OrdinaryPublication
from kamerton_jax.runner.capabilities import _capability_admission
from kamerton_jax.runner.capabilities._capability_admission import admit_capabilities
from runner.test_current_ordinary_init import _document


class _Observation:
    def __init__(self, observed: CapabilityRuntimeDevice, *, executable: bool = True) -> None:
        self.observed = observed
        self.executable = executable
        self.calls: list[str] = []

    def reauthenticate_view(self, anchor: TensorView) -> None:
        jax_backend.reauthenticate_view(anchor)
        self.calls.append("authenticate")

    def is_executable_route_device(self, _anchor: TensorView) -> bool:
        self.calls.append("physical_boundary_double")
        return self.executable

    def observe_runtime_device(self, _anchor: TensorView) -> CapabilityRuntimeDevice:
        self.calls.append("observe")
        return self.observed


def _anchor() -> TensorView:
    return jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))


def _gpu_observation(
    value: str, runtime_id: int, storage_id: int, kind: str
) -> CapabilityRuntimeDevice:
    """A GPU-route compute_capability observation from the explicit property double."""
    return CapabilityRuntimeDevice(
        value, runtime_id, storage_id, kind, JAX_COMPUTE_CAPABILITY_SCHEME
    )


def _cpu_observation(
    value: str, runtime_id: int, storage_id: int, kind: str
) -> CapabilityRuntimeDevice:
    """A CPU-route device-tuple observation from the explicit property double."""
    return CapabilityRuntimeDevice(value, runtime_id, storage_id, kind, JAX_CPU_DEVICE_TUPLE_SCHEME)


# Simulated runtime answer: the ISA a synthetic GPU observation reports.
_SIMULATED_GPU_ISA = "gfx1151"
_CPU_DEVICE_ZERO = jax_cpu_device_tuple("cpu", "cpu", 0)
_GPU_ROUTE_DEVICE = execution_device.ROCM_DEVICE
_CPU_ROUTE_DEVICE = execution_device.CPU_DEVICE


@pytest.fixture
def cpu_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Select the CPU route's device class; monkeypatch restores the GPU default afterwards."""
    monkeypatch.setattr(execution_device._SELECTION, "current", execution_device.CPU_DEVICE)


class WhenInactiveCapabilityObservationAuthenticatesOneDevice:
    def should_retain_exact_runtime_token_when_selected_device_joins_storage(self) -> None:
        # Given: host storage and an explicitly synthetic runtime-property boundary
        observed = _gpu_observation("gfx1151:synthetic-test", 0, 0, "test-kind")
        operations = _Observation(observed)

        # When: the engine authenticates both sides of the direct observation
        result = observe_capability_target(_anchor(), operations)

        # Then: no inferred/normalized target or route advertisement replaces the raw value
        assert result is observed
        assert operations.calls == [
            "authenticate",
            "physical_boundary_double",
            "observe",
            "authenticate",
        ]

    @pytest.mark.parametrize(
        ("route_device", "observed"),
        (
            pytest.param(
                _GPU_ROUTE_DEVICE, _gpu_observation("", 0, 0, "test"), id="missing_target"
            ),
            pytest.param(
                _GPU_ROUTE_DEVICE, _gpu_observation(" gfx1151", 0, 0, "test"), id="leading_space"
            ),
            pytest.param(
                _GPU_ROUTE_DEVICE, _gpu_observation("gfx1151\n", 0, 0, "test"), id="trailing_space"
            ),
            pytest.param(
                _GPU_ROUTE_DEVICE,
                _gpu_observation(_SIMULATED_GPU_ISA, 1, 1, "test"),
                id="foreign_device",
            ),
            pytest.param(
                _GPU_ROUTE_DEVICE,
                _gpu_observation(_SIMULATED_GPU_ISA, 0, 1, "test"),
                id="crossed_storage",
            ),
            pytest.param(
                _GPU_ROUTE_DEVICE, _gpu_observation(_SIMULATED_GPU_ISA, 0, 0, ""), id="missing_kind"
            ),
            pytest.param(
                _GPU_ROUTE_DEVICE,
                _gpu_observation(_SIMULATED_GPU_ISA, False, 0, "test"),
                id="boolean_device",
            ),
            pytest.param(
                _GPU_ROUTE_DEVICE,
                CapabilityRuntimeDevice(
                    _SIMULATED_GPU_ISA, 0, 0, "test", "julia_machine_cpu_tuple"
                ),
                id="foreign_scheme",
            ),
            pytest.param(
                _GPU_ROUTE_DEVICE,
                _cpu_observation(_CPU_DEVICE_ZERO, 0, 0, "cpu"),
                id="cpu_tuple_on_gpu_route",
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE,
                _cpu_observation(jax_cpu_device_tuple("gpu", "cpu", 0), 0, 0, "cpu"),
                id="cpu_route_gpu_platform",
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE,
                _cpu_observation(jax_cpu_device_tuple("cpu", "cpu", 1), 1, 1, "cpu"),
                id="cpu_route_device_one",
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE,
                _cpu_observation(_CPU_DEVICE_ZERO, 0, 1, "cpu"),
                id="cpu_route_crossed_storage",
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE,
                _cpu_observation(jax_cpu_device_tuple("cpu", "", 0), 0, 0, ""),
                id="cpu_route_empty_kind",
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE,
                _cpu_observation(jax_cpu_device_tuple("cpu", "other", 0), 0, 0, "cpu"),
                id="cpu_route_crossed_kind",
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE,
                _cpu_observation('["cpu", "cpu", "0"]', 0, 0, "cpu"),
                id="cpu_route_reframed_tuple",
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE,
                _cpu_observation('["cpu","cpu","00"]', 0, 0, "cpu"),
                id="cpu_route_padded_id",
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE, _cpu_observation("", 0, 0, "cpu"), id="cpu_route_empty_value"
            ),
            pytest.param(
                _CPU_ROUTE_DEVICE,
                _gpu_observation(_SIMULATED_GPU_ISA, 0, 0, "cpu"),
                id="gpu_token_on_cpu_route",
            ),
        ),
    )
    def should_refuse_when_runtime_property_or_selected_device_join_is_absent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        route_device: execution_device.ExecutionDevice,
        observed: CapabilityRuntimeDevice,
    ) -> None:
        # Given: the route's selection and a malformed property, ordinal, tuple or scheme
        monkeypatch.setattr(execution_device._SELECTION, "current", route_device)
        operations = _Observation(observed)

        # When: the engine admits the observation on that route
        with pytest.raises(CapabilityTargetNotObservedError):
            observe_capability_target(_anchor(), operations)

        # Then: no target identity, strict battery or capability advertisement is fabricated
        assert operations.calls == ["authenticate", "physical_boundary_double", "observe"]

    def should_refuse_before_property_read_when_storage_is_not_physical_rocm(self) -> None:
        # Given: genuine host storage rather than an executable ROCm allocation
        operations = _Observation(
            _gpu_observation(_SIMULATED_GPU_ISA, 0, 0, "test"), executable=False
        )

        # When: the physical-device predicate is false
        with pytest.raises(CapabilityTargetNotObservedError):
            observe_capability_target(_anchor(), operations)

        # Then: the property reader never runs
        assert operations.calls == ["authenticate", "physical_boundary_double"]

    def should_not_guess_target_from_device_kind_when_prescribed_property_is_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the real CPU JAX device has a kind, but no ROCm compute_capability token
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        anchor = _anchor()

        # When: the adapter reads the selected CPU device's actual absent property
        with pytest.raises(CapabilityTargetNotObservedError, match="compute_capability"):
            capability_runtime.observe_runtime_device(anchor)

        # Then: no property was synthesized from its available device_kind
        device = next(iter(jax_backend.logical_array(anchor).devices()))
        assert getattr(device, "compute_capability", None) is None


@pytest.mark.usefixtures("cpu_selection")
class WhenTheCpuRouteObservesItsDeviceTuple:
    def should_retain_the_exact_tuple_when_it_names_the_cpu_route_device_zero(self) -> None:
        # Given: the CPU route's selection and a synthetic observation of its device zero
        observed = _cpu_observation(_CPU_DEVICE_ZERO, 0, 0, "cpu")
        operations = _Observation(observed)

        # When: the engine authenticates both sides of the direct observation
        result = observe_capability_target(_anchor(), operations)

        # Then: the framed tuple is retained exactly, with no normalization or substitution
        assert result is observed
        assert result.target_identity_value == '["cpu","cpu","0"]'

    def should_read_the_tuple_from_the_anchor_device_when_the_cpu_device_executes(self) -> None:
        # Given: a real CPU-route anchor on the jax.devices("cpu") device zero, no double
        anchor = ordinary_runtime.create_device_anchor()

        # When: the adapter reads the target identity of the device owning the anchor
        observed = capability_runtime.observe_runtime_device(anchor)

        # Then: platform, device_kind and id come from that one Device, framed once
        (device,) = jax_backend.logical_array(anchor).devices()
        assert observed == _cpu_observation(
            jax_cpu_device_tuple("cpu", device.device_kind, 0), 0, 0, device.device_kind
        )
        require_capability_device(observed)


def _capability_request(directory: Path) -> ParsedRequest:
    document = _document(directory, None)
    document.update(
        verb="capabilities",
        configuration={},
        inputs=[],
        expected_outputs=[
            {
                "name": "capability_evidence",
                "contract_id": "kamerton:engine_protocol:1.0",
                "media_type": "application/json",
                "path": "outputs/capability.json",
            }
        ],
    )
    return parse_request(json.dumps(document).encode())


class WhenTheCapabilityEnvelopeIsAdmitted:
    def should_pin_one_artifact_when_closed_envelope_selects_actual_source_mode(
        self, tmp_path: Path
    ) -> None:
        # Given: the closed public envelope and a fresh report destination
        request = _capability_request(tmp_path)
        publication = OrdinaryPublication("outputs", tmp_path, tmp_path / "outputs/report.json")

        # When: admission pins the declared evidence artifact
        assert (
            admit_capabilities(request, tmp_path, publication)
            == tmp_path / "outputs/capability.json"
        )

        # Then: admission alone publishes nothing and proves no runtime capability
        assert not (tmp_path / "outputs").exists()


class WhenPublicCapabilitiesRejectsMalformedRequests:
    @pytest.mark.parametrize(
        "defect",
        (
            pytest.param("configuration", id="configuration"),
            pytest.param("substitution", id="substitution"),
            pytest.param("mode", id="mode"),
            pytest.param("route", id="route"),
            pytest.param("role", id="role"),
        ),
    )
    def should_refuse_when_closed_request_or_output_declaration_differs(
        self, tmp_path: Path, defect: str
    ) -> None:
        # Given: one independently malformed field in an otherwise valid envelope
        request = _capability_request(tmp_path)
        if defect == "configuration":
            request = replace(request, configuration_json=b'{"unknown":true}')
        elif defect == "substitution":
            request = replace(request, allow_substitution=True)
        elif defect == "mode":
            request = replace(
                request,
                requested_execution=replace(request.requested_execution, configuration_id="manual"),
            )
        elif defect == "route":
            request = replace(
                request,
                requested_execution=replace(request.requested_execution, provider_id="other"),
            )
        else:
            request = replace(
                request, expected_outputs=(replace(request.expected_outputs[0], name="other"),)
            )
        publication = OrdinaryPublication("outputs", tmp_path, tmp_path / "outputs/report.json")

        # When: the existing admission API examines it before device selection
        with pytest.raises(OrdinaryRequestError) as refused:
            admit_capabilities(request, tmp_path, publication)

        # Then: configuration classification and create-once absence remain exact
        assert refused.value.exit_code == 2
        assert not (tmp_path / "outputs").exists()


class WhenPublicCapabilitiesHasNoCompletedAssessment:
    def should_report_failure_when_owned_capture_cannot_complete(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a valid envelope and an owned capture failure, not a hardware negative.
        request = _capability_request(tmp_path)

        def failed_capture(*_arguments: object) -> object:
            raise RuntimeError("synthetic source capture failure")

        monkeypatch.setattr(_capability_admission, "capture_public_capabilities", failed_capture)

        # When: actual public dispatch admits the envelope then reaches the unfinished assessment
        report = execute_ordinary_operation(
            request.canonical_json, tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: report-last publishes no capability artifact, predicate or successful assessment
        assert report.exit_code == 1 and not report.outputs
        assert report.capabilities is None and report.refusal is None
        assert report.error is not None and report.error.reason_code == "failed"
        assert report.error.reached_route is None
        assert sorted(path.name for path in (tmp_path / "outputs").iterdir()) == ["report.json"]

    def should_report_configuration_error_when_public_capability_envelope_is_not_closed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a capabilities verb carrying the initialization configuration and artifacts
        document = _document(tmp_path, None)
        document["verb"] = "capabilities"
        monkeypatch.setattr(
            ordinary_runtime, "create_device_anchor", lambda: pytest.fail("invalid probe")
        )

        # When: actual public dispatch validates before runtime work
        report = execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the valid failure report separates bad configuration from unfinished execution
        assert report.exit_code == 2 and not report.outputs
        assert (
            report.error is not None and report.error.reason_code == "usage_or_configuration_error"
        )
        assert report.error.reached_route is None
        assert report.capabilities is None and report.refusal is None
