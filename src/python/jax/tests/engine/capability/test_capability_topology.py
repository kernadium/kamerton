"""Executed-query and closure controls; explicit doubles are not physical topology evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from kamerton_jax._internal import capability_runtime, jax_backend
from kamerton_jax.engine.capability.capability_observation import CapabilityTargetNotObservedError
from kamerton_jax.engine.capability.capability_topology import (
    TOPOLOGY_RUNTIME_PROPERTIES,
    TopologyPropertyObservation,
    topology_query_documents,
)

# Simulated runtime answer: the capability a device double reports after it changes.
_CHANGED_DEVICE_CAPABILITY = "gfx1151:changed-double"


def _double_device(monkeypatch: pytest.MonkeyPatch, device: object) -> None:
    monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _anchor: True)
    monkeypatch.setattr(capability_runtime, "_selected_device", lambda _anchor: device)


def _device() -> SimpleNamespace:
    return SimpleNamespace(
        compute_capability="gfx1151:structural-double", device_kind="double", id=0
    )


class WhenPrivateTopologyQueriesUseOnlyTheSelectedRuntimeDevice:
    def should_retain_every_missing_property_query_without_inference(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: actual host storage and an explicit device-property double with no topology.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        _double_device(monkeypatch, _device())
        # When: actual adapter lookup executes all nine required property queries.
        observations = capability_runtime.observe_topology_properties(anchor)
        documents = topology_query_documents(observations)
        # Then: every missing interface result is retained, never a zero or false predicate.
        assert tuple((row.fact_id, row.runtime_property) for row in observations) == (
            TOPOLOGY_RUNTIME_PROPERTIES
        )
        assert len(documents) == 9
        assert all(document["query_result"] == "not_exposed" for document in documents)
        assert all(document["runtime_property_exposed"] is False for document in documents)
        assert all(
            "value" not in document and "predicate_value" not in document for document in documents
        )

    def should_retain_reported_scalars_and_incomplete_cache_total_separately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an explicit property double exposes three scalars and one cache total.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        device = _device()
        device.core_count = 16
        device.warp_size = 32
        device.shared_memory_per_block = 65536
        device.L2_cache_size = 1048576
        _double_device(monkeypatch, device)
        # When: the source projects actual query records through its closed denominator.
        documents = {
            row["fact_id"]: row
            for row in topology_query_documents(
                capability_runtime.observe_topology_properties(anchor)
            )
        }
        # Then: cache per-instance/count/scope are not inferred from the actual total.
        assert documents["compute_unit_count"]["value"] == "16"
        assert documents["wave_width"]["value"] == "32"
        assert documents["shared_memory_size"]["value"] == "65536"
        capacity = documents["cache_hierarchy.l2.capacity"]
        assert capacity["query_result"] == "not_exposed"
        assert capacity["runtime_property_exposed"] is True
        assert capacity["observed_incomplete_total_bytes"] == "1048576"
        assert capacity["missing_protocol_fields"] == [
            "bytes_per_instance",
            "instance_count",
            "sharing_scope_id",
        ]
        assert "value" not in capacity

    def should_refuse_real_host_storage_before_any_topology_property_read(self) -> None:
        # Given: genuine CPU storage with no device-boundary double.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: a physical topology query is requested.
        with pytest.raises(CapabilityTargetNotObservedError, match="executable ROCm"):
            capability_runtime.observe_topology_properties(anchor)
        # Then: the host view remains a host view.
        assert not jax_backend.is_rocm_device(anchor)

    @pytest.mark.parametrize(
        ("value", "expected_message"),
        (
            pytest.param(
                True,
                "exposed JAX topology property must be an exact integer",
                id="boolean-not-count",
            ),
            pytest.param(
                0,
                "exposed topology property is not positive u64",
                id="zero-not-positive",
            ),
            pytest.param(
                -1,
                "exposed topology property is not positive u64",
                id="negative-not-count",
            ),
            pytest.param(
                1 << 64,
                "exposed topology property is not positive u64",
                id="outside-u64",
            ),
            pytest.param(
                "16",
                "exposed JAX topology property must be an exact integer",
                id="string-not-native-integer",
            ),
        ),
    )
    def should_refuse_malformed_exposed_values_instead_of_hiding_them_as_absence(
        self, monkeypatch: pytest.MonkeyPatch, value: object, expected_message: str
    ) -> None:
        # Given: an explicit device double exposes an invalid core_count field.
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        device = _device()
        device.core_count = value
        _double_device(monkeypatch, device)
        # When: the actual adapter constructs its native observation.
        with pytest.raises(ValueError, match=expected_message):
            capability_runtime.observe_topology_properties(anchor)
        # Then: this exposed invalid value is not a missing-property observation.
        assert hasattr(device, "core_count")

    def should_reject_omitted_or_reordered_topology_records(self) -> None:
        # Given: a complete structural set of absent-interface observation records.
        observations = tuple(
            TopologyPropertyObservation(fact, name, False, None)
            for fact, name in TOPOLOGY_RUNTIME_PROPERTIES
        )
        # When: a projection receives an incomplete or reordered denominator.
        for crossed in (observations[:-1], tuple(reversed(observations))):
            with pytest.raises(ValueError, match="ordered denominator"):
                topology_query_documents(crossed)
        # Then: the unchanged complete denominator remains serializable.
        assert len(topology_query_documents(observations)) == 9

    def should_preserve_failure_of_an_exposed_property_getter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an explicit device double declares core_count but its getter fails.
        class FailingDevice(SimpleNamespace):
            @property
            def core_count(self) -> int:
                raise AttributeError("failed exposed getter")

        device = FailingDevice(**vars(_device()))
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        _double_device(monkeypatch, device)
        # When: the direct query sees a failure rather than an absent interface.
        with pytest.raises(RuntimeError, match="exposed JAX topology getter failed"):
            capability_runtime.observe_topology_properties(anchor)
        # Then: the declared getter was not hidden as non-exposure.
        assert "core_count" in dir(device)

    def should_refuse_a_device_identity_changed_during_property_queries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a property double changes its target token during the first query.
        class ChangingDevice(SimpleNamespace):
            @property
            def core_count(self) -> int:
                self.compute_capability = _CHANGED_DEVICE_CAPABILITY
                return 16

        device = ChangingDevice(**vars(_device()))
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        _double_device(monkeypatch, device)
        # When: the final direct runtime identity is compared with the first.
        with pytest.raises(CapabilityTargetNotObservedError, match="device changed"):
            capability_runtime.observe_topology_properties(anchor)
        # Then: the changed identity never accompanies completed topology observations.
        assert device.compute_capability == _CHANGED_DEVICE_CAPABILITY
