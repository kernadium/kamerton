"""Synthetic physical capability observations for host-only capability contract tests."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast

import pytest
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton._internal import capability_runtime
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine.capability.capabilities import EngineCapabilitySnapshot
from kamerton_triton.engine.capability.capability_identity import CapabilitySnapshotError
from kamerton_triton.engine.capability.capability_probe import (
    CAPABILITY_DTYPE_DENOMINATOR,
    STRICT_CONTRACTION_POLICY,
    CapabilityProbeObservations,
    CapabilityRuntimeDeviceProperties,
    DTypeProbeObservation,
    ExecutedKernelProbe,
)
from kamerton_triton.engine.capability.capability_query import _compose_capability_snapshot
from kamerton_triton.runner._producer_identity import ProducerFacts
from kamerton_triton.runner.capabilities import ordinary_capabilities as capabilities_route
from kamerton_triton.runner.capabilities._training_residency import training_state_residency_rows
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document

PRODUCER_IDENTITY = "a" * 64
_KERNEL_IDENTITY = "b" * 64


def executed_probe(*, shared_memory_bytes: int) -> ExecutedKernelProbe:
    return ExecutedKernelProbe(
        True,
        _KERNEL_IDENTITY,
        "hip",
        "3.8.0",
        32,
        shared_memory_bytes,
        0,
        None,
        STRICT_CONTRACTION_POLICY,
    )


def failed_probe() -> ExecutedKernelProbe:
    return ExecutedKernelProbe(
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        "RuntimeError",
    )


def capability_observations(
    *,
    failed_vector_dtype: ElementDataType | None = None,
    shared_memory_bytes: int = 16,
    vector_wave_width: int = 32,
) -> CapabilityProbeObservations:
    dtype_probes = tuple(
        DTypeProbeObservation(
            dtype,
            failed_probe()
            if dtype is failed_vector_dtype
            else ExecutedKernelProbe(
                True,
                _KERNEL_IDENTITY,
                "hip",
                "3.8.0",
                vector_wave_width,
                shared_memory_bytes,
                0,
                None,
                STRICT_CONTRACTION_POLICY,
            ),
            executed_probe(shared_memory_bytes=0),
        )
        for dtype in CAPABILITY_DTYPE_DENOMINATOR
    )
    return CapabilityProbeObservations(
        CapabilityRuntimeDeviceProperties("gfx-test", 20, 32, 65536, 2097152),
        dtype_probes,
    )


def capabilities_request(directory: Path) -> dict[str, object]:
    """One admissible PROTOCOL-001 capabilities request for the registered python_triton route."""

    contract = "kamerton:engine_protocol:1.0"
    return {
        "contract_id": contract,
        "request_id": "capabilities-first-unit",
        "verb": "capabilities",
        "output_directory": "outputs",
        "requested_execution": request_document(directory)["requested_execution"],
        "allow_substitution": False,
        "configuration": {},
        "inputs": [],
        "expected_outputs": [
            {
                "name": "capability_evidence",
                "contract_id": contract,
                "media_type": "application/json",
                "path": "outputs/capability_evidence.json",
            }
        ],
    }


def resolve_pointer(document: object, pointer: str) -> object:
    """Resolve one RFC 6901 pointer without escapes, as the capability evidence uses them."""

    for token in pointer[1:].split("/"):
        document = (
            document[int(token)]
            if isinstance(document, list)
            else cast(dict[str, object], document)[token]
        )
    return document


STRUCTURAL_PRODUCER: Final = {"structural_double": "fixed producer facts; not a build identity"}


def install_capability_device_boundary(
    monkeypatch: pytest.MonkeyPatch, *, failing_boundary: str | None = None
) -> list[str]:
    """Double the device and producer-metadata boundaries; record producer identities queried.

    Only route-device selection, target-identity observation, the physical snapshot query and
    the producer runtime metadata (which needs the ROCm Torch provider package this CPU host
    lacks) are replaced; this is not device evidence.
    """

    producers: list[str] = []
    anchor = object()
    observations = capability_observations()

    def select() -> object:
        if failing_boundary == "device_selection":
            raise capability_runtime.CapabilityDeviceUnavailableError(
                "the selected ROCm device is unavailable"
            )
        return anchor

    def observe(view: object) -> object:
        assert view is anchor
        if failing_boundary == "target_identity_observation":
            raise capability_runtime.CapabilityDeviceUnavailableError(
                "the selected runtime did not expose its exact target identity"
            )
        return observations.runtime_device

    def query(
        device_anchor: object,
        producer_identity: str,
        *,
        probe_operations: object,
        resident_forward_sequence: list[dict[str, object]] | None = None,
    ) -> EngineCapabilitySnapshot:
        assert device_anchor is anchor
        assert type(probe_operations) is capability_runtime.TorchCapabilityProbeOperations
        producers.append(producer_identity)
        if failing_boundary == "snapshot_query":
            raise CapabilitySnapshotError("capability device observation failed")
        return _compose_capability_snapshot(
            observations, producer_identity, resident_forward_sequence=resident_forward_sequence
        )

    facts = ProducerFacts(dict(STRUCTURAL_PRODUCER), synthetic_producer_versions())
    monkeypatch.setattr(capabilities_route, "producer_facts", lambda: facts)
    monkeypatch.setattr(capability_runtime, "select_route_device_anchor", select)
    monkeypatch.setattr(capability_runtime, "observe_capability_runtime_device", observe)
    monkeypatch.setattr(capabilities_route, "query_capabilities", query)
    monkeypatch.setattr(
        capabilities_route,
        "resident_forward_sequence_rows",
        lambda _anchor: training_state_residency_rows(),
    )
    return producers
