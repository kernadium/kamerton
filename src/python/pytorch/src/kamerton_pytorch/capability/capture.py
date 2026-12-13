"""Turn observations from the ordinary eager runtime into one authenticated capability report."""

import hashlib
import json
from functools import partial
from typing import Any, cast

import rfc8785
import torch
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.capability.payloads import (
    CapabilityPayloadCollector,
    CapturedCapabilityEvidence,
)
from kamerton_python_shared.route_selection import route_identity
from kamerton_python_shared.runner.capability_projection import (
    PublicCapabilityCapture,
    project_public_capabilities,
)
from kamerton_python_shared.source_identity import operative_decision_payload
from kamerton_python_shared.training.residency import (
    observe_selected_forward_routes,
    project_training_state_residency,
)

from ..package_build import build_fixture_roster, source_checkout
from ..routes import EAGER_ROUTES
from .observations import DeviceObservation, observe_device, target_property
from .producer import producer_facts
from .resident_forward import require_resident_cycle
from .topology import topology_queries

# Bind exact provider APIs to the rule's source table, never to the host architecture or an alias.
_DEVICE_IDENTITIES = {
    "cpu": (
        "torch_cpu_capability",
        "torch.backends.cpu.get_cpu_capability",
        "torch.backends.cpu.get_cpu_capability() in the executing PyTorch process",
    ),
    "cuda:0": (
        "torch_gcn_arch_name",
        "torch.cuda.get_device_properties.gcnArchName",
        "torch.cuda.get_device_properties(selected_device).gcnArchName "
        "in the executed Python process",
    ),
}


def declared_target(observation: DeviceObservation, protocol: bytes) -> dict[str, str]:
    sources = json.loads(protocol)["normative_value"]["capabilities"]["target_identity"]
    binding = _DEVICE_IDENTITIES.get(observation.device)
    if (
        binding is None
        or binding[1] != observation.target_api
        or not observation.target_value.strip()
    ):
        raise ValueError("target observation does not belong to the executing PyTorch device")
    scheme, _, source = binding
    rows = [row["source"] for row in sources["scheme_sources"] if row["scheme"] == scheme]
    if sources["scheme_values"].count(scheme) != 1 or rows != [source]:
        raise ValueError(f"no unique protocol target identity for {observation.target_api}")
    return {"scheme": scheme, "value": observation.target_value}


def _observe_route(device: torch.device, execution: RequestedExecution) -> None:
    mode = execution.compute_dtype
    match mode:
        case "bf16" | "fp32":
            require_resident_cycle(device, mode)
        case _:
            raise ValueError("resident forward observation requires FP32 or BF16")


def capture_capabilities(
    device: torch.device, execution: RequestedExecution, evidence_path: str, argv: tuple[str, ...]
) -> PublicCapabilityCapture:
    if execution not in EAGER_ROUTES or device != torch.device(
        "cpu" if execution.target_id == "cpu" else "cuda:0"
    ):
        raise ValueError("capabilities requires the exact device selected by the ordinary route")
    observed = observe_device(device)
    target = declared_target(
        observed, operative_decision_payload(source_checkout(), "PROTOCOL-001")
    )
    facts = producer_facts()
    payloads = CapabilityPayloadCollector()
    roster = build_fixture_roster()
    admitted = route_identity(execution)
    document = {
        "schema": "kamerton.python_pytorch_capability_evidence/v1",
        "producer": facts.producer,
        "producer_identity_sha256": hashlib.sha256(
            rfc8785.dumps(cast(Any, facts.producer))
        ).hexdigest(),
        **facts.consumed_versions.document(),
        "observations": {
            "target_identity": target,
            "runtime_api": observed.target_api,
            "runtime_device": observed.device,
            "runtime_target_value": observed.target_value,
            "dtype_observations": [
                {
                    "dtype": row.dtype,
                    "expected_words": row.expected_words,
                    "observed_words": row.observed_words,
                    "storage_witness_passed": row.matches,
                }
                for row in observed.storage
            ],
        },
        "library_observations": [
            {
                "dtype": row.dtype,
                "missing_proof": "The eager operation supplied no executed vendor-call trace.",
            }
            for row in observed.storage
        ],
        "topology_queries": topology_queries(device),
        "resident_forward_sequence": observe_selected_forward_routes(
            EAGER_ROUTES, admitted, partial(_observe_route, device)
        ),
        "prepared_build_roster": {
            "path": payloads.retain(roster),
            "sha256": hashlib.sha256(roster).hexdigest(),
            "byte_count": str(len(roster)),
        },
        "prepared_training_state_residency": project_training_state_residency(
            EAGER_ROUTES, "implemented"
        ),
    }
    if producer_facts() != facts or target_property(device) != (
        observed.target_api,
        observed.target_value,
    ):
        raise RuntimeError(
            "the source, runtime or selected device changed during capability capture"
        )
    captured = CapturedCapabilityEvidence(rfc8785.dumps(cast(Any, document)), payloads.snapshot())
    return project_public_capabilities(captured, admitted, evidence_path, argv)
