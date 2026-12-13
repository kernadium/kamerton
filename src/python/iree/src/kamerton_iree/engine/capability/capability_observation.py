"""Exact source-local HAL observation bytes, not a registered capabilities result.

The actual query owner supplies the same record used to create its live device.
This owner preserves the protocol's observation scheme without inventing a public
device key, dtype predicates, topology values or instruction-route witnesses.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, cast

import rfc8785

from ...kernels.execution_target import driver_target
from ...kernels.runtime_identity import _IreeRuntimeIdentity, _IreeRuntimeSelection

_DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)


def require_observation_producer(value: object) -> str:
    """Reject foreign source identity before the actual runtime/device boundary."""
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        raise ValueError("capability observation producer identity must be lowercase SHA-256")
    return value


@dataclass(frozen=True, slots=True)
class RuntimeCapabilityObservation:
    """Canonical observed bytes awaiting a separately admitted public registration join."""

    canonical_bytes: bytes
    assessment_identity: str

    @property
    def sha256(self) -> str:
        """Authenticate exact retained bytes, separately from the assessment identity."""
        return hashlib.sha256(self.canonical_bytes).hexdigest()


def runtime_capability_observation(
    identity: _IreeRuntimeIdentity, producer_identity_sha256: str
) -> RuntimeCapabilityObservation:
    """Project only admitted observed HAL fields; never upgrade a synthetic DTO to execution."""
    if type(identity) is not _IreeRuntimeIdentity:
        raise ValueError("capability observation requires the exact runtime identity record")
    producer_identity_sha256 = require_observation_producer(producer_identity_sha256)
    fields = asdict(identity)
    # The target that opens this driver owns its scheme and its device-record rule.
    target = driver_target(identity.hal_driver)
    if any(
        type(value) is not str
        or not (bool(value) if target is None else target.admits_record_field(name, value))
        for name, value in fields.items()
        if name != "hal_devices_enumerated"
    ):
        raise ValueError("capability runtime identity fields must retain nonempty raw strings")
    if (
        target is None
        or type(identity.hal_devices_enumerated) is not int
        or identity.hal_devices_enumerated != 1
    ):
        word = "HIP" if target is None else target.device_word
        raise ValueError(f"capability observation requires the sole selected {word} runtime record")
    document: dict[str, object] = {
        "producer_identity_sha256": producer_identity_sha256,
        "source_local_hal_identity": {
            "driver": identity.hal_driver,
            "device_id": identity.hal_device_id,
            "path": identity.hal_device_path,
            "name": identity.hal_device_name,
        },
        "target_identity": {
            "scheme": target.target_identity_scheme,
            "value": rfc8785.dumps([identity.hal_device_path, identity.hal_device_name]).decode(
                "utf-8"
            ),
        },
        "selected_package_versions": {
            "iree_runtime": identity.runtime_version,
            "iree_compiler": identity.compiler_version,
        },
        # These are selected compilation values, NOT values of the runtime
        # target-identity scheme or independently observed ISA capability.
        "selected_compilation_configuration": {
            "target_device": identity.compiler_target_device,
            "target_architecture": identity.target_architecture,
            "rocm_installation_version": identity.rocm_version,
        },
    }
    assessment = hashlib.sha256(rfc8785.dumps(cast(Any, document))).hexdigest()
    document["assessment_identity"] = assessment
    return RuntimeCapabilityObservation(rfc8785.dumps(cast(Any, document)), assessment)


_TOPOLOGY_SLOTS = (
    "compute_unit_count",
    "wave_width",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
    "shared_memory_size",
)
_NON_EXPOSURE_REASON = "iree_hal_device_enumeration_topology_not_exposed"


def runtime_selection_capability_observation(
    selection: _IreeRuntimeSelection,
    producer_identity_sha256: str,
    host_cpu_target: Mapping[str, str] | None = None,
) -> RuntimeCapabilityObservation:
    """Retain actual query/non-exposure bytes, not invented hardware null values.

    Only the exact observed three-field HAL query schema supports these finite
    API non-exposure results. Extra fields leave this schema unclassified rather
    than discarding potentially exposed facts. No claim about other APIs or
    global hardware absence is made; public fact-slot joins still need admission.
    """
    if type(selection) is not _IreeRuntimeSelection:
        raise ValueError("capability query requires the exact runtime selection record")
    identity = selection.identity
    base = runtime_capability_observation(identity, producer_identity_sha256)
    target = driver_target(identity.hal_driver)
    if target is None:
        raise ValueError("retained HAL query driver is not one of the engine's route targets")
    record = json.loads(selection.selected_record_bytes)
    if (
        type(record) is not dict
        or set(record) != {"device_id", "name", "path"}
        or record["name"] != identity.hal_device_name
        or record["path"] != identity.hal_device_path
        or type(record["device_id"]) not in (str, int)
        or str(record["device_id"]) != identity.hal_device_id
        or rfc8785.dumps(record) != selection.selected_record_bytes
    ):
        raise ValueError("retained HAL query schema/identity differs from the selected context")
    document = json.loads(base.canonical_bytes)
    document.pop("assessment_identity")
    document["runtime_query"] = {
        "source": target.query_source,
        "selected_record": record,
        "available_device_count": identity.hal_devices_enumerated,
        "selected_record_sha256": hashlib.sha256(selection.selected_record_bytes).hexdigest(),
    }
    if host_cpu_target is not None:
        # runtime_query: the CPU IREE resolved for this route's host target on this machine.
        document["host_cpu_target"] = dict(host_cpu_target)
    document["topology_non_exposure_results"] = {
        name: {"slot_state": "not_exposed", "reason_code": _NON_EXPOSURE_REASON}
        for name in _TOPOLOGY_SLOTS
    }
    assessment = hashlib.sha256(rfc8785.dumps(document)).hexdigest()
    document["assessment_identity"] = assessment
    return RuntimeCapabilityObservation(rfc8785.dumps(document), assessment)
