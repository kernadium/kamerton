"""Exact current graph snapshot admission."""

from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    closed,
    digest,
    field,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    validate_snapshot_producer_shape,
)
from kamerton_mojo.runner.types import (
    RunnerJsonValue,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    validate_snapshot_versions,
)


def _snapshot_shape(snapshot: RunnerJsonValue) raises OperationFailure:
    validate_snapshot_versions(snapshot)
    closed(
        snapshot,
        [
            "configuration_sha256",
            "spec_versions",
            "execution_identities",
            "file_format_versions",
            "input_artifact_identities",
            "optimizer_state_identity",
            "parameter_fingerprint_sha256",
            "parameter_generation_id",
            "parameter_inventory_sha256",
            "payload_inventory_identity",
            "prng_identity",
            "producer_identity",
            "protocol_versions",
            "snapshot_identity",
            "target_artifact_identity",
        ],
    )
    for name in [
        "configuration_sha256",
        "parameter_fingerprint_sha256",
        "parameter_generation_id",
        "parameter_inventory_sha256",
    ]:
        _ = digest(field(snapshot, name))
    closed(
        field(snapshot, "execution_identities"),
        ["requested_execution", "resolved_execution"],
    )
    closed(
        field(snapshot, "snapshot_identity"),
        ["payload_artifact_name", "phase", "producer_verb", "type"],
    )
    var inventory = field(snapshot, "payload_inventory_identity")
    closed(inventory, ["artifact", "records", "records_sha256"])
    _ = digest(field(inventory, "records_sha256"))
    closed(
        field(inventory, "artifact"),
        ["byte_count", "contract_id", "media_type", "name", "sha256"],
    )
    var originals = array(field(snapshot, "input_artifact_identities"))
    for index in range(len(originals)):
        closed(
            originals[index],
            ["byte_count", "contract_id", "media_type", "name", "sha256"],
        )
    var records = array(field(inventory, "records"))
    for index in range(len(records)):
        closed(
            records[index],
            [
                "dtype_code",
                "name",
                "payload_byte_count",
                "payload_offset_bytes",
                "shape_dimensions",
            ],
        )
        _ = array(field(records[index], "shape_dimensions"))
    validate_snapshot_producer_shape(field(snapshot, "producer_identity"))
