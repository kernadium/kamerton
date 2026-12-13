"""Pure fixture assertions for the two existing evidence-reference variants."""

from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
)
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.snapshot.snapshot_json import (
    canonical,
    closed,
    field,
    text,
)
from kamerton_mojo.runner.types import RunnerJsonValue


def fixture_max_reference_valid(
    binding: PrivateMaxGpuQueryBinding,
    index: Int,
    reference: RunnerJsonValue,
    query: RunnerJsonValue,
) raises OperationFailure -> Bool:
    var names: List[String] = [
        "provenance_class",
        "evidence_path",
        "evidence_media_type",
        "evidence_byte_count",
        "evidence_sha256",
        "evidence_json_pointer",
        "producer_argv",
        "producer_exit_code",
        "producer_identity_sha256",
    ]
    var native = (
        index < 6
        and binding.queries[index].registration.kind
        == "native_matrix_core_on_this_device"
    )
    if native:
        names.append("target_identity")
        names.append("capability_predicate")
    else:
        names.append("query_id")
        names.append("executed_device_identity")
    closed(reference, names)
    var valid = (
        text(field(reference, "evidence_json_pointer"))
        == "/queries/" + String(index) + "/predicate_value"
    )
    if native:
        valid = (
            valid
            and text(field(reference, "provenance_class")) == "compile_target"
        )
        valid = valid and canonical(
            field(reference, "target_identity")
        ) == canonical(field(binding.device_key, "target_identity"))
        valid = (
            valid
            and text(
                field(field(reference, "capability_predicate"), "predicate_id")
            )
            == binding.queries[index].registration.predicate_id
        )
    else:
        valid = valid and text(field(reference, "query_id")) == text(
            field(query, "query_id")
        )
        valid = valid and canonical(
            field(reference, "executed_device_identity")
        ) == canonical(binding.device_key)
    return (
        valid
        and text(field(reference, "producer_identity_sha256"))
        == binding.producer_sha256
    )
