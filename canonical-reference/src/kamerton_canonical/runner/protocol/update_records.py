"""Common authenticated report-local joins; engines retain file/live-state admission."""

import math
import re
import struct
from dataclasses import dataclass, replace
from typing import Any, cast

import rfc8785

from .record_errors import RecordAdmissionError as ForwardRequestError
from .record_errors import invalid
from .record_formats import _PROTOCOL, _TENSORPACK, TRAIN_INPUT_FORMATS, TRAIN_OUTPUT_FORMATS
from .record_identity import content_identity
from .request_records import ParsedRequest, RequestArtifactReference

PROTOCOL_CONTRACT = _PROTOCOL[0]
TENSORPACK_FORMAT = _TENSORPACK

STATE_ROLES = ("parameters", "optimizer_state_tensorpack", "optimizer_state", "neuron_reset_ledger")
TRAIN_SEQUENCE_CONTROL_ROLE = "train_sequence_control"
MAXIMUM_CYCLIC_TRAIN_PAIRS = 2045
MAXIMUM_SESSION_TRAIN_STEPS = 2_147_483_647
RecordAdmissionError = ForwardRequestError
_DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_COUNT = re.compile(r"(?:0|[1-9][0-9]*)\Z", re.ASCII)
_MAXIMUM_U64 = (1 << 64) - 1


def producer_object(value: object, names: set[str]) -> dict[str, Any]:
    """Require an exact closed persisted provenance object before interpreting its values."""

    if type(value) is not dict or set(value) != names:
        raise ForwardRequestError(
            "io_or_format_error", 4, "producer object fields are incomplete or unknown"
        )
    return cast(dict[str, Any], value)


def state_identity(
    references: tuple[RequestArtifactReference, ...],
    generation: str,
    *,
    after: bool,
    update_count: int,
) -> dict[str, object]:
    by_name = {reference.name: reference for reference in references}
    prefix = "next_" if after else ""
    return {
        **{name: content_identity(by_name[prefix + name]) for name in STATE_ROLES},
        "parameter_generation_id": generation,
        "update_count": str(update_count),
    }


def require_digest(value: object) -> str:
    if type(value) is not str or not _DIGEST.fullmatch(value):
        raise ForwardRequestError(
            "io_or_format_error",
            4,
            "producer generation/configuration identity must be lowercase SHA-256",
        )
    return value


def _count(value: object) -> int:
    if type(value) is not str or len(value) > len(str(_MAXIMUM_U64)) or not _COUNT.fullmatch(value):
        raise ForwardRequestError(
            "io_or_format_error", 4, "producer update count must be canonical UINT64 decimal"
        )
    result = int(value)
    if result > _MAXIMUM_U64:
        raise ForwardRequestError("io_or_format_error", 4, "producer update count exceeds UINT64")
    return result


@dataclass(frozen=True, slots=True)
class UpdateAuthority:
    before_generation: str
    after_generation: str
    before_count: int
    after_count: int
    inputs: tuple[RequestArtifactReference, ...]
    outputs: tuple[RequestArtifactReference, ...]


def _cyclic_step_count(
    steps: list[dict[str, Any]],
    authority: UpdateAuthority,
    source: dict[str, RequestArtifactReference],
) -> int:
    pair_count = sum(1 for name in source if name.startswith("step_") and name.endswith("_input"))
    seen_pairs = {
        (
            source[f"step_{ordinal:08d}_input"].byte_count,
            source[f"step_{ordinal:08d}_input"].sha256,
            source[f"step_{ordinal:08d}_target"].byte_count,
            source[f"step_{ordinal:08d}_target"].sha256,
        )
        for ordinal in range(pair_count)
    }
    if len(seen_pairs) != pair_count:
        raise invalid("cyclic train producer repeats a step input/target pair identity")
    completed = authority.after_count - authority.before_count
    if not 1 <= completed <= MAXIMUM_SESSION_TRAIN_STEPS:
        raise invalid("cyclic train producer update count is outside session bounds")
    if len(steps) != 1:
        raise invalid("cyclic train producer must carry exactly one final inline transition")
    step = steps[0]
    _require_binary32_loss(step["loss"])
    expected_ordinal = (completed - 1) % pair_count
    incoming = step["incoming_parameter_generation_id"]
    outgoing = step["outgoing_parameter_generation_id"]
    if outgoing != authority.after_generation:
        raise invalid("producer final inline generation differs from its update")
    if completed == 1 and incoming != authority.before_generation:
        raise invalid("producer inline transition is not contiguous or source-bound")
    if completed > 1 and incoming == authority.before_generation:
        raise invalid("producer inline transition is not contiguous or source-bound")
    expected = {
        "step_ordinal": f"{expected_ordinal:08d}",
        "incoming_parameter_generation_id": incoming,
        "outgoing_parameter_generation_id": outgoing,
        "loss": step["loss"],
        **{
            role + "_artifact_identity": content_identity(
                source[f"step_{expected_ordinal:08d}_{role}"]
            )
            for role in ("input", "target")
        },
    }
    if outgoing == incoming or rfc8785.dumps(step) != rfc8785.dumps(cast(Any, expected)):
        raise invalid("producer inline transition is not contiguous or source-bound")
    return completed


def _step_count(report: dict[str, Any], authority: UpdateAuthority) -> int:
    steps = report["provenance"]["train_steps"]
    if report["verb"] != "train" and steps:
        raise invalid("producer inline steps do not match its verb")
    if report["verb"] != "train":
        return 1
    source = {item.name: item for item in authority.inputs}
    if TRAIN_SEQUENCE_CONTROL_ROLE in source:
        return _cyclic_step_count(steps, authority, source)
    if not steps:
        raise invalid("train producer must carry its contiguous inline transitions")
    generation = authority.before_generation
    for ordinal, step in enumerate(steps):
        outgoing = step["outgoing_parameter_generation_id"]
        _require_binary32_loss(step["loss"])
        expected = {
            "step_ordinal": f"{ordinal:08d}",
            "incoming_parameter_generation_id": generation,
            "outgoing_parameter_generation_id": outgoing,
            "loss": step["loss"],
            **{
                role + "_artifact_identity": content_identity(source[f"step_{ordinal:08d}_{role}"])
                for role in ("input", "target")
            },
        }
        if outgoing == generation or rfc8785.dumps(step) != rfc8785.dumps(cast(Any, expected)):
            raise invalid("producer inline transition is not contiguous or source-bound")
        generation = outgoing
    if generation != authority.after_generation:
        raise invalid("producer final inline generation differs from its update")
    return len(steps)


def _require_binary32_loss(loss: int | float) -> None:
    try:
        exact = math.isfinite(loss) and struct.unpack("<f", struct.pack("<f", loss))[0] == loss
    except OverflowError, struct.error:
        exact = False
    if not exact:
        raise invalid("producer loss must be exactly representable as finite binary32")


def _content_fields(value: object) -> None:
    identity = producer_object(value, {"name", "contract_id", "media_type", "byte_count", "sha256"})
    if any(type(item) is not str for item in identity.values()):
        raise ForwardRequestError(
            "io_or_format_error", 4, "producer artifact identity fields must be strings"
        )
    require_digest(identity["sha256"])
    _count(identity["byte_count"])


def _update_fields(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    update = producer_object(
        report["provenance"]["update_evidence"],
        {
            "before",
            "after",
            "freeze_selection_artifact_identity",
        },
    )
    _content_fields(update["freeze_selection_artifact_identity"])
    for side in ("before", "after"):
        state = producer_object(
            update[side], {*STATE_ROLES, "parameter_generation_id", "update_count"}
        )
        for role in STATE_ROLES:
            _content_fields(state[role])
        require_digest(state["parameter_generation_id"])
        _count(state["update_count"])
    return update, update["before"], update["after"]


def validate_provenance_shape(report: dict[str, Any]) -> None:
    """Reject malformed persisted updates and rows before any consumer's semantic joins."""

    provenance = report["provenance"]
    steps = provenance["train_steps"]
    if type(steps) is not list:
        raise ForwardRequestError("io_or_format_error", 4, "producer inline steps must be an array")
    for step in steps:
        if type(step) is not dict or set(step) != {
            "step_ordinal",
            "input_artifact_identity",
            "target_artifact_identity",
            "loss",
            "incoming_parameter_generation_id",
            "outgoing_parameter_generation_id",
        }:
            raise ForwardRequestError(
                "io_or_format_error", 4, "producer inline transition fields differ"
            )
        if type(step["step_ordinal"]) is not str or type(step["loss"]) not in (int, float):
            raise ForwardRequestError(
                "io_or_format_error", 4, "producer inline transition scalar types differ"
            )
        _content_fields(step["input_artifact_identity"])
        _content_fields(step["target_artifact_identity"])
        require_digest(step["incoming_parameter_generation_id"])
        require_digest(step["outgoing_parameter_generation_id"])
    if provenance["update_evidence"] is not None or report["verb"] in (
        "train",
        "train-step",
        "apply-optimizer",
    ):
        _update_fields(report)


def _cyclic_train_roles(inputs: set[str], shared: set[str], optional: set[str]) -> set[str]:
    step_roles = inputs - shared - optional - {TRAIN_SEQUENCE_CONTROL_ROLE}
    pair_count = len(step_roles) // 2
    if len(step_roles) % 2 != 0 or not 1 <= pair_count <= MAXIMUM_CYCLIC_TRAIN_PAIRS:
        raise ForwardRequestError(
            "io_or_format_error", 4, "producer artifact roles do not match its verb and steps"
        )
    expected = {
        f"step_{ordinal:08d}_{role}"
        for ordinal in range(pair_count)
        for role in ("input", "target")
    }
    if step_roles != expected:
        raise ForwardRequestError(
            "io_or_format_error", 4, "producer artifact roles do not match its verb and steps"
        )
    return expected | {TRAIN_SEQUENCE_CONTROL_ROLE}


def _producer_roles(report: dict[str, Any], authority: UpdateAuthority) -> None:
    shared = {*STATE_ROLES, "freeze_selection", "initialization_record"}
    inputs = {item.name for item in authority.inputs}
    actual_outputs = {item.name for item in authority.outputs}
    if len(inputs) != len(authority.inputs) or len(actual_outputs) != len(authority.outputs):
        raise ForwardRequestError(
            "io_or_format_error", 4, "producer artifact roles do not match its verb and steps"
        )
    optional = {"parameter_state_report", "last_reset_event"} & inputs
    if report["verb"] == "train" and TRAIN_SEQUENCE_CONTROL_ROLE in inputs:
        roles = _cyclic_train_roles(inputs, shared, optional)
    elif report["verb"] == "train":
        steps = report["provenance"]["train_steps"]
        roles = {
            f"step_{ordinal:08d}_{role}"
            for ordinal in range(len(steps))
            for role in ("input", "target")
        }
    elif report["verb"] == "train-step":
        roles = {"input", "target"}
    else:
        roles = {"gradient_snapshot", "gradient_snapshot_report"}
    outputs = (
        set(TRAIN_OUTPUT_FORMATS)
        if report["verb"] == "train-step"
        else {"next_" + role for role in STATE_ROLES}
    )
    if inputs != shared | roles | optional or actual_outputs != outputs:
        raise ForwardRequestError(
            "io_or_format_error", 4, "producer artifact roles do not match its verb and steps"
        )


def _validate_artifact_formats(
    source: dict[str, RequestArtifactReference],
    outputs: dict[str, RequestArtifactReference],
) -> None:
    for role in (*STATE_ROLES, "freeze_selection", "initialization_record"):
        item = source[role]
        if (item.contract_id, item.media_type) != TRAIN_INPUT_FORMATS[role]:
            raise invalid("producer source-state format differs")
    if TRAIN_SEQUENCE_CONTROL_ROLE in source:
        control = source[TRAIN_SEQUENCE_CONTROL_ROLE]
        if (control.contract_id, control.media_type) != _PROTOCOL:
            raise invalid("producer source-state format differs")
        for name, item in source.items():
            if name.startswith("step_") and (item.contract_id, item.media_type) != _TENSORPACK:
                raise invalid("producer source-state format differs")
    for role in STATE_ROLES:
        item = outputs["next_" + role]
        if (item.contract_id, item.media_type) != TRAIN_OUTPUT_FORMATS["next_" + role]:
            raise invalid("producer next-state format differs")


def update_authority(report: dict[str, Any]) -> UpdateAuthority:
    """Validate report-local state/content/counter joins without reading historical paths."""
    try:
        provenance = report["provenance"]
        if provenance["selftest"] is not None:
            raise invalid("optimizer producer cannot carry selftest evidence")
        require_digest(provenance["source_state_configuration_sha256"])
        update = provenance["update_evidence"]
        before, after = update["before"], update["after"]
        authority = UpdateAuthority(
            require_digest(before["parameter_generation_id"]),
            require_digest(after["parameter_generation_id"]),
            _count(before["update_count"]),
            _count(after["update_count"]),
            tuple(RequestArtifactReference(**item) for item in report["inputs"]),
            tuple(RequestArtifactReference(**item) for item in report["outputs"]),
        )
        _producer_roles(report, authority)
        step_count = _step_count(report, authority)
        source = {item.name: item for item in authority.inputs}
        outputs = {item.name: item for item in authority.outputs}
        _validate_artifact_formats(source, outputs)
        if content_identity(source["neuron_reset_ledger"]) != content_identity(
            replace(outputs["next_neuron_reset_ledger"], name="neuron_reset_ledger")
        ):
            raise invalid("optimizer update producer changed reset lineage")
        freeze = next(item for item in authority.inputs if item.name == "freeze_selection")
        expected = {
            "before": state_identity(
                authority.inputs,
                authority.before_generation,
                after=False,
                update_count=authority.before_count,
            ),
            "after": state_identity(
                authority.outputs,
                authority.after_generation,
                after=True,
                update_count=authority.after_count,
            ),
            "freeze_selection_artifact_identity": content_identity(freeze),
        }
        if (
            rfc8785.dumps(update) != rfc8785.dumps(cast(Any, expected))
            or authority.after_generation == authority.before_generation
            or authority.after_count != authority.before_count + step_count
        ):
            raise invalid("producer state transition or artifact joins differ")
        return authority
    except (KeyError, TypeError, StopIteration) as error:
        raise ForwardRequestError(
            "io_or_format_error", 4, "producer optimizer evidence is malformed"
        ) from error


__all__ = [
    "MAXIMUM_CYCLIC_TRAIN_PAIRS",
    "MAXIMUM_SESSION_TRAIN_STEPS",
    "STATE_ROLES",
    "TRAIN_SEQUENCE_CONTROL_ROLE",
    "RecordAdmissionError",
    "UpdateAuthority",
    "gradient_producer_inputs",
    "producer_object",
    "require_digest",
    "require_gradient_producer_roles",
    "require_gradient_provenance",
    "state_identity",
    "update_authority",
    "validate_provenance_shape",
]


def gradient_producer_inputs(
    request: ParsedRequest, report: dict[str, Any]
) -> dict[str, RequestArtifactReference]:
    if (
        report["status"] != "success"
        or report["exit_code"] != 0
        or any(report[name] is not None for name in ("error", "refusal", "capabilities"))
    ):
        raise ForwardRequestError(
            "io_or_format_error", 4, "gradient authority requires a successful producer"
        )
    if report["verb"] not in ("backward", "backward-from-cache", "train-step"):
        raise invalid("gradient authority requires a native backward producer")
    inputs = {item["name"]: RequestArtifactReference(**item) for item in report["inputs"]}
    outputs = {item["name"]: RequestArtifactReference(**item) for item in report["outputs"]}
    require_gradient_producer_roles(report["verb"], inputs, outputs)
    current = {item.name: item for item in request.inputs}
    if content_identity(inputs["parameters"]) != content_identity(
        current["parameters"]
    ) or content_identity(outputs["gradient_snapshot"]) != content_identity(
        current["gradient_snapshot"]
    ):
        raise invalid("gradient producer artifacts differ from current parameters or gradients")
    return inputs


def require_gradient_producer_roles(
    verb: str,
    inputs: dict[str, RequestArtifactReference],
    outputs: dict[str, RequestArtifactReference],
) -> None:
    input_formats = dict.fromkeys(("parameters", "input", "target"), TENSORPACK_FORMAT)
    output_formats = dict.fromkeys(("backward_output", "gradient_snapshot"), TENSORPACK_FORMAT)
    if verb == "train-step":
        input_formats, output_formats = dict(TRAIN_INPUT_FORMATS), TRAIN_OUTPUT_FORMATS
    elif verb == "backward-from-cache":
        input_formats = dict.fromkeys(
            ("parameters", "activation_cache", "target"), TENSORPACK_FORMAT
        )
        input_formats["activation_cache_report"] = (
            PROTOCOL_CONTRACT,
            "application/json",
        )
    if "parameter_state_report" in inputs and verb != "backward-from-cache":
        input_formats["parameter_state_report"] = (PROTOCOL_CONTRACT, "application/json")
    if "last_reset_event" in inputs and verb != "backward-from-cache":
        if verb == "backward" and "parameter_state_report" not in inputs:
            raise invalid("backward producer last_reset_event requires parameter_state_report")
        input_formats["last_reset_event"] = (PROTOCOL_CONTRACT, "application/json")
    for references, formats in ((inputs, input_formats), (outputs, output_formats)):
        if set(references) != set(formats):
            raise ForwardRequestError(
                "io_or_format_error", 4, "gradient producer artifact roles differ from its route"
            )
        if any(
            (item.contract_id, item.media_type) != formats[name]
            for name, item in references.items()
        ):
            raise invalid("gradient producer roles or formats differ from its implemented route")


def require_gradient_provenance(report: dict[str, Any], generation: str) -> None:
    provenance = report["provenance"]
    if provenance["train_steps"] != [] or provenance["selftest"] is not None:
        raise invalid("ordinary gradient producer has unrelated provenance")
    if report["verb"] != "train-step":
        if any(
            provenance[name] is not None
            for name in ("update_evidence", "source_state_configuration_sha256")
        ):
            raise invalid("backward gradient producer cannot carry optimizer evidence")
        return
    if update_authority(report).before_generation != generation:
        raise invalid("gradient snapshot differs from its incoming optimizer generation")
