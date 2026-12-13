"""Extract only event-authenticated reset slices from the retained format-data carrier.

The carrier is a canonical reset-parameter artifact, not H's next state.
No nonselected values or canonical update arithmetic are consumed by H. Exact
PRNG/reset material is shared input data, never another implementation vote.
"""

import hashlib
from dataclasses import replace
from typing import cast

from kamerton_canonical.configuration.consumed_versions import (
    VERSION_CATEGORIES,
    neuron_reset_event_versions,
    require_consumed_versions,
)
from kamerton_canonical.optimizer.ports import optimizer_reset_prng_semantics_id
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import StoredArray
from witnesses.pytorch_lifecycle.pytorch_lifecycle_reset import (
    ResetMaterial,
    ResetSlice,
    _require_digest,
    _selection,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_suite_inputs import (
    DeclaredCaseInputs,
    InputAuthority,
    authority,
    closed,
    decimal,
    document,
    input_records,
)
from witnesses.pytorch_witnesses.pytorch_suite import WitnessSuite

_EVENT_FIELDS = frozenset(
    (
        "schema",
        "action_identity_sha256",
        "initialization_event_identity_sha256",
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
        "optimizer_variant",
        "parameter_seed",
        "policy_identity_sha256",
        "pre_parameter_generation_id",
        "post_parameter_generation_id",
        "pre_neuron_reset_generation_ledger_sha256",
        "post_neuron_reset_generation_ledger_sha256",
        "selected_slices",
    )
)
_SLICE_FIELDS = frozenset(
    (
        "block_number",
        "intermediate_index",
        "neuron_reset_generation",
        "update_cohort_ordinal",
        "reset_slice_sha256",
    )
)
_RESET_ROLES = ("up_projection_row", "gate_projection_row", "down_projection_column")
_FP32_BYTES = 4
_MATRIX_RANK = 2


def _event_lineage(inputs: DeclaredCaseInputs, event: dict[str, object]) -> None:
    initialization = inputs.initialization
    context = inputs.context
    if initialization is None or context is None:
        raise ValueError("first witness reset lacks training initialization authority")
    require_consumed_versions(
        {category: event[category] for category in VERSION_CATEGORIES},
        neuron_reset_event_versions(),
    )
    if (
        event["schema"] != "kamerton.neuron-reset-event/v1"
        or event["initialization_event_identity_sha256"]
        != inputs.case.reference("initialization_record").sha256
        or event["parameter_seed"] != initialization.parameter_seed
        or event["optimizer_variant"] != context.optimizer.optimizer_variant
        or event["policy_identity_sha256"] is not None
        or event["action_identity_sha256"] != inputs.case.reference("configuration").sha256
        or event["pre_neuron_reset_generation_ledger_sha256"]
        != inputs.case.reference("initial_neuron_reset_ledger").sha256
    ):
        raise ValueError("first witness reset initialization/action lineage differs")
    for name in (
        "pre_parameter_generation_id",
        "post_parameter_generation_id",
        "post_neuron_reset_generation_ledger_sha256",
    ):
        _require_digest(cast(str, event[name]))


def _slice_bytes(parameter: StoredArray, index: int, width: int, *, column: bool) -> bytes:
    if parameter.dtype != "fp32" or len(parameter.shape) != _MATRIX_RANK:
        raise ValueError("first witness reset carrier is not an FP32 matrix")
    if column:
        if parameter.shape[0] != width or not 0 <= index < parameter.shape[1]:
            raise ValueError("first witness reset down-column coordinate/shape differs")
        stride = parameter.shape[1]
        return b"".join(
            parameter.payload[
                (row * stride + index) * _FP32_BYTES : (row * stride + index + 1) * _FP32_BYTES
            ]
            for row in range(width)
        )
    if parameter.shape[1] != width or not 0 <= index < parameter.shape[0]:
        raise ValueError("first witness reset up/gate-row coordinate/shape differs")
    return parameter.payload[index * width * _FP32_BYTES : (index + 1) * width * _FP32_BYTES]


def _reset_slice(
    inputs: DeclaredCaseInputs, selection: dict[str, object], carrier: dict[str, StoredArray]
) -> ResetSlice:
    context = inputs.context
    if context is None:
        raise ValueError("first witness reset lacks its model/optimizer")
    block = decimal(selection["block_number"])
    index = decimal(selection["intermediate_index"])
    generation = selection["neuron_reset_generation"]
    model = context.model
    if (
        not 0 <= block < model.block_count
        or not 0 <= index < model.intermediate_width
        or type(generation) is not int
        or generation != 1
        or decimal(selection["update_cohort_ordinal"])
        != (
            model.model_width
            + block * (model.model_width + model.intermediate_width)
            + model.model_width
            + index
        )
    ):
        raise ValueError("first witness reset cohort/generation coordinate differs")
    hashes = closed(selection["reset_slice_sha256"], frozenset(_RESET_ROLES), "reset slice digests")
    records: list[StoredArray] = []
    for projection, digest_role in zip(
        ("up_projection", "gate_projection", "down_projection"), _RESET_ROLES, strict=True
    ):
        name = f"blocks.{block:08d}.{projection}.weight"
        payload = _slice_bytes(
            carrier[name], index, model.model_width, column=projection == "down_projection"
        )
        # PROTOCOL reset-slice identity binds role/dtype/shape, not just raw bytes.
        identity = hashlib.sha256(
            b"kamerton.neuron-reset-slice/v1\0"
            + name.encode("utf-8")
            + b"\0fp32\0"
            + str(model.model_width).encode("ascii")
            + b"\0"
            + payload
        ).hexdigest()
        if identity != hashes[digest_role]:
            raise ValueError("first witness reset selected slice hash differs")
        records.append(StoredArray(name, "fp32", (model.model_width,), payload))
    return ResetSlice(block, index, generation, *records)


def load_declared_reset_material(
    suite: WitnessSuite, inputs: DeclaredCaseInputs
) -> tuple[ResetMaterial, tuple[InputAuthority, ...]]:
    """Authenticate exact shared reset input, never adopt its carrier's parameter state."""
    case = inputs.case
    context = inputs.context
    state = inputs.initial_state
    initialization = inputs.initialization
    if context is None or state is None or initialization is None:
        raise ValueError("first witness reset requires a training case")
    event_authority = authority(suite, case, "neuron_reset_event")
    event = closed(document(event_authority.payload), _EVENT_FIELDS, "neuron reset event")
    _event_lineage(inputs, event)
    selections = event["selected_slices"]
    if type(selections) is not list or not selections:
        raise ValueError("first witness reset selected slices must be a nonempty array")
    unfreeze = authority(suite, case, "after_apply02_unfreeze_selection")
    if closed(document(unfreeze.payload), frozenset(("frozen_cohort_ordinals",)), "unfreeze") != {
        "frozen_cohort_ordinals": []
    }:
        raise ValueError("first witness declared resume input did not clear freezing")
    carrier_reference = case.reference("reset_parameters")
    carrier = {record.name: record for record in input_records(suite, case, "reset_parameters")}
    slices = tuple(
        _reset_slice(inputs, closed(value, _SLICE_FIELDS, "event slice"), carrier)
        for value in selections
    )
    material = ResetMaterial(
        slices,
        context.identity,
        state.initialization_identity,
        initialization.parameter_seed,
        optimizer_reset_prng_semantics_id(),
        cast(str, event["action_identity_sha256"]),
        "0" * 64,
        "retained_prng_reset_material",
    )
    material = replace(material, expected_material_identity=material.identity)
    _selection(context, material)
    # Preserve only the authenticated carrier identity, not its nonreset output values.
    carrier_identity = InputAuthority(
        "reset_slice_carrier_identity_only", carrier_reference.path, carrier_reference.sha256, b""
    )
    return material, (event_authority, unfreeze, carrier_identity)
