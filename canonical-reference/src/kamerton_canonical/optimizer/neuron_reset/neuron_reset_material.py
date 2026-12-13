"""Authenticate provider bytes and build private optimizer neuron reset candidates."""

import hashlib
import hmac
from collections.abc import Mapping, Sequence
from copy import replace
from dataclasses import dataclass
from typing import Final, final

import numpy as np

from ...configuration import OptimizerConfiguration
from ...data_type import FloatTensor, ParameterMap
from ..artifact_ports import _cleanup_scope
from ..cohorts import intermediate_update_cohort_ordinal
from ..ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OPTIMIZER_RESET_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_ROUTE_IDENTITY,
    OptimizerError,
    OptimizerParameterPlan,
    OptimizerParameterRole,
    OptimizerParameterSpec,
    OptimizerResetMaterialError,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis,
    OptimizerResetTensorMaterial,
    optimizer_reset_prng_semantics_id,
)
from ..state_persistence.storage import readonly_tensor, store_reset_payload
from ..update.core import (
    OptimizerState,
    UpdateCohortAgeState,
    validate_authenticated_optimizer_state,
)
from .reset_material_stream import _reset_material_source_cleanups, decode_reset_fp32_source

_RESET_SLICE_DOMAIN: Final = b"kamerton.neuron-reset-slice/v1\0"
_LOWER_HEXADECIMAL_DIGITS: Final = frozenset("0123456789abcdef")
_SHA256_HEXADECIMAL_COUNT: Final = 64
_MAXIMUM_NEURON_RESET_GENERATION: Final = 30_023_997


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _AuthenticatedOptimizerResetSlice:
    """Hold private decoded copies after every provider field has authenticated."""

    selection: OptimizerResetSelection
    up_projection_row: FloatTensor
    gate_projection_row: FloatTensor
    down_projection_column: FloatTensor


type _NextOptimizerValues = tuple[
    ParameterMap,
    ParameterMap,
    UpdateCohortAgeState,
    frozenset[int],
]


def _build_reset_optimizer_state(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: OptimizerConfiguration,
    optimizer_state: OptimizerState,
    post_generation: str,
    next_values: _NextOptimizerValues,
) -> OptimizerState:
    next_first, next_second, next_ages, selected_cohorts = next_values
    next_state = replace(
        optimizer_state,
        payload=store_reset_payload(
            parameter_plan=parameter_plan,
            optimizer_variant=optimizer_state.optimizer_variant,
            logical_moments=(next_first, next_second),
            previous_payload=optimizer_state.payload,
            selected_cohorts=selected_cohorts,
        ),
        cohort_ages=next_ages,
        parameter_generation_id=post_generation,
    )
    validate_authenticated_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer_configuration,
        parameter_generation_id=post_generation,
        optimizer_state=next_state,
    )
    return next_state


def _require_sha256(value: object, role: str) -> str:
    if (
        type(value) is not str
        or len(value) != _SHA256_HEXADECIMAL_COUNT
        or any(character not in _LOWER_HEXADECIMAL_DIGITS for character in value)
    ):
        raise OptimizerResetMaterialError(f"{role} must be a 64-character lowercase SHA-256")
    return value


def reset_slice_sha256(parameter_name: str, tensor: FloatTensor) -> str:
    """Bind one reset slice to its optimizer-owned parameter name and exact fp32 bytes."""

    digest = hashlib.sha256()
    digest.update(_RESET_SLICE_DOMAIN)
    digest.update(parameter_name.encode("utf-8"))
    digest.update(b"\0fp32\0")
    digest.update(",".join(str(dimension) for dimension in tensor.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(tensor.astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def block_weight_names(
    specifications: Sequence[OptimizerParameterSpec], block_number: int
) -> tuple[str, str, str]:
    """Resolve one block's resettable weight names from optimizer-owned metadata."""

    block_specifications = _block_weight_index(specifications).get(block_number)
    if block_specifications is None:
        raise OptimizerError("optimizer parameter metadata lacks one block weight triple")
    return (
        block_specifications[0].name,
        block_specifications[1].name,
        block_specifications[2].name,
    )


def _block_weight_index(
    specifications: Sequence[OptimizerParameterSpec],
) -> dict[int, tuple[OptimizerParameterSpec, OptimizerParameterSpec, OptimizerParameterSpec]]:
    roles: tuple[OptimizerParameterRole, ...] = (
        "block_up_projection_weight",
        "block_gate_projection_weight",
        "block_down_projection_weight",
    )
    grouped: dict[int, dict[OptimizerParameterRole, OptimizerParameterSpec]] = {}
    for specification in specifications:
        if specification.graph_role in roles and specification.block_ordinal is not None:
            grouped.setdefault(specification.block_ordinal, {})[specification.graph_role] = (
                specification
            )
    indexed = {
        block_number: (values[roles[0]], values[roles[1]], values[roles[2]])
        for block_number, values in grouped.items()
        if tuple(values) == roles
    }
    if len(indexed) != len(grouped):
        raise OptimizerError("optimizer parameter metadata lacks one ordered block weight triple")
    return indexed


def _authenticate_selection(
    parameter_plan: OptimizerParameterPlan,
    selection: object,
    prior_coordinate: tuple[int, int] | None,
) -> OptimizerResetSelection:
    if type(selection) is not OptimizerResetSelection:
        raise OptimizerResetMaterialError(
            "reset request selections must contain exact OptimizerResetSelection values"
        )
    try:
        expected_ordinal = intermediate_update_cohort_ordinal(
            parameter_plan, selection.block_number, selection.intermediate_index
        )
    except OptimizerError as error:
        raise OptimizerResetMaterialError(
            "reset selection coordinate is outside the plan"
        ) from error
    coordinate = (selection.block_number, selection.intermediate_index)
    if prior_coordinate is not None and coordinate <= prior_coordinate:
        raise OptimizerResetMaterialError(
            "reset request selections must be numerically sorted and unique"
        )
    if (
        type(selection.update_cohort_ordinal) is not int
        or selection.update_cohort_ordinal != expected_ordinal
    ):
        raise OptimizerResetMaterialError(
            "reset selection update_cohort_ordinal is not derived from its coordinate"
        )
    if type(selection.neuron_reset_generation) is not int or not (
        1 <= selection.neuron_reset_generation <= _MAXIMUM_NEURON_RESET_GENERATION
    ):
        raise OptimizerResetMaterialError("reset selection generation is outside PRNG-001")
    return selection


def authenticate_reset_material_request(
    *,
    parameter_plan: OptimizerParameterPlan,
    current_parameter_generation_id: str,
    request: OptimizerResetMaterialRequest,
) -> None:
    """Authenticate the complete optimizer-owned provider request before decoding a result."""

    if type(request) is not OptimizerResetMaterialRequest:
        raise OptimizerResetMaterialError(
            "reset material request must be an exact OptimizerResetMaterialRequest"
        )
    if (
        type(request.configuration_identity) is not str
        or request.configuration_identity != OPTIMIZER_RESET_CONFIGURATION_IDENTITY
    ):
        raise OptimizerResetMaterialError("reset request configuration identity mismatch")
    _require_sha256(request.configuration_digest, "reset configuration digest")
    if request.current_parameter_generation_id != _require_sha256(
        current_parameter_generation_id, "current parameter generation identity"
    ):
        raise OptimizerResetMaterialError("reset request parameter generation mismatch")
    _require_sha256(request.current_parameter_generation_id, "reset parameter generation")
    if type(request.parameter_seed_identity) is not str or not request.parameter_seed_identity:
        raise OptimizerResetMaterialError("reset request parameter seed identity is absent")
    _require_sha256(
        request.initialization_lineage_identity_sha256,
        "reset request initialization lineage identity",
    )
    if (
        type(request.prng_semantics_id) is not str
        or request.prng_semantics_id != optimizer_reset_prng_semantics_id()
    ):
        raise OptimizerResetMaterialError("reset request PRNG semantics mismatch")
    if type(request.selections) is not tuple or not request.selections:
        raise OptimizerResetMaterialError("reset request selections must be a nonempty tuple")
    prior_coordinate: tuple[int, int] | None = None
    for selection in request.selections:
        authenticated = _authenticate_selection(parameter_plan, selection, prior_coordinate)
        prior_coordinate = (authenticated.block_number, authenticated.intermediate_index)


def _decode_tensor_material(
    material: object,
    *,
    expected_parameter_name: str,
    expected_axis: OptimizerResetTensorAxis,
    expected_fixed_index: int,
    expected_extent: int,
) -> FloatTensor:
    if type(material) is not OptimizerResetTensorMaterial:
        raise OptimizerResetMaterialError(
            "reset slice entries must contain exact OptimizerResetTensorMaterial values"
        )
    if (
        type(material.parameter_name) is not str
        or material.parameter_name != expected_parameter_name
    ):
        raise OptimizerResetMaterialError("reset tensor parameter name mismatch")
    observed_axis: object = material.axis
    observed_fixed_index: object = material.fixed_index
    if type(observed_axis) is not int or observed_axis != expected_axis:
        raise OptimizerResetMaterialError("reset tensor fixed axis mismatch")
    if type(observed_fixed_index) is not int or observed_fixed_index != expected_fixed_index:
        raise OptimizerResetMaterialError("reset tensor fixed index mismatch")
    if (
        type(material.extent) is not int
        or material.extent != expected_extent
        or type(material.element_count) is not int
        or material.element_count != expected_extent
    ):
        raise OptimizerResetMaterialError("reset tensor extent or element count mismatch")
    expected_sha256 = _require_sha256(material.payload_sha256, "reset tensor payload SHA-256")
    return decode_reset_fp32_source(
        material.little_endian_fp32_source,
        expected_element_count=expected_extent,
        expected_sha256=expected_sha256,
    )


def _authenticate_result_identities(
    result: OptimizerResetMaterialResult,
    request: OptimizerResetMaterialRequest,
) -> None:
    if (
        type(result.provider_identity) is not str
        or result.provider_identity != OPTIMIZER_RESET_PROVIDER_IDENTITY
    ):
        raise OptimizerResetMaterialError("reset provider identity mismatch")
    if (
        type(result.seed_identity) is not str
        or result.seed_identity != request.parameter_seed_identity
    ):
        raise OptimizerResetMaterialError("reset provider seed identity mismatch")
    if (
        type(result.route_identity) is not str
        or result.route_identity != OPTIMIZER_RESET_ROUTE_IDENTITY
    ):
        raise OptimizerResetMaterialError("reset provider route identity mismatch")
    if not hmac.compare_digest(
        _require_sha256(
            result.initialization_lineage_identity_sha256,
            "reset provider initialization lineage identity",
        ),
        request.initialization_lineage_identity_sha256,
    ):
        raise OptimizerResetMaterialError("reset provider initialization lineage mismatch")


def _decode_result_slices(
    specifications: Sequence[OptimizerParameterSpec],
    request: OptimizerResetMaterialRequest,
    result: OptimizerResetMaterialResult,
) -> tuple[_AuthenticatedOptimizerResetSlice, ...]:
    weight_index = _block_weight_index(specifications)
    decoded: list[_AuthenticatedOptimizerResetSlice] = []
    for expected_selection, materialized in zip(request.selections, result.slices, strict=True):
        if type(materialized) is not OptimizerResetSliceMaterial:
            raise OptimizerResetMaterialError(
                "reset provider slices must contain exact OptimizerResetSliceMaterial values"
            )
        if (
            type(materialized.selection) is not OptimizerResetSelection
            or materialized.selection != expected_selection
        ):
            raise OptimizerResetMaterialError("reset provider selection binding mismatch")
        block_specifications = weight_index.get(expected_selection.block_number)
        if block_specifications is None:
            raise OptimizerResetMaterialError("reset provider block inventory mismatch")
        up_specification, gate_specification, down_specification = block_specifications
        decoded.append(
            _AuthenticatedOptimizerResetSlice(
                selection=expected_selection,
                up_projection_row=_decode_tensor_material(
                    materialized.up_projection_row,
                    expected_parameter_name=up_specification.name,
                    expected_axis=0,
                    expected_fixed_index=expected_selection.intermediate_index,
                    expected_extent=up_specification.shape[1],
                ),
                gate_projection_row=_decode_tensor_material(
                    materialized.gate_projection_row,
                    expected_parameter_name=gate_specification.name,
                    expected_axis=0,
                    expected_fixed_index=expected_selection.intermediate_index,
                    expected_extent=gate_specification.shape[1],
                ),
                down_projection_column=_decode_tensor_material(
                    materialized.down_projection_column,
                    expected_parameter_name=down_specification.name,
                    expected_axis=1,
                    expected_fixed_index=expected_selection.intermediate_index,
                    expected_extent=down_specification.shape[0],
                ),
            )
        )
    return tuple(decoded)


def authenticate_and_decode_reset_material(
    *,
    parameter_plan: OptimizerParameterPlan,
    current_parameter_generation_id: str,
    specifications: Sequence[OptimizerParameterSpec],
    request: OptimizerResetMaterialRequest,
    result: OptimizerResetMaterialResult,
) -> tuple[_AuthenticatedOptimizerResetSlice, ...]:
    """Authenticate every result field, then decode private nonaliasing binary32 copies."""

    if type(result) is not OptimizerResetMaterialResult:
        raise OptimizerResetMaterialError(
            "reset provider result must be an exact OptimizerResetMaterialResult"
        )
    source_cleanups = _reset_material_source_cleanups(result)
    with _cleanup_scope(*source_cleanups):
        authenticate_reset_material_request(
            parameter_plan=parameter_plan,
            current_parameter_generation_id=current_parameter_generation_id,
            request=request,
        )
        if type(result.request) is not OptimizerResetMaterialRequest or result.request != request:
            raise OptimizerResetMaterialError("reset provider did not echo the exact request")
        _authenticate_result_identities(result, request)
        if type(result.slices) is not tuple or len(result.slices) != len(request.selections):
            raise OptimizerResetMaterialError("reset provider slice inventory mismatch")
        return _decode_result_slices(specifications, request, result)


def apply_private_resets(
    *,
    logical_state: tuple[Mapping[str, FloatTensor], ParameterMap, ParameterMap],
    cohort_ages: UpdateCohortAgeState,
    materialized_slices: tuple[_AuthenticatedOptimizerResetSlice, ...],
    specifications: Sequence[OptimizerParameterSpec],
) -> tuple[ParameterMap, ParameterMap, ParameterMap, UpdateCohortAgeState]:
    """Build complete private parameter, moment, and age reset candidates."""

    parameters, first_moment, second_moment = logical_state
    next_parameters = {name: tensor.copy() for name, tensor in parameters.items()}
    next_first = {name: tensor.copy() for name, tensor in first_moment.items()}
    next_second = {name: tensor.copy() for name, tensor in second_moment.items()}
    first_product = cohort_ages.first_beta_product.copy()
    second_product = cohort_ages.second_beta_product.copy()
    for materialized in materialized_slices:
        selection = materialized.selection
        up_name, gate_name, down_name = block_weight_names(specifications, selection.block_number)
        index = selection.intermediate_index
        next_parameters[up_name][index, :] = materialized.up_projection_row
        next_parameters[gate_name][index, :] = materialized.gate_projection_row
        next_parameters[down_name][:, index] = materialized.down_projection_column
        for logical_moment in (next_first, next_second):
            if up_name in logical_moment:
                logical_moment[up_name][index, :] = np.float32(0.0)
                logical_moment[gate_name][index, :] = np.float32(0.0)
                logical_moment[down_name][:, index] = np.float32(0.0)
        first_product[selection.update_cohort_ordinal] = np.float32(1.0)
        second_product[selection.update_cohort_ordinal] = np.float32(1.0)
    next_ages = replace(
        cohort_ages,
        first_beta_product=readonly_tensor(first_product),
        second_beta_product=readonly_tensor(second_product),
    )
    return next_parameters, next_first, next_second, next_ages
