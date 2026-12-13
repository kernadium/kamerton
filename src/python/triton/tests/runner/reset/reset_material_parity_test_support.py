"""Fresh seam results, forged byte sources and the canonical test-only decoding oracle.

Canonical neuron_reset_material is imported as an oracle only; Triton product code owns its reset
material authentication and decoding (optimizer.reset_material) and never imports it.
"""

import io
import struct
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import BinaryIO, Final

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import (
    authenticate_and_decode_reset_material,
    authenticate_reset_material_request,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
    optimizer_parameter_specifications,
)

from kamerton_triton.configuration import plan_parameter_shapes
from kamerton_triton.optimizer.reset_material import material_reader
from kamerton_triton.runner.reset.optimizer_reset_material import (
    OptimizerResetAuthority,
    optimizer_reset_material_provider,
)
from tests.optimizer.reset.optimizer_reset_material_test_support import (
    CURRENT_PARAMETER_GENERATION,
    ProviderFixture,
    canonical_plan,
    payload,
)

ROLES: Final = ("up_projection_row", "gate_projection_row", "down_projection_column")
NONFINITE_BINARY32: Final = struct.pack("<I", 0x7F80_0000)  # contract: IEEE binary32 +infinity

type ResultForgery = Callable[[OptimizerResetMaterialResult], OptimizerResetMaterialResult]


@dataclass(slots=True)
class ForgedSource:
    """A reopenable bounded source whose declared extent and served bytes are chosen freely."""

    byte_count: int
    served: bytes
    closed: bool = False
    opened: list[int] = field(default_factory=list)

    def open_source(self) -> BinaryIO:
        if self.closed:
            raise RuntimeError("forged source used after close")
        self.opened.append(len(self.opened))
        return io.BytesIO(self.served)

    def close(self) -> None:
        self.closed = True


def own_authority(fixture: ProviderFixture) -> OptimizerResetAuthority:
    """Copy the oracle authority's six fields into python_triton's own authority record."""

    oracle = fixture.authority
    return OptimizerResetAuthority(
        configuration_payload=oracle.configuration_payload,
        configuration_byte_count=oracle.configuration_byte_count,
        configuration_digest=oracle.configuration_digest,
        initialization_record_payload=oracle.initialization_record_payload,
        initialization_record_byte_count=oracle.initialization_record_byte_count,
        initialization_record_digest=oracle.initialization_record_digest,
    )


def fresh_result(fixture: ProviderFixture) -> OptimizerResetMaterialResult:
    """Materialize one fresh python_triton provider result whose sources are still open."""

    provider = optimizer_reset_material_provider(authority=own_authority(fixture))
    return provider.materialize_reset_material(fixture.request)


def with_tensor(
    result: OptimizerResetMaterialResult, role: str, **changes: object
) -> OptimizerResetMaterialResult:
    """Replace fields of one tensor of the first slice, keeping every other slice intact."""

    first = result.slices[0]
    tensor: OptimizerResetTensorMaterial = getattr(first, role)
    forged = replace(tensor, **changes)  # type: ignore[arg-type]  # negative control: forgery
    slice_material = replace(first, **{role: forged})  # type: ignore[arg-type]  # negative control: forged tensor under its role
    return replace(result, slices=(slice_material, *result.slices[1:]))


def with_served_bytes(
    result: OptimizerResetMaterialResult, served: bytes, *, declared: int | None = None
) -> OptimizerResetMaterialResult:
    """Serve chosen bytes from the first up-projection row's source."""

    extent = result.slices[0].up_projection_row.extent
    source = ForgedSource(extent * 4 if declared is None else declared, served)
    return with_tensor(result, "up_projection_row", little_endian_fp32_source=source)


def first_row_bytes(result: OptimizerResetMaterialResult) -> bytes:
    """Read the first up-projection row once without closing its operation-lifetime source."""

    return payload(result.slices[0].up_projection_row)


def own_decode(fixture: ProviderFixture, result: object) -> tuple[tuple[bytes, ...], ...]:
    """Decode through python_triton's own reset-material decoder into per-slice byte triples."""

    model = fixture.configuration.model_configuration
    decoded = material_reader.authenticate_and_decode_material(
        plan_parameter_shapes(model),
        model,
        CURRENT_PARAMETER_GENERATION,
        fixture.request,
        result,
    )
    return tuple(tuple(getattr(value, role) for role in ROLES) for value in decoded)


def oracle_decode(fixture: ProviderFixture, result: object) -> tuple[tuple[bytes, ...], ...]:
    """Decode through canonical's seam decoder (test-only oracle) into byte triples."""

    plan = canonical_plan(fixture.configuration)
    decoded = authenticate_and_decode_reset_material(
        parameter_plan=plan,
        current_parameter_generation_id=CURRENT_PARAMETER_GENERATION,
        specifications=optimizer_parameter_specifications(plan),
        request=fixture.request,
        result=result,  # type: ignore[arg-type]  # negative control: forged results are objects
    )
    return tuple(
        tuple(getattr(value, role).astype("<f4").tobytes() for role in ROLES) for value in decoded
    )


def own_request_check(fixture: ProviderFixture, request: object) -> None:
    """Authenticate a seam request through python_triton's own request authentication."""

    material_reader.authenticate_material_request(
        fixture.configuration.model_configuration, CURRENT_PARAMETER_GENERATION, request
    )


def oracle_request_check(fixture: ProviderFixture, request: object) -> None:
    """Authenticate a seam request through canonical's request authentication (oracle)."""

    authenticate_reset_material_request(
        parameter_plan=canonical_plan(fixture.configuration),
        current_parameter_generation_id=CURRENT_PARAMETER_GENERATION,
        request=request,  # type: ignore[arg-type]  # negative control: forged requests are objects
    )


def forged_selection_request(
    request: OptimizerResetMaterialRequest, selections: tuple[object, ...]
) -> OptimizerResetMaterialRequest:
    """Replace the whole selection tuple, possibly with non-seam values."""

    return replace(request, selections=selections)  # type: ignore[arg-type]  # negative control: non-seam selections


def slice_with_selection(
    result: OptimizerResetMaterialResult, **changes: object
) -> OptimizerResetMaterialResult:
    """Echo a different selection inside the first provider slice."""

    first: OptimizerResetSliceMaterial = result.slices[0]
    selection = replace(first.selection, **changes)  # type: ignore[arg-type]  # negative control: forged selection echo
    return replace(result, slices=(replace(first, selection=selection), *result.slices[1:]))
