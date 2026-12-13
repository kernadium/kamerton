"""Stored optimizer fields and identity framing; native classes retain authentication."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, cast

from kamerton_canonical.configuration import OptimizerStateCompatibility
from kamerton_canonical.configuration.optimizer_state_compatibility import (
    require_optimizer_state_compatibility,
)


class _StateIdentity(Protocol):
    def __init__(
        self, configuration_sha256: str, compatibility: OptimizerStateCompatibility
    ) -> None: ...

    @property
    def configuration_sha256(self) -> str: ...

    @property
    def compatibility(self) -> OptimizerStateCompatibility: ...


def require_compatible_state_identity[Identity: _StateIdentity](
    source: Identity,
    target: Identity,
    identity_type: type[Identity],
    refusal: Callable[[str], Exception],
) -> None:
    """Revalidate the native source identity and compare the whole OPT-STATE-001 projection."""

    try:
        if type(source) is not identity_type or type(target) is not identity_type:
            raise ValueError("optimizer state identity must use its exact type")
        identity_type(source.configuration_sha256, source.compatibility)
        require_optimizer_state_compatibility(source.compatibility, target.compatibility)
    except (AttributeError, TypeError, ValueError) as error:
        raise refusal(f"optimizer state identity is incompatible: {error}") from error


@dataclass(frozen=True, slots=True)
class StepRequestFields[Parameters, Gradients, State]:
    parameter_source: Parameters
    gradient_source: Gradients
    optimizer_state: State


@dataclass(frozen=True, slots=True)
class StepResultFields[Parameters, State]:
    parameters: Parameters
    optimizer_state: State


@dataclass(frozen=True, slots=True)
class StateTensorFields[Shape, DataType, Receipt]:
    canonical_name: str
    shape: Shape
    element_dtype: DataType
    _receipt: Receipt
    _output_index: int = 0

    def with_receipt[NextReceipt, Tensor](
        self,
        receipt: NextReceipt,
        output_index: int,
        construct: Callable[[str, Shape, DataType, NextReceipt, int], Tensor],
    ) -> Tensor:
        """Project unchanged value fields through the caller's native state-tensor constructor."""

        return construct(self.canonical_name, self.shape, self.element_dtype, receipt, output_index)

    def _require_metadata(self, shape_type: type[Shape], dtype_type: type[DataType]) -> None:
        """Check value fields only; completed receipt ownership remains engine-native."""

        if (
            type(self.canonical_name) is not str
            or not self.canonical_name
            or type(self.shape) is not shape_type
            or type(self.element_dtype) is not dtype_type
            or type(self._output_index) is not int
            or self._output_index < 0
        ):
            raise TypeError("optimizer state tensor metadata is invalid")


@dataclass(frozen=True, slots=True)
class Binary32MomentFields[Tensor]:
    values: Tensor


@dataclass(frozen=True, slots=True)
class BlockwiseMomentFields[Tensor]:
    moment_code: Tensor
    moment_scale: Tensor


@dataclass(frozen=True, slots=True)
class ParameterMomentFields[Descriptor, Moment]:
    descriptor: Descriptor
    first_moment: Moment
    second_moment: Moment


@dataclass(frozen=True, slots=True)
class CohortAgeFields[Tensor]:
    first_beta_product: Tensor
    second_beta_product: Tensor
    # OPT-AGE-001: exact uint64 successful-apply receipt metadata, not a bias-correction scalar.
    update_count: int


@dataclass(frozen=True, slots=True)
class OptimizerStateFields[Variant, Parameter, Age, View, Identity]:
    optimizer_variant: Variant
    parameter_states: tuple[Parameter, ...]
    cohort_ages: Age
    parameter_generation_id: str
    _parameter_views: tuple[View, ...] = field(repr=False, compare=False)
    identity: Identity


class _IdentityDigest(Protocol):
    def update(self, payload: bytes, /) -> None: ...


def append_generation_fields(digest: _IdentityDigest, fields: tuple[str, ...]) -> None:
    """Append existing ASCII identity framing; native callers own domain and trailing order."""

    for value in fields:
        payload = value.encode("ascii")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)


def optimizer_apply_generation(
    domain: bytes,
    fields: tuple[str, ...],
    state_framing: tuple[bytes, ...],
) -> str:
    """Preserve each original engine domain and its declared successful-count framing order."""

    digest = hashlib.sha256(domain)
    append_generation_fields(digest, fields)
    for frame in state_framing:
        digest.update(frame)
    return digest.hexdigest()


def optimizer_reset_generation(domain: bytes, event_projection: bytes) -> str:
    """Hash the unchanged reset event projection under the native engine domain."""

    return hashlib.sha256(domain + event_projection).hexdigest()


def state_tensor_receipt_projection[
    Shape,
    DataType,
    Receipt,
    Tensor,
](
    construct: Callable[[str, Shape, DataType, Receipt, int], Tensor],
) -> Callable[[Tensor, Receipt, int], Tensor]:
    """Bind an engine's exact tensor constructor to the existing unchanged-field projection."""

    def project(previous: Tensor, receipt: Receipt, output_index: int) -> Tensor:
        fields = cast(StateTensorFields[Shape, DataType, object], previous)
        return fields.with_receipt(receipt, output_index, construct)

    return project
