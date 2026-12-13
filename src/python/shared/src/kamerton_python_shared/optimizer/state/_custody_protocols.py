"""Private structural typing protocols for optimizer state custody checks."""

from __future__ import annotations

from typing import Protocol, TypeIs

from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.data_type.storage import ExpectedParameterShape, ParameterStorage
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode


class StateStorageDescriptor[Identity](ParameterStorage, Protocol):
    @property
    def storage_identity(self) -> Identity: ...


class _StateView(Protocol):
    @property
    def descriptor(self) -> StateStorageDescriptor[object]: ...


class _SourceBinding[Descriptor](Protocol):
    @property
    def descriptor(self) -> Descriptor: ...

    @property
    def tensor_view(self) -> _StateView: ...


class _StateTensor(Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def shape(self) -> ExpectedParameterShape: ...

    @property
    def element_dtype(self) -> object: ...

    @property
    def tensor_view(self) -> _StateView: ...


class _MomentPair[Moment](Protocol):
    @property
    def first_moment(self) -> Moment: ...

    @property
    def second_moment(self) -> Moment: ...


class _DescribedMomentPair[Descriptor, Moment](_MomentPair[Moment], Protocol):
    @property
    def descriptor(self) -> Descriptor: ...


class _HeaderAge(Protocol):
    @property
    def update_count(self) -> int: ...


class _StateHeader(Protocol):
    @property
    def optimizer_variant(self) -> object: ...

    @property
    def parameter_generation_id(self) -> str: ...

    @property
    def parameter_states(self) -> tuple[object, ...]: ...

    @property
    def cohort_ages(self) -> _HeaderAge: ...


class _HeaderParameters(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...

    @property
    def bindings(self) -> tuple[_SourceBinding[ParameterDescriptor], ...]: ...


class _ParameterMomentInventory[Moment](_MomentPair[Moment], Protocol):
    @property
    def descriptor(self) -> ParameterDescriptor: ...


class _Binary32Moment[Tensor](Protocol):
    @property
    def values(self) -> Tensor: ...


class _BlockwiseMoment[Tensor](Protocol):
    @property
    def moment_code(self) -> Tensor: ...

    @property
    def moment_scale(self) -> Tensor: ...


class _BetaProductPair[Tensor](Protocol):
    @property
    def first_beta_product(self) -> Tensor: ...

    @property
    def second_beta_product(self) -> Tensor: ...

    @property
    def update_count(self) -> int: ...


class _IdentifiedView[Identity](Protocol):
    @property
    def descriptor(self) -> StateStorageDescriptor[Identity]: ...


class _IdentifiedViewOwner[Identity](Protocol):
    @property
    def tensor_view(self) -> _IdentifiedView[Identity]: ...


class _IdentifiedCohortAges[Identity](Protocol):
    @property
    def first_beta_product(self) -> _IdentifiedViewOwner[Identity]: ...

    @property
    def second_beta_product(self) -> _IdentifiedViewOwner[Identity]: ...


class _OccupiedOptimizerState[Identity, Moment](Protocol):
    @property
    def parameter_states(self) -> tuple[_MomentPair[Moment], ...]: ...

    @property
    def cohort_ages(self) -> _IdentifiedCohortAges[Identity]: ...


type _OccupiedMoment[Identity] = (
    _Binary32Moment[_IdentifiedViewOwner[Identity]]
    | _BlockwiseMoment[_IdentifiedViewOwner[Identity]]
)


def _is_binary32_occupied[Identity](
    candidate: _OccupiedMoment[Identity], binary32_type: object
) -> TypeIs[_Binary32Moment[_IdentifiedViewOwner[Identity]]]:
    return type(candidate) is binary32_type


class _CodedErrorType(Protocol):
    def __call__(self, code: OptimizerStateErrorCode, message: str, /) -> Exception: ...
