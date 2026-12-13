"""Closed GRAPH-001 workload configuration for one optional batched operation."""

from dataclasses import dataclass
from typing import Final, Literal, final, get_args

from .errors import WorkloadConfigurationError

_MAXIMUM_DIMENSION: Final = 2_147_483_647

type LossIdentity = Literal["mean_squared_error", "softmax_cross_entropy"]

_LOSS_IDENTITIES: Final[frozenset[str]] = frozenset(get_args(LossIdentity.__value__))


def _require_loss_identity(value: object) -> None:
    if value is not None and (type(value) is not str or value not in _LOSS_IDENTITIES):
        raise WorkloadConfigurationError(
            "loss_identity must be null or inside the closed GRAPH-001 registry"
        )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class WorkloadConfiguration:
    """Carry an explicit batch size and nullable selected loss for one workload."""

    batch_size: int
    loss_identity: LossIdentity | None

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= _MAXIMUM_DIMENSION:
            raise WorkloadConfigurationError(
                f"batch_size must be an integer in [1,{_MAXIMUM_DIMENSION}]"
            )
        _require_loss_identity(self.loss_identity)


def _revalidate_workload_configuration(value: object) -> WorkloadConfiguration:
    """Return a fresh validated snapshot of one exact workload value."""

    if type(value) is not WorkloadConfiguration:
        raise WorkloadConfigurationError(
            "workload_configuration must be an exact WorkloadConfiguration"
        )
    candidate = value
    try:
        return WorkloadConfiguration(
            batch_size=candidate.batch_size,
            loss_identity=candidate.loss_identity,
        )
    except AttributeError as error:
        raise WorkloadConfigurationError(
            "workload_configuration is an incomplete forged exact-type value"
        ) from error


__all__ = ["LossIdentity", "WorkloadConfiguration"]
