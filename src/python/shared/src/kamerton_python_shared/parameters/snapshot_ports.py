"""Native parameter-source snapshot admission, separate from state allocation/transfer."""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_python_shared.data_type.storage import SourceSnapshotFailure, capture_source_snapshot


class _ParameterSnapshot[Binding](Protocol):
    @property
    def bindings(self) -> tuple[Binding, ...]: ...

    @property
    def parameter_generation_id(self) -> str: ...


class ParameterSnapshotSource[Plan, Snapshot](Protocol):
    def snapshot(self, parameter_plan: Plan) -> Snapshot: ...


def parameter_snapshot_fields[Descriptor, Binding, Code](
    snapshot: _ParameterSnapshot[Binding],
    plan: Iterable[Descriptor],
    snapshot_type: type[_ParameterSnapshot[Binding]],
    error_type: Callable[[Code, str], Exception],
    failure_codes: tuple[Code, Code],
) -> tuple[tuple[Descriptor, ...], tuple[Binding, ...], str]:
    """Share only exact metadata capture; native bindings and generation admission remain owned."""

    source_failed, plan_mismatch = failure_codes
    if type(snapshot) is not snapshot_type:
        raise error_type(source_failed, "optimizer parameter source returned a foreign snapshot")
    try:
        expected = tuple(plan)
        bindings = snapshot.bindings
        generation_id = snapshot.parameter_generation_id
    except (AttributeError, MemoryError, TypeError, ValueError) as error:
        raise error_type(source_failed, "optimizer parameter snapshot is incomplete") from error
    if len(bindings) != len(expected):
        raise error_type(plan_mismatch, "parameter source entry count differs from the graph plan")
    return expected, bindings, generation_id


def authenticate_parameter_snapshot[Descriptor, Binding, Code](
    snapshot: _ParameterSnapshot[Binding],
    plan: Iterable[Descriptor],
    snapshot_type: type[_ParameterSnapshot[Binding]],
    validate_bindings: Callable[[tuple[Descriptor, ...], tuple[Binding, ...]], None],
    failures: tuple[Callable[[Code, str], Exception], tuple[Code, Code, Code]],
) -> None:
    """Join stored metadata with the engine's unchanged native binding validator."""

    error_type, (source_failed, plan_mismatch, invalid_generation) = failures
    expected, bindings, generation_id = parameter_snapshot_fields(
        snapshot, plan, snapshot_type, error_type, (source_failed, plan_mismatch)
    )
    validate_bindings(expected, bindings)
    if re.fullmatch(r"[0-9a-f]{64}\Z", generation_id, flags=re.ASCII) is None:
        raise error_type(
            invalid_generation, "optimizer parameter generation must be lowercase SHA-256"
        )


@dataclass(frozen=True, slots=True)
class ParameterSourceReader[Descriptor, Binding, Snapshot, Code]:
    """Native snapshot/catch/binding guards for one unchanged source admission operation."""

    snapshot_type: type[Snapshot]
    source_failure: SourceSnapshotFailure
    validate_bindings: Callable[[tuple[Descriptor, ...], tuple[Binding, ...]], None]
    failures: tuple[Callable[[Code, str], Exception], tuple[Code, Code, Code]]

    def read_source[Plan](
        self, source: ParameterSnapshotSource[Plan, Snapshot], plan: Plan
    ) -> Snapshot:
        """Capture the native source before iterating its plan, using the bound native catch set."""

        return self.read(cast(Iterable[Descriptor], plan), lambda: source.snapshot(plan))

    def read(self, plan: Iterable[Descriptor], read_source: Callable[[], Snapshot]) -> Snapshot:
        snapshot = capture_source_snapshot(read_source, self.source_failure)
        authenticate_parameter_snapshot(
            cast(_ParameterSnapshot[Binding], snapshot),
            plan,
            cast(type[_ParameterSnapshot[Binding]], self.snapshot_type),
            self.validate_bindings,
            self.failures,
        )
        return snapshot
