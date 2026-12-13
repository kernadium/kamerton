"""Memory-only python_triton execution receipts, not a selected public selftest report format."""

from dataclasses import dataclass

from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.diagnostics.self_check import NoEvidence

from kamerton_triton.tensorpack import TensorRecord


@dataclass(frozen=True, slots=True)
class KnownAnswerRun:
    fixture_id: str
    input_sha256: str
    production_primitive: str
    actual: bytes
    expected: bytes

    @property
    def passed(self) -> bool:
        return self.actual == self.expected


@dataclass(frozen=True, slots=True)
class TensorObservation:
    comparison_id: str
    actual: TensorRecord
    expected: TensorRecord

    @property
    def exact_bytes_equal(self) -> bool:
        """Diagnostic only; byte equality does not supply a missing numerical tolerance."""
        return self.actual.payload == self.expected.payload


@dataclass(frozen=True, slots=True)
class NumericalFixtureRun:
    fixture_id: str
    resolved_execution: RequestedExecution
    input_sha256: str
    source_artifact_sha256: tuple[str, ...]
    tolerance_artifact_sha256: tuple[str, ...]
    observations: tuple[TensorObservation, ...]
    unresolved_tolerances: tuple[NoEvidence, ...]
    actual_state_payloads: tuple[tuple[str, bytes], ...] = ()
    expected_state_payloads: tuple[tuple[str, bytes], ...] = ()
    parameter_generations: tuple[str, str] | None = None
    actual_graph_payloads: tuple[bytes, ...] = ()
    expected_graph_payloads: tuple[bytes, ...] = ()
