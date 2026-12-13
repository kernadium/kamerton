"""Retained optimizer inputs shared by Python selftests, never generated reference state."""

from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_canonical.runner.protocol.artifact_identity import CaseManifest
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.selftest.case_sources import RetainedCaseSources


def retained_optimizer_payloads(
    fixtures: RetainedCaseSources, case: CaseManifest, prefix: str
) -> tuple[OptimizerStateArtifactPayloads, PayloadIdentity]:
    """Resolve three authenticated members from the original case, never ambient paths."""
    descriptor = next(row for row in case.artifacts if row.role == prefix + "_optimizer_state")
    return OptimizerStateArtifactPayloads(
        descriptor_bytes=fixtures.case_artifact(case, prefix + "_optimizer_state"),
        state_tensorpack_bytes=fixtures.case_artifact(case, prefix + "_optimizer_state_tensorpack"),
        neuron_reset_generation_ledger_bytes=fixtures.case_artifact(
            case, prefix + "_neuron_reset_ledger"
        ),
    ), PayloadIdentity(byte_count=int(descriptor.byte_count), sha256=descriptor.sha256)


def require_optimizer_apply(roster_id: str, apply_index: int) -> str:
    """Keep the exact two retained variants and four apply ordinals closed."""
    if (
        roster_id not in ("2a", "3")
        or type(apply_index) is not int
        or apply_index not in (1, 2, 3, 4)
    ):
        raise ValueError(
            "optimizer selftest requires its exact two variants and four apply ordinals"
        )
    return f"apply{apply_index:02d}"
