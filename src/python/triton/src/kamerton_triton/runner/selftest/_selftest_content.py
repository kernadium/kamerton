"""Selftest identities authenticate retained answers and preserve actual executed pack bytes."""

import hashlib

from kamerton_canonical.runner.protocol.artifact_identity import ArtifactReference
from kamerton_canonical.runner.protocol.record_identity import pack_identity as _pack_identity

from kamerton_triton.tensorpack import read_tensor_pack

from .._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from ._private_fixture_comparisons import observations
from ._private_fixture_records import NumericalFixtureRun, TensorObservation

__all__ = [
    "_compared_payloads",
    "_pack_identity",
    "_require_capture",
    "_require_source_hashes",
]


def _compared_payloads(
    run: NumericalFixtureRun, *, graph: bool
) -> tuple[tuple[bytes, ...], tuple[bytes, ...]]:
    if graph:
        if run.actual_state_payloads or run.expected_state_payloads:
            raise ValueError("selftest graph capture cannot substitute optimizer state packs")
        return run.actual_graph_payloads, run.expected_graph_payloads
    if run.actual_graph_payloads or run.expected_graph_payloads:
        raise ValueError("selftest optimizer capture cannot substitute graph phase packs")
    actual = dict(run.actual_state_payloads)
    expected = dict(run.expected_state_payloads)
    roles = ("parameters", "optimizer_state_tensorpack")
    if (
        len(actual) != len(run.actual_state_payloads)
        or len(expected) != len(run.expected_state_payloads)
        or not all(role in actual and role in expected for role in roles)
    ):
        raise ValueError("selftest optimizer compared packs are missing or duplicated")
    return tuple(actual[role] for role in roles), tuple(expected[role] for role in roles)


def _require_source_hashes(
    run: NumericalFixtureRun, references: dict[str, ArtifactReference]
) -> None:
    roles: tuple[str, ...]
    if run.fixture_id == "graph_case1a_forward_backward":
        roles = ("configuration", "initial_parameters", "logical_input", "logical_target")
    else:
        prefix = run.fixture_id.rsplit(".", 1)[1]
        roles = (
            *(
                f"{prefix}_starting_{role}"
                for role in (
                    "parameters",
                    "optimizer_state_tensorpack",
                    "optimizer_state",
                    "neuron_reset_ledger",
                )
            ),
            f"{prefix}_expected_gradient_snapshot",
            f"{prefix}_freeze_selection",
            "configuration",
        )
    if run.source_artifact_sha256 != tuple(references[role].sha256 for role in roles):
        raise ValueError(
            "selftest executed source identities differ from retained configuration/input/state"
        )


def _require_capture(
    run: NumericalFixtureRun,
    references: tuple[ArtifactReference, ...],
    actual: tuple[bytes, ...],
    expected: tuple[bytes, ...],
) -> None:
    if len(actual) != len(references) or len(expected) != len(references):
        raise ValueError(
            "selftest requires every actual compared pack, not missing or wrapper identities"
        )
    captured: list[TensorObservation] = []
    for reference, current, retained in zip(references, actual, expected, strict=True):
        _pack_identity(reference, retained, expected=True)
        observed = read_tensor_pack(
            current, hashlib.sha256(current).hexdigest(), FORWARD_RESOURCE_BUDGET
        )
        answer = read_tensor_pack(retained, reference.sha256, FORWARD_RESOURCE_BUDGET)
        captured.extend(observations(observed.records, answer.records))
    if tuple(captured) != run.observations:
        raise ValueError("selftest captured pack records differ from executed tensor observations")
