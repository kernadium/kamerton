"""Observed decision input identities, not copied policy values or static pins."""

import hashlib
from pathlib import Path

import pytest
from kamerton_quality.coverage_core.coverage_gate import canonical_json_bytes
from kamerton_quality.decision_contracts.decision_contract_checks import (
    validate_supplemental_decision,
    validate_supplemental_decisions,
)
from kamerton_quality.decision_contracts.decision_contracts import load_canonical_object

_ROOT = Path(__file__).resolve().parents[4]


def test_should_observe_actual_prng_bytes_when_its_semantic_contract_is_validated() -> None:
    # Given: the current concrete PRNG contract, not a retained installation fingerprint.
    raw = (_ROOT / "spec/decisions/PRNG-001.json").read_bytes()
    # When: current concrete validation observes its actual input identity.
    decision_id, identity = validate_supplemental_decision(_ROOT, "PRNG-001")
    identities = validate_supplemental_decisions(_ROOT)
    # Then: the observed file identity describes actual input bytes, not authorization.
    assert decision_id == "PRNG-001"
    assert (identity.byte_count, identity.sha256) == (len(raw), hashlib.sha256(raw).hexdigest())
    assert identities == {decision_id: identity}
    assert (_ROOT / "spec/decisions/PRNG-001.json").read_bytes() == raw


@pytest.mark.parametrize(
    "name",
    (
        "NUMERICS-001",
        "VOCAB-001",
        "MEAS-001",
        "OPT-STATE-001",
        "NAMESPACE-001",
        "PROTOCOL-001",
        "PRNG-001",
        "SCEN-001",
        "TOL-001",
    ),
    ids=(
        "numerics",
        "vocab",
        "measurement",
        "optimizer-state",
        "namespace",
        "protocol",
        "prng",
        "scenarios",
        "tolerances",
    ),
)
def test_should_report_observed_identity_when_current_canonical_decision_bytes_are_read(
    name: str,
) -> None:
    # Given: current bytes, with no candidate/history/approval-file comparison in this reader.
    path = _ROOT / f"spec/decisions/{name}.json"
    raw = path.read_bytes()
    # When: the existing strict canonical reader describes its actual input.
    document, identity = load_canonical_object(path)
    # Then: canonical integrity and observed size/hash remain, independently of semantics.
    assert document["decision_id"] == name
    assert canonical_json_bytes(document) == raw
    assert (identity.byte_count, identity.sha256) == (len(raw), hashlib.sha256(raw).hexdigest())
