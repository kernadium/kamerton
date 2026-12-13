"""Planted role-closure controls only; canonical answers never stand in for executed math."""

import os
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, sha256_bytes
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.current_answers.placement import answer_directory
from native_graph_qualification_comparison import (
    case_members,
    judge_graph_phase,
    records,
    retained_answer,
    selected_case1b_manifest,
)
from native_graph_qualification_transport import retained

SOURCE_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def linked_answer(tmp_path: Path) -> tuple[Path, JsonObject, bytes]:
    """Create only test-owned CAS bytes and their second link, not a golden answer."""
    payload = b"synthetic retained-answer custody control"
    digest = sha256_bytes(payload)
    relative = "objects/sha256/" + digest[:2] + "/" + digest
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    os.link(path, tmp_path / "second-link")
    reference: JsonObject = {
        "path": relative,
        "byte_count": str(len(payload)),
        "sha256": digest,
    }
    return tmp_path, reference, payload


def test_should_authenticate_answer_when_exact_cas_bytes_have_multiple_links(
    linked_answer: tuple[Path, JsonObject, bytes],
) -> None:
    # Given: identical selected answer bytes with two links, not an output descriptor.
    root, reference, payload = linked_answer
    # When: the answer reader authenticates the exact selected content address.
    actual = retained_answer(root, reference)
    # Then: linking does not change the authenticated answer bytes.
    assert actual == payload


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("tamper", id="changed-answer-bytes"),
        pytest.param("symlink", id="symlinked-answer"),
        pytest.param("path", id="non-content-addressed-answer"),
        pytest.param("escape", id="escaping-answer-path"),
    ),
)
def test_should_refuse_answer_when_selected_cas_authority_changes(
    linked_answer: tuple[Path, JsonObject, bytes], fault: str
) -> None:
    # Given: a contradiction in test-owned answer bytes or their rooted CAS location.
    root, reference, payload = linked_answer
    path = root / str(reference["path"])
    if fault == "tamper":
        path.write_bytes(b"x" * len(payload))
        message = "retained answer bytes differ"
    elif fault == "symlink":
        path.unlink()
        path.symlink_to(root / "second-link")
        message = "answer is a symlink"
    elif fault == "path":
        reference["path"] = "second-link"
        message = "not its content address"
    else:
        owner = root / "owner"
        owner.mkdir()
        (owner / "objects").symlink_to(root / "objects", target_is_directory=True)
        root = owner
        message = "escapes owner"
    # When: the answer reader checks its unchanged selected authority.
    with pytest.raises((ValueError, OSError), match=message) as refusal:
        retained_answer(root, reference)
    # Then: no altered bytes, alias or escaping path is adopted.
    assert refusal.match(message)


def test_should_refuse_candidate_when_captured_descriptor_has_multiple_links(
    linked_answer: tuple[Path, JsonObject, bytes],
) -> None:
    # Given: the same two-link inode presented as external captured output.
    root, reference, _payload = linked_answer
    # When: the unchanged capture transport checks its stronger inode-ownership contract.
    with pytest.raises(BenchmarkError, match="cannot read regular descriptor") as refusal:
        retained(root, reference)
    # Then: answer authentication does not relax candidate descriptor custody.
    assert refusal.value.code == "BENCH_FILE_READ"


def test_should_authenticate_retained_setup_when_original_inventory_owns_selection() -> None:
    # Given: the exact repository CAS answers, without changing their inode ownership.
    fixture_root = answer_directory(SOURCE_ROOT, "docs/evidence/goldens/v1")
    selected = selected_case1b_manifest(fixture_root, source_root=SOURCE_ROOT)
    members = case_members(fixture_root, selected)
    canonical = records(retained_answer(fixture_root, members["phase01_expected_forward"]))
    # When: the unchanged judge consumes the complete declared forward inventory.
    judged = judge_graph_phase(SOURCE_ROOT, fixture_root, selected, "forward", canonical)
    # Then: setup includes every selected role; this is not executed engine numerical evidence.
    assert tuple(row.stored_name for row in judged) == tuple(row.name for row in canonical)
    assert judged


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("missing", id="missing-required-role"),
        pytest.param("extra", id="extra-unselected-role"),
        pytest.param("repeated", id="repeated-role"),
    ),
)
def test_should_refuse_candidate_role_drift_when_retained_inventory_owns_selection(
    fault: str,
) -> None:
    # Given: canonical records used ONLY to plant a structural negative, not numerical evidence.
    fixture_root = answer_directory(SOURCE_ROOT, "docs/evidence/goldens/v1")
    selected = selected_case1b_manifest(fixture_root, source_root=SOURCE_ROOT)
    members = case_members(fixture_root, selected)
    canonical = records(retained_answer(fixture_root, members["phase01_expected_forward"]))
    if fault == "missing":
        candidate = canonical[1:]
    elif fault == "extra":
        candidate = (*canonical, replace(canonical[0], name="unselected.extra"))
    else:
        candidate = (*canonical, canonical[0])
    # When: the ONE existing native judge checks exact mandatory role closure.
    with pytest.raises(CanonicalReferenceError, match=r"role closure differs|invalid or repeated"):
        judge_graph_phase(SOURCE_ROOT, fixture_root, selected, "forward", candidate)
    # Then: drift cannot be fitted to a candidate-selected subset or reported as PASS.
    assert candidate != canonical
