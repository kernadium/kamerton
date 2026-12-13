"""Real retained-byte authentication at the existing selftest materialization boundary."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import rfc8785

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.content_store import object_path_for_sha256
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.artifact_identity import ArtifactReference, SuiteManifest
from kamerton_canonical.runner.selftest import selftest_common_material as common
from kamerton_canonical.runner.selftest import selftest_generation as generation
from kamerton_canonical.runner.suite.suite_artifact_writer import SuiteObjectWriter
from kamerton_canonical.runner.suite.suite_records import (
    decode_case_manifest,
    decode_suite_manifest,
)
from tests.selftest.selftest_generation_test_support import generation_identity

_ROOT = Path(__file__).resolve().parents[3]
_GOLDENS = Path("docs/evidence/goldens/v1")


def _copy_artifact(destination: Path, reference: ArtifactReference) -> bytes:
    payload = common.authenticated_fixture_bytes(
        answer_directory(_ROOT, _GOLDENS.as_posix()),
        reference.path,
        int(reference.byte_count),
        reference.sha256,
    )
    target = destination / _GOLDENS / reference.path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return payload


@pytest.fixture
def retained_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, SuiteManifest]:
    """The source fixture supplies the locator; real codecs authenticate every target."""
    status = json.loads((_ROOT / "spec/canonical-reference-status.json").read_bytes())
    locator = status["suite_manifest"]
    payload = common.authenticated_fixture_bytes(
        answer_directory(_ROOT, _GOLDENS.as_posix()),
        locator["path"].removeprefix(_GOLDENS.as_posix() + "/"),
        locator["byte_count"],
        locator["sha256"],
    )
    suite = decode_suite_manifest(
        payload, expected_byte_count=locator["byte_count"], expected_sha256=locator["sha256"]
    )
    for source in suite.cases:
        if source.roster_id != "2a":
            continue
        case = decode_case_manifest(
            _copy_artifact(tmp_path, source.manifest),
            expected_byte_count=int(source.manifest.byte_count),
            expected_sha256=source.manifest.sha256,
        )
        for reference in case.artifacts:
            if reference.role in {"configuration", "initialization_record", "initial_parameters"}:
                _copy_artifact(tmp_path, reference)
    for relative in (common.SCALAR_ASSET_PATH, common.STRICT_MATH_PATH):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((_ROOT / relative).read_bytes())
    # The following controls mutate this copied store, not the external original.
    monkeypatch.delenv("KAMERTON_ANSWERS_ROOT", raising=False)
    return tmp_path, suite


def test_should_materialize_the_same_four_rows_when_the_retained_chain_is_authenticated(
    retained_chain: tuple[Path, SuiteManifest],
) -> None:
    # Given: the current source-selected suite and its exact retained common input closure.
    root, suite = retained_chain
    # When: the existing generator's ordinary common-row materializer consumes that chain.
    rows = generation._common_rows(SuiteObjectWriter(generation_identity()), root, suite)
    # Then: the same four required rows remain, with no added or substituted fixture.
    assert [row["fixture_id"] for row in rows] == [
        "dtype_scalar_conversion_kat",
        "initialization_kat",
        "normal_random_numbers_kat",
        "random_permutation_kat",
    ]


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("case-byte", id="changed-case-manifest-byte"),
        pytest.param("scalar-byte", id="changed-scalar-byte"),
        pytest.param("missing-object", id="absent-initial-parameters"),
        pytest.param("old-magic", id="old-magic-initial-parameters"),
    ),
)
def test_should_refuse_substituted_bytes_when_a_retained_chain_target_is_changed(
    retained_chain: tuple[Path, SuiteManifest], fault: str
) -> None:
    # Given: exact current references, with one retained target changed after authentication.
    root, suite = retained_chain
    source = next(case.manifest for case in suite.cases if case.roster_id == "2a")
    case_path = root / _GOLDENS / source.path
    case = decode_case_manifest(
        case_path.read_bytes(),
        expected_byte_count=int(source.byte_count),
        expected_sha256=source.sha256,
    )
    parameters = next(row for row in case.artifacts if row.role == "initial_parameters")
    if fault == "scalar-byte":
        target = root / common.SCALAR_ASSET_PATH
    elif fault == "case-byte":
        target = case_path
    else:
        target = root / _GOLDENS / parameters.path
    if fault == "missing-object":
        target.unlink()
    else:
        payload = target.read_bytes()
        target.write_bytes(
            b"foreign_tpk\0\0\0\0\0" + payload[16:]
            if fault == "old-magic"
            else bytes((payload[0] ^ 1,)) + payload[1:]
        )
    # When: the real identity reader is reached through the normal common-row path.
    # Then: no changed, missing or wrong-magic target becomes an admitted current fixture.
    # The scalar is a declared generator input, not an outer metadata byte pin;
    # this exact first-byte mutation must fail JSON parsing before materialization.
    error = json.JSONDecodeError if fault == "scalar-byte" else CanonicalReferenceError
    reason = (
        "Expecting value"
        if fault == "scalar-byte"
        else r"selftest fixture (identity mismatch|is not)"
    )
    with pytest.raises(error, match=reason):
        generation._common_rows(SuiteObjectWriter(generation_identity()), root, suite)


def test_should_refuse_a_duplicate_role_when_the_owning_manifest_is_reauthenticated(
    retained_chain: tuple[Path, SuiteManifest],
) -> None:
    # Given: a canonical, correctly rehashed hostile manifest with a duplicated parameter role.
    root, suite = retained_chain
    selected = next(case for case in suite.cases if case.roster_id == "2a")
    document = json.loads((root / _GOLDENS / selected.manifest.path).read_bytes())
    duplicate = next(row for row in document["artifacts"] if row["role"] == "initial_parameters")
    document["artifacts"].append(duplicate)
    document["artifacts"].sort(key=lambda row: row["role"])
    payload = rfc8785.dumps(document)
    digest = hashlib.sha256(payload).hexdigest()
    reference = replace(
        selected.manifest,
        path=object_path_for_sha256(digest),
        byte_count=str(len(payload)),
        sha256=digest,
    )
    target = root / _GOLDENS / reference.path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    suite = replace(
        suite,
        cases=tuple(
            replace(case, manifest=reference) if case == selected else case for case in suite.cases
        ),
        outputs=tuple(
            sorted(
                (reference if row == selected.manifest else row for row in suite.outputs),
                key=lambda row: row.path,
            )
        ),
    )
    # When: the existing decoder consumes the authenticated hostile owning manifest.
    # Then: a duplicate role cannot be collapsed by a downstream role dictionary.
    with pytest.raises(CanonicalReferenceError, match=r"case artifact roles must be.*unique"):
        generation._common_rows(SuiteObjectWriter(generation_identity()), root, suite)
