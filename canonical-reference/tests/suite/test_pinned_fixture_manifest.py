"""Current readers reject authored namespace/generation metadata without CAS fixture inputs."""

import hashlib

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import decode_case_manifest
from kamerton_canonical.runner.protocol.protocol_records import decode_selftest_fixture_manifest
from kamerton_canonical.runner.suite.suite_records import decode_suite_manifest
from tests.suite.fixture_rejection_test_support import rejected_fixture_manifest


@pytest.mark.parametrize("kind", ("case", "suite", "inventory"), ids=("case", "suite", "inventory"))
@pytest.mark.parametrize("fault", ("namespace", "generation"), ids=("namespace", "generation"))
def test_should_refuse_unsupported_metadata_when_its_external_byte_identity_authenticates(
    kind: str,
    fault: str,
) -> None:
    # Given: rejected metadata, never a current numerical answer or archived run pointer.
    payload = rejected_fixture_manifest(kind, fault)
    reader = {
        "case": decode_case_manifest,
        "suite": decode_suite_manifest,
        "inventory": decode_selftest_fixture_manifest,
    }[kind]
    message = r"identity.*unsupported" if fault == "namespace" else "generation identity fields"
    # When: the public current reader receives the exact complete-file count and digest.
    # Then: namespace and generation-field rejection branches remain separate.
    with pytest.raises(CanonicalReferenceError, match=message):
        reader(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
