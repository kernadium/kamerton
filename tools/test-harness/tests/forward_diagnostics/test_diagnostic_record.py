"""A diagnostic record is not a publishable result, even for a completed point."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.forward_diagnostics.diagnostic import collect_forward_diagnostic
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    validate_public_document,
)
from kamerton_benchmark.publication.assessment import assess_result_bundle
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient


def test_should_refuse_publication_when_a_completed_forward_is_only_a_diagnostic(
    tmp_path: Path,
) -> None:
    # Given: a real collector record and the schema readers use for the CLI.
    root = Path(__file__).resolve().parents[4]
    record = collect_forward_diagnostic(
        Mock(spec_set=OrdinarySessionClient), seconds=10, declared_work_limit=1
    )
    envelope: JsonObject = {
        "command": "diagnose-forward",
        "data": record,
        "errors": [],
        "schema": COMMAND_SCHEMA,
        "status": "success",
    }
    validate_public_document(root, "command-envelope.schema.json", envelope)
    (tmp_path / "diagnostic.json").write_bytes(canonical_json_bytes(envelope))

    # When: the normal publisher assesses this diagnostic directory, it refuses.
    with pytest.raises(BenchmarkError):
        assess_result_bundle(tmp_path, root)

    # Then: a caller cannot turn the diagnostic into a publishable CLI record by changing its flag.
    record["publication_eligible"] = True
    with pytest.raises(BenchmarkError):
        validate_public_document(root, "command-envelope.schema.json", envelope)
