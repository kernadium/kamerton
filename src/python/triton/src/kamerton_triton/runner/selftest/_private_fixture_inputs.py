"""Retained Triton fixture inputs authenticated by existing representation/admission owners."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import rfc8785
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.artifact_identity import (
    ArtifactReference,
    CaseManifest,
    artifact_reference_from_document,
    decode_case_manifest,
)
from kamerton_canonical.runner.protocol.request_records import (
    RequestArtifactReference,
    RequestedExecution,
    parse_request,
)
from kamerton_canonical.runner.selftest.selftest_projection import authenticated_selftest_template
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.selftest.case_sources import read_selftest_inventory

from kamerton_triton.configuration import AdmittedConfiguration, parse_configuration

from .._ordinary_admission import _require_execution_match, admit_graph_route
from .._ordinary_artifacts import read_authenticated_artifact, require_parameter_plan_budget
from .._ordinary_errors import ForwardRequestError
from .._registered_routes import REGISTERED_EXECUTION_ROUTES
from .._selftest_roster import (
    declared_selftest_roster,
)

type JsonObject = dict[str, Any]


def _read_reference(reference: RequestArtifactReference, root: Path) -> bytes:
    path = root / reference.path
    for component in (path, *path.parents):
        if component == root.parent:
            break
        if component.is_symlink():
            raise ForwardRequestError(
                "io_or_format_error", 4, "private retained input must not traverse a symlink"
            )
    return read_authenticated_artifact(
        reference, root, (reference.contract_id, reference.media_type)
    )


def require_fixture_execution(execution: RequestedExecution) -> None:
    """Use the existing complete registered records, not another route registry."""
    if execution not in REGISTERED_EXECUTION_ROUTES:
        raise ValueError(
            "private fixture execution requires an existing complete python_triton route"
        )


def request_reference(reference: ArtifactReference, name: str) -> RequestArtifactReference:
    return RequestArtifactReference(
        name=name,
        contract_id=reference.contract_id,
        media_type=reference.media_type,
        path=reference.path,
        byte_count=reference.byte_count,
        sha256=reference.sha256,
    )


class PrivateFixtureInputs:
    """Generated input data only; no expected-value generation or public roster publication."""

    def __init__(self, repository_root: Path) -> None:
        self.repository_root = repository_root.absolute()
        payload = read_selftest_inventory(self.repository_root)
        # Expand the complete engine declaration from the already decoded immutable inventory.
        declared_selftest_roster(payload)
        self.inventory: JsonObject = payload.document
        self.fixture_root = self.repository_root / "tests/conformance/selftest-fixtures"
        self.golden_root = answer_directory(
            self.repository_root, self.inventory["retained_suite"]["root"]
        )
        self.references = {
            row["sha256"]: artifact_reference_from_document(row)
            for row in self.inventory["artifacts"]
        }

    def read(self, reference: ArtifactReference) -> bytes:
        root = self.fixture_root if reference.sha256 in self.references else self.golden_root
        selected = request_reference(reference, reference.role)
        return _read_reference(selected, root)

    def document(self, digest: str) -> JsonObject:
        return cast(JsonObject, json.loads(self.read(self.references[digest])))

    def case_references(self, roster_id: str, numeric_mode: str) -> dict[str, ArtifactReference]:
        row = next(
            row
            for row in self.inventory["route_sources"]
            if (row["roster_id"], row["numeric_mode"]) == (roster_id, numeric_mode)
        )
        reference = artifact_reference_from_document(row["manifest"])
        case: CaseManifest = decode_case_manifest(
            self.read(reference),
            expected_byte_count=int(reference.byte_count),
            expected_sha256=reference.sha256,
        )
        return {item.role: item for item in case.artifacts}

    def configuration(
        self,
        reference: ArtifactReference,
        execution: RequestedExecution,
        *,
        initialization: bool = False,
    ) -> AdmittedConfiguration:
        require_fixture_execution(execution)
        document = json.loads(self.read(reference))
        # Retained golden configuration is input data, not an python_triton execution/FP64 profile.
        # Bind the selected existing engine execution before its real closed admission.
        document["execution_configuration"] = asdict(execution)
        if initialization:
            document["workload_configuration"] = None
        request = parse_request(
            rfc8785.dumps(
                {
                    "contract_id": PROTOCOL_CONTRACT,
                    "request_id": "private-python_triton-retained-fixture",
                    "verb": "selftest",
                    "output_directory": "private-selftest-unused",
                    "requested_execution": asdict(execution),
                    "allow_substitution": False,
                    "configuration": document,
                    "inputs": [],
                    "expected_outputs": [],
                }
            )
        )
        if not initialization:
            return admit_graph_route(request, "selftest", loss_required=True)
        payload = request.configuration_json
        configuration = parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        _require_execution_match(request, configuration)
        require_parameter_plan_budget(configuration)
        return configuration

    def template(self, fixture_id: str, numeric_mode: str) -> JsonObject:
        return authenticated_selftest_template(self.inventory, fixture_id, numeric_mode)
