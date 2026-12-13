"""JAX-owned artifact role admission around shared bounded byte authentication."""

import re
from pathlib import Path

from kamerton_canonical.runner.protocol.protocol_records import read_authenticated_file
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_CONTRACT
from kamerton_python_shared.runner.record_projection import declared_output_reference

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.engine._materialization_capacity import require_host_capacity

from ._artifact_budgets import artifact_budget
from ._ordinary_admission import ORDINARY_BUDGET, OrdinaryAdmission
from ._ordinary_errors import invalid

_COUNT = re.compile(r"[1-9][0-9]*\Z", flags=re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


def _declared_byte_count(
    reference: RequestArtifactReference, configuration: ConfigurationRecord | None
) -> int:
    try:
        budget = (
            artifact_budget(configuration, reference.name)
            if configuration is not None and reference.contract_id == TENSORPACK_CONTRACT
            else ORDINARY_BUDGET
        )
    except ValueError as error:
        raise invalid(str(error)) from error
    maximum = str(budget.maximum_file_byte_count)
    if (
        not reference.path
        or _COUNT.fullmatch(reference.byte_count) is None
        or len(reference.byte_count) > len(maximum)
        or _SHA256.fullmatch(reference.sha256) is None
    ):
        raise invalid("ordinary input declaration is invalid or exceeds its resource budget")
    count = int(reference.byte_count)
    if count > budget.maximum_file_byte_count:
        raise invalid("ordinary input exceeds its implementation resource budget")
    return count


def require_input_capacity(request: ParsedRequest, configuration: ConfigurationRecord) -> None:
    """Check validated per-role declarations and aggregate representability before reading."""
    require_host_capacity(
        sum(_declared_byte_count(reference, configuration) for reference in request.inputs),
        "ordinary input files",
    )


def read_artifact(
    reference: RequestArtifactReference,
    directory: Path,
    expected: tuple[str, str],
    *,
    configuration: ConfigurationRecord | None = None,
) -> bytes:
    """Admit the engine-selected format and byte ceiling before the shared bounded read."""
    if (reference.contract_id, reference.media_type) != expected:
        raise invalid("ordinary input declaration has an unexpected contract or media type")
    count = _declared_byte_count(reference, configuration)
    return read_authenticated_file(directory / reference.path, count, reference.sha256)


def output_reference(request: ParsedRequest, name: str, payload: bytes) -> RequestArtifactReference:
    """Bind one declared output to the exact private payload selected by engine execution."""
    return declared_output_reference(request, name, payload, RequestArtifactReference)


def declared_artifacts(
    request: ParsedRequest, admission: OrdinaryAdmission, payloads: dict[str, bytes]
) -> tuple[dict[Path, bytes], tuple[RequestArtifactReference, ...]]:
    """Map complete engine-owned bytes to declarations without publishing partial state."""
    artifacts = {
        path: payloads[item.name]
        for path, item in zip(admission.destinations, request.expected_outputs, strict=True)
    }
    references = tuple(
        output_reference(request, item.name, payloads[item.name])
        for item in request.expected_outputs
    )
    return artifacts, references
