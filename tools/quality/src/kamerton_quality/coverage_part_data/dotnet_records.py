"""Authenticate the existing .NET build receipt against retained consumed binaries."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ..coverage_core import coverage_gate
from ..coverage_dotnet import coverage_dotnet_build
from ..coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from ..gate_registry import load_json_object
from . import records

if TYPE_CHECKING:
    from ..coverage_evidence.coverage_raw_reuse import CoveragePart


def validate_dotnet_records(part: CoveragePart, census: Mapping[str, object]) -> None:
    digests = coverage_gate._mapping(census.get("input_digests"), "original coverage inputs")
    build_path = records.record(part, "build")
    build = load_json_object(build_path)
    expected = digests.get("dotnet_consumed_artifacts")
    if not isinstance(expected, list) or not expected:
        raise CoverageArtifactError("original consumed .NET artifact census is absent")
    retained = {name for name in part.records if name.startswith("dotnet_artifact:")}
    if retained:
        observed: list[Mapping[str, object]] = []
        for value in expected:
            row = coverage_gate._mapping(value, "consumed .NET artifact")
            relative = row.get("path")
            if not isinstance(relative, str):
                raise CoverageArtifactError("consumed .NET artifact path is absent")
            coverage_gate._contained_relative(relative)
            key = "dotnet_artifact:" + relative
            path = records.record(part, key)
            retained.discard(key)
            content = path.read_bytes()
            observed.append(
                {
                    "path": relative,
                    "byte_count": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        if retained:
            raise CoverageArtifactError("retained .NET artifact census has an extra member")
    else:
        # The existing current-part API can still authenticate its actual live binaries;
        # a moved/deleted/rewritten producer refuses rather than inventing retained bytes.
        observed = list(
            coverage_dotnet_build.consumed_identities(Path(part.attempt["repository_root"]))
        )
    if observed != expected or coverage_gate.canonical_json_bytes(build) != build_path.read_bytes():
        raise CoverageArtifactError("original .NET build differs from consumed artifact bytes")
    coverage_dotnet_build.validate_receipt(
        build,
        str(digests.get("dotnet_prebuild_input_sha256")),
        observed,
    )
    if coverage_dotnet_build.portable_receipt(build) != digests.get("dotnet_build_receipt"):
        raise CoverageArtifactError("original .NET build receipt differs from its census")
