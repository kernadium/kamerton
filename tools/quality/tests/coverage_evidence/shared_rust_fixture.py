"""Authored native shared-component inputs for the existing retention transport tests."""

from collections.abc import Mapping
from pathlib import Path

from kamerton_quality.coverage_core import coverage_source
from kamerton_quality.coverage_core.coverage_gate import canonical_json_bytes
from kamerton_quality.coverage_evidence import coverage_evidence
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_input


def shared_rust_retention_fixture(
    tmp_path: Path,
    input_sha256: str,
    command: Mapping[str, object],
) -> tuple[
    coverage_evidence.RetentionRequest,
    coverage_source.CensusFile,
    coverage_source.CoverageCounts,
    coverage_rust.RustCoverageReport,
]:
    rust_input = coverage_rust_input.RustVerificationInput(
        tmp_path,
        tmp_path / coverage_rust.RUST_RAW_PATH,
        tmp_path / "spec/source-ownership.json",
        (coverage_rust_input.RUST_QUALITY_COMPONENT_ID,),
        (),
        {},
    )
    request = coverage_evidence.RetentionRequest(
        tmp_path,
        tmp_path / "raw.json",
        tmp_path / "build/coverage/results",
        input_sha256,
        {},
        (),
        (),
        tmp_path / "check.json",
        tmp_path / "mutation.json",
        tmp_path / "execution.json",
        commands=(command,),
        rust_input=rust_input,
    )
    source = coverage_source.CensusFile("src/rust/contracts/src/lib.rs", 1, "b" * 64, "shared")
    counts = coverage_source.CoverageCounts(9, 10, 1, 2)
    rust_report = coverage_rust.RustCoverageReport(
        (coverage_rust.RustFileCoverage(source, counts),), counts
    )
    manifest = tmp_path / "src/rust/contracts/Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('[package]\nname="kamerton-contracts"\nversion="0.1.0"\n')
    # This authored fixture floor is not a measured minimum for the repository crate.
    registry = tmp_path / "spec/quality-gates.json"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_bytes(
        canonical_json_bytes(
            {"shared_component_minimums": {"rust_shared:kamerton-contracts": 8000}}
        )
    )
    return request, source, counts, rust_report
