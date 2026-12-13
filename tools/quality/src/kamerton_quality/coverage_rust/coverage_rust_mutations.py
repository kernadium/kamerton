"""Concrete Rust fixtures for the protected COV-001 negative controls."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

from ..coverage_core.coverage_contribution_fixture import evaluate_contribution_fixture
from ..coverage_core.coverage_gate import CoverageError, passes_threshold, write_canonical_json
from ..coverage_core.coverage_native_mutations import (
    GENERIC_MUTATION_IDS,
    llvm_summary,
    tampered_raw_outcome,
    write_duplicate_owner_ownership,
)
from ..coverage_core.coverage_source import CensusFile, CoverageCounts
from ..gate_registry import RegistryError
from . import (
    coverage_rust,
    coverage_rust_environment,
    coverage_rust_input,
    coverage_rust_mutation_runtime,
)

MUTATION_IDS = frozenset(
    {
        "COV001_RUST_BRANCH_DATA_MISSING",
        "COV001_RUST_BRANCH_MISS",
        "COV001_RUST_ENV_PATH_HOST_SUBSTITUTION",
        "COV001_RUST_ENV_SEMANTIC_OVERRIDE_INJECTION",
        "COV001_RUST_MISSING_SOURCE_REPORT",
        "COV001_RUST_NONDETERMINISTIC_PATH",
        "COV001_RUST_POST_BIND_MUTATION",
        "COV001_RUST_STALE_RAW",
        "COV001_RUST_UNBOUND_EXCLUSION",
    }
)


def _expect(operation: Callable[[], object]) -> str:
    try:
        operation()
    except (CoverageError, coverage_rust.RustCoverageError) as error:
        return error.rule_id
    return "NOT_REJECTED"


def _source(relative: str, owner: str = "shared") -> CensusFile:
    content = b"pub fn value() {}\n"
    return CensusFile(relative, len(content), hashlib.sha256(content).hexdigest(), owner)


def _census(*, with_test: bool = False) -> coverage_rust.RustCoverageCensus:
    production = _source("src/rust/contracts/src/lib.rs")
    tests = (_source("src/rust/contracts/tests/integration.rs", "test"),) if with_test else ()
    return coverage_rust.RustCoverageCensus((production,), tests, (production,), ())


def _summary(counts: CoverageCounts) -> Mapping[str, object]:
    return llvm_summary(counts, compute_percent=True)


def _raw_report(
    manifest_path: Path,
    files: Sequence[tuple[str, CoverageCounts]],
    totals: CoverageCounts,
) -> Mapping[str, object]:
    return {
        "cargo_llvm_cov": {
            "manifest_path": manifest_path.resolve(strict=True).as_posix(),
            "version": "fixture",
        },
        "data": [
            {
                "files": [
                    {"filename": filename, "summary": _summary(counts)}
                    for filename, counts in files
                ],
                "totals": _summary(totals),
            }
        ],
        "type": coverage_rust.RUST_LLVM_EXPORT_TYPE,
        "version": coverage_rust.RUST_LLVM_EXPORT_VERSION,
    }


def _valid_raw(directory: Path) -> tuple[Mapping[str, object], coverage_rust.RustCoverageCensus]:
    manifest = directory / "Cargo.toml"
    manifest.write_text("[workspace]\nmembers = []\n", encoding="utf-8")
    census = _census()
    counts = CoverageCounts(1, 1, 1, 1)
    return _raw_report(manifest, (("contracts/src/lib.rs", counts),), counts), census


def _fake_host(directory: Path) -> coverage_rust_environment.RustCargoHost:
    host_root = directory.resolve(strict=True) / "host"
    host_root.mkdir()
    rustup = host_root / "rustup"
    linker = host_root / "cc"
    native_ld = host_root / "native-ld"
    for path in (rustup, linker, native_ld):
        path.write_bytes(b"fixture executable\n")
        path.chmod(0o755)
    proxy = host_root / "cargo"
    proxy.symlink_to(rustup.name)
    protected = directory / "protected-path"
    protected.mkdir()
    ld_entry = protected / "ld"
    ld_entry.symlink_to(native_ld)
    return coverage_rust_environment.RustCargoHost(
        proxy,
        rustup,
        linker,
        native_ld,
        ld_entry,
    )


def _environment_path_substitution(directory: Path) -> str:
    host = _fake_host(directory)
    host.ld_entry.unlink()
    host.ld_entry.symlink_to(host.native_linker)
    return _expect(
        lambda: coverage_rust_environment.require_cargo_process_argv(("cargo", "-V"), host)
    )


def _adapter_mutation(mutation_id: str, directory: Path) -> str:
    raw, census = _valid_raw(directory)
    manifest = directory / "Cargo.toml"
    mutable = cast(dict[str, object], raw)
    if mutation_id == "COV001_RUST_BRANCH_DATA_MISSING":
        data = cast(list[dict[str, object]], mutable["data"])
        files = cast(list[dict[str, object]], data[0]["files"])
        summary = cast(dict[str, object], files[0]["summary"])
        summary.pop("branches")
    elif mutation_id == "COV001_RUST_MISSING_SOURCE_REPORT":
        data = cast(list[dict[str, object]], mutable["data"])
        data[0]["files"] = []
    elif mutation_id == "COV001_RUST_NONDETERMINISTIC_PATH":
        data = cast(list[dict[str, object]], mutable["data"])
        files = cast(list[dict[str, object]], data[0]["files"])
        files[0]["filename"] = "/absolute/lib.rs"
    elif mutation_id == "COV001_RUST_UNBOUND_EXCLUSION":
        test_counts = CoverageCounts(1, 1, 1, 1)
        mutable = cast(
            dict[str, object],
            _raw_report(
                manifest,
                (("contracts/tests/integration.rs", test_counts),),
                test_counts,
            ),
        )
        census = _census(with_test=True)
    else:
        raise CoverageError("COV001_INVALID_INPUT", f"unknown Rust adapter mutation {mutation_id}")
    return _expect(lambda: coverage_rust.parse_llvm_report(mutable, census, manifest))


def _stale_raw(directory: Path) -> str:
    raw_path = directory / coverage_rust.RUST_RAW_PATH
    raw_path.parent.mkdir(parents=True)
    raw_path.write_bytes(b"stale")
    return _expect(lambda: coverage_rust.require_raw_absent(directory))


def _post_bind_mutation(directory: Path) -> str:
    for relative in coverage_rust_input.RUST_INPUT_PATHS:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture input\n")
    for root in coverage_rust.RUST_PRODUCTION_ROOTS:
        (directory / root).mkdir(parents=True, exist_ok=True)
    (directory / "src/rust/contracts/src/lib.rs").write_bytes(b"pub fn fixture() {}\n")
    manifest = directory / coverage_rust.RUST_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_bytes(b'{"files":[],"revision":1}\n')
    ownership = directory / "source-ownership.json"
    ownership_paths = (
        "canonical-reference/src/kamerton_canonical",
        *coverage_rust.RUST_PRODUCTION_ROOTS,
        "tools/quality/src/kamerton_quality",
        "tools/test-harness/src/kamerton_benchmark",
        "tools/test-harness/src/kamerton_smoke",
    )
    write_canonical_json(
        ownership,
        {
            "entries": [{"owner": "shared", "path": path} for path in ownership_paths],
            "ownership_model": "longest_prefix",
            "revision": 1,
        },
    )
    (directory / "canonical-reference-status.json").write_bytes(b"{}")
    request = coverage_rust_input.RustVerificationInput(
        directory,
        directory / coverage_rust.RUST_RAW_PATH,
        ownership,
        (coverage_rust_input.RUST_QUALITY_COMPONENT_ID,),
        (),
        {"rust_coverage_adapter_version": -1},
    )
    return _expect(lambda: coverage_rust_input.load_raw_report(request))


def execute(repository_root: Path, mutation_id: str, directory: Path) -> str:
    """Run one Rust-specific adjacent mutation through its production seam."""

    if mutation_id not in MUTATION_IDS:
        raise CoverageError("COV001_INVALID_INPUT", f"unknown Rust mutation {mutation_id}")
    if mutation_id == "COV001_RUST_BRANCH_MISS":
        return coverage_rust_mutation_runtime.execute_branch_miss(repository_root, directory)
    if mutation_id == "COV001_RUST_ENV_PATH_HOST_SUBSTITUTION":
        return _environment_path_substitution(directory)
    if mutation_id == "COV001_RUST_ENV_SEMANTIC_OVERRIDE_INJECTION":
        return _expect(
            lambda: coverage_rust_environment.reject_caller_overrides(
                {"RUSTFLAGS": "-C target-cpu=native"}
            )
        )
    if mutation_id == "COV001_RUST_POST_BIND_MUTATION":
        return _post_bind_mutation(directory)
    if mutation_id == "COV001_RUST_STALE_RAW":
        return _stale_raw(directory)
    return _adapter_mutation(mutation_id, directory)


def _evaluate_contribution(
    directory: Path,
    files: Sequence[tuple[CensusFile, CoverageCounts]],
    engine_ids: Sequence[str] = (),
) -> Mapping[str, object]:
    report = coverage_rust.RustCoverageReport(
        tuple(coverage_rust.RustFileCoverage(source, counts) for source, counts in files),
        sum((counts for _source_file, counts in files), CoverageCounts(0, 0, 0, 0)),
    )
    return evaluate_contribution_fixture(
        directory,
        lambda: coverage_rust.project_rust_coverage(report, engine_ids, include_in_aggregate=True),
        engine_ids,
    )


def _duplicate_owner(directory: Path) -> str:
    for root in coverage_rust.RUST_PRODUCTION_ROOTS:
        (directory / root).mkdir(parents=True)
    (directory / "src/rust/contracts/src/lib.rs").write_text(
        "pub fn value() {}\n", encoding="utf-8"
    )
    manifest = directory / coverage_rust.RUST_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"files":[],"revision":1}\n', encoding="utf-8")
    ownership = directory / "ownership.json"
    write_duplicate_owner_ownership(ownership, coverage_rust.RUST_PRODUCTION_ROOTS)
    return _expect(lambda: coverage_rust_input.build_census(directory, ownership, ()))


def _tampered_raw(directory: Path) -> str:
    return tampered_raw_outcome(
        directory,
        coverage_rust.RUST_RETAINED_NAME,
        b'{"rust":"expected"}',
        lambda evidence, expected: coverage_rust_input.validate_replay_evidence(
            evidence, None, expected
        ),
    )


def execute_generic(repository_root: Path, mutation_id: str, directory: Path) -> str:
    """Run the concrete Rust half of one language-neutral COV mutation."""

    del repository_root
    if mutation_id not in GENERIC_MUTATION_IDS:
        raise CoverageError("COV001_INVALID_INPUT", f"unknown generic Rust mutation {mutation_id}")
    if mutation_id == "COV001_DUPLICATE_OWNER":
        return _duplicate_owner(directory)
    if mutation_id == "COV001_TAMPERED_RAW":
        return _tampered_raw(directory)
    if mutation_id == "COV001_ROUNDING":
        counts = CoverageCounts(8_998, 9_999, 1, 1)
        return mutation_id if not passes_threshold(counts, 9_000) else "NOT_REJECTED"
    if mutation_id == "COV001_EMPTY_DENOMINATOR":
        source = _source("src/rust/contracts/src/empty.rs")
        return _expect(
            lambda: _evaluate_contribution(directory, ((source, CoverageCounts(0, 0, 0, 0)),))
        )
    shared = _source("src/rust/contracts/src/shared.rs")
    engine = _source("src/rust/educational/src/engine.rs", "engine:fixture")
    result = _evaluate_contribution(
        directory,
        (
            (shared, CoverageCounts(899, 899, 1, 1)),
            (engine, CoverageCounts(78, 99, 1, 1)),
        ),
        ("fixture",),
    )
    engines = cast(list[Mapping[str, object]], result["engines"])
    fired = result["status"] == "failed" and engines[0]["status"] == "failed"
    return mutation_id if fired else "NOT_REJECTED"


def require_decision_denominator(decision: Mapping[str, object]) -> None:
    """Require exact Rust arrays once an active COV revision declares them."""

    controls = decision.get("negative_controls")
    denominator = decision.get("denominator")
    rust_declared = isinstance(denominator, dict) and "rust" in denominator
    control_declared = isinstance(controls, dict) and bool(
        {"rust_required_ids", "rust_generic_fixture_requirements"} & set(controls)
    )
    if not rust_declared and not control_declared:
        return
    if not isinstance(controls, dict):
        raise RegistryError("COV-001 Rust mutation denominator differs")
    specific = controls.get("rust_required_ids")
    generic = controls.get("rust_generic_fixture_requirements")
    if specific != sorted(MUTATION_IDS) or generic != sorted(GENERIC_MUTATION_IDS):
        raise RegistryError("COV-001 Rust mutation denominator differs")


def run_clean_control(repository_root: Path) -> None:
    """Authenticate the real closed environment and execute its locked native no-run probe."""

    coverage_rust_mutation_runtime.run_clean_control(repository_root)


__all__ = [
    "GENERIC_MUTATION_IDS",
    "MUTATION_IDS",
    "execute",
    "execute_generic",
    "require_decision_denominator",
    "run_clean_control",
]
