"""Single conservative consumed-owner map shared by selection and source tooling."""

from __future__ import annotations

import hashlib
import importlib
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

HARDWARE_LIMITS_COMPONENT_ID = "hardware_limits_native"
HARDWARE_LIMITS_ROOT = "tools/test-harness/probes/hardware_limits"
GENERATED_OUTPUT_PATTERNS = (
    "build/**",
    ".venv",
    ".venv/**",
    ".mypy_cache/**",
    ".ruff_cache/**",
    "canonical-reference/.ruff_cache/**",
    "src/python/*/.ruff_cache/**",
    "**/__pycache__/**",
    "**/.pytest_cache/**",
    "src/dotnet/**/bin/**",
    "src/dotnet/**/obj/**",
)

ANSWER_SOURCE_PATHS = (
    "spec/canonical-reference-status.json",
    "spec/assets/tolerance/calibration.json",
    "tests/conformance/selftest-fixtures/manifest.json",
)
_ANSWER_PATH = re.compile(
    r"docs/evidence/goldens/(?:v1|tolerance-calibration)/objects/sha256/"
    r"(?P<shard>[0-9a-f]{2})/(?P<digest>[0-9a-f]{64})\Z"
)


class SourceInputError(ValueError):
    """An input identity cannot be established from authenticated source and data."""


def is_answer_input(path: str) -> bool:
    """Only current CAS data can use external custody; never source or arbitrary ignored files."""
    matched = _ANSWER_PATH.fullmatch(path)
    return matched is not None and matched["shard"] == matched["digest"][:2]


class _AnswerIdentity(Protocol):
    path: str
    byte_count: int
    sha256: str


@dataclass(frozen=True, slots=True)
class AnswerInput:
    """A current source-declared data member at its actual selected physical location."""

    physical_path: Path
    byte_count: int
    sha256: str

    def read_bytes(self) -> bytes:
        """Reauthenticate the actual data on every use; no directory name supplies evidence."""
        path = self.physical_path
        try:
            if path.resolve(strict=True) != path or not path.is_file():
                raise SourceInputError("answer input is not a regular file without symlinks")
            if path.stat().st_size != self.byte_count:
                raise SourceInputError("answer input differs from its source-owned byte count")
            payload = path.read_bytes()
        except OSError as error:
            raise SourceInputError("answer input is unavailable") from error
        if len(payload) != self.byte_count or hashlib.sha256(payload).hexdigest() != self.sha256:
            raise SourceInputError("answer input differs from its source-owned current identity")
        return payload


def current_answer_inputs(
    root: Path, read_source: Callable[[str], bytes]
) -> dict[str, AnswerInput]:
    """Bind external DATA to current source-owned schemas, not a generic untracked exemption.

    The supplied source reader retains its commit/worktree authentication. Only actual
    answer reads relocate. Lazy loading keeps unrelated source-only queries backend-free.
    """
    store = importlib.import_module("kamerton_canonical.runner.current_answers.placement")
    records = importlib.import_module("kamerton_canonical.runner.current_answers.inventory")
    select = cast(
        Callable[[Callable[[str], bytes]], Sequence[_AnswerIdentity]],
        records.current_answer_objects,
    )
    directory = cast(Callable[[Path, str], Path], store.answer_directory)

    def read(path: str) -> bytes:
        if is_answer_input(path):
            logical_root, relative = path.split("/objects/", 1)
            physical = directory(root, logical_root) / ("objects/" + relative)
            if physical.resolve(strict=True) != physical or not physical.is_file():
                raise SourceInputError("answer selector data traverses a symlink or is not regular")
            return physical.read_bytes()
        if path not in ANSWER_SOURCE_PATHS:
            raise ValueError("answer selector requested an undeclared source input")
        return read_source(path)

    physical_root = Path(os.environ.get("KAMERTON_ANSWERS_ROOT", str(root)))
    return {
        identity.path: AnswerInput(
            physical_root / identity.path, identity.byte_count, identity.sha256
        )
        for identity in select(read)
    }


def materialize_answer_inputs(
    root: Path,
    paths: Sequence[str],
    read_source: Callable[[str], bytes],
    record_blob: Callable[[bytes], bytes],
    retained_entries: Mapping[str, tuple[bytes, bytes]] | None = None,
) -> dict[str, tuple[bytes, bytes]]:
    """Record authenticated external data in the existing runtime input tree, never Git history.

    All three source-owned selectors must be explicitly consumed. Neither arbitrary
    ignored files nor a merely hash-shaped filename can enter through this data route.
    """
    if not set(ANSWER_SOURCE_PATHS).issubset(paths):
        return {}
    requested = [path for path in paths if is_answer_input(path)]
    if not requested:
        return {}
    if retained_entries is not None and all(path in retained_entries for path in requested):
        return {}
    try:
        catalog = current_answer_inputs(root, read_source)
    except (ValueError, OSError) as error:
        raise SourceInputError(str(error)) from error
    selected = {}
    for path in requested:
        if path not in catalog:
            raise SourceInputError("consumed answer is outside the current source-owned closure")
        answer = catalog[path]
        payload = answer.read_bytes()
        mode = b"100755" if answer.physical_path.stat().st_mode & 0o111 else b"100644"
        selected[path] = (mode, record_blob(payload))
    return selected


class InputComponent(Protocol):
    @property
    def component_id(self) -> str: ...

    @property
    def path(self) -> Path: ...


_CONSUMERS = {
    "src/dotnet/": ("dotnet_educational", "dotnet_optimized", "quality_tools", "smoke_harness"),
    "src/rust/": (
        "rust_educational",
        "rust_burn",
        "rust_cubecl",
        "rust_optimized",
        "quality_tools",
        "smoke_harness",
    ),
    "src/cpp/": ("cpp_hip", "cpp_kokkos", "quality_tools", "smoke_harness"),
    "src/python/": ("python_triton", "quality_tools", "smoke_harness"),
    "src/julia/": ("julia", "quality_tools", "smoke_harness"),
    # The UI is a separate protocol client; no engine consumes its implementation.
    "tools/benchmark-tui/": ("benchmark_tui", "quality_tools"),
}
_QUALITY_SOURCE = "tools/quality/src/kamerton_quality/"
DOCS_SITE_SUBTREES: tuple[str, ...] = (
    "tools/docs-site/",
    _QUALITY_SOURCE + "docs_site/",
    "tools/quality/tests/docs_site/",
)


@dataclass(frozen=True, slots=True)
class DocsSiteCrossReader:
    """One non-docs file that reads or imports a docs-owned file at runtime or in tests."""

    reader_path: str
    docs_path: str
    consumer_component: str


_HARNESS_TESTS = "tools/test-harness/tests/"
_DOCS_RESULTS = _QUALITY_SOURCE + "docs_site/results/"
_DOCS_RESULTS_READER = (
    _QUALITY_SOURCE + "docs_site/render.py",
    *(
        _DOCS_RESULTS + leaf
        for leaf in (
            "__init__.py",
            "ceiling_formatting.py",
            "escalations.py",
            "formatting.py",
            "git_source.py",
            "hardware_binding.py",
            "limitations.py",
            "models.py",
            "reader.py",
            "reproduction.py",
            "run_duration_console.py",
            "run_duration_summaries.py",
            "run_durations.py",
        )
    ),
)
_DOCS_RESULTS_HW = (_DOCS_RESULTS + "hardware_binding.py",)
_DOCS_CROSS_READER_SPECS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        _HARNESS_TESTS + "benchmark_campaign/test_campaign_defects_and_commit_controls.py",
        _DOCS_RESULTS_HW,
        "smoke_harness",
    ),
    (
        _HARNESS_TESTS + "benchmark_campaign/test_campaign_duration_and_bundle_controls.py",
        _DOCS_RESULTS_READER,
        "smoke_harness",
    ),
    (
        _HARNESS_TESTS + "benchmark_campaign/test_campaign_reader_and_secrets_e2e.py",
        _DOCS_RESULTS_READER,
        "smoke_harness",
    ),
    (
        _HARNESS_TESTS + "train_session/test_benchmark_method_end_to_end.py",
        _DOCS_RESULTS_READER,
        "smoke_harness",
    ),
    (
        _HARNESS_TESTS + "learning/test_learning_generation.py",
        ("tools/docs-site/content/learning.md",),
        "smoke_harness",
    ),
    (
        _HARNESS_TESTS + "publication/test_public_result.py",
        ("tools/docs-site/data/engine-lineage.json",),
        "smoke_harness",
    ),
    (
        "tools/quality/tests/shell_execution/test_recipe_semantics.py",
        (_QUALITY_SOURCE + "docs_site/explorations.py",),
        "quality_tools",
    ),
    (
        _QUALITY_SOURCE + "bootstrap.py",
        (_QUALITY_SOURCE + "docs_site/node_tools.py",),
        "quality_tools",
    ),
    (
        "tools/quality/tests/shared_tools/test_bootstrap.py",
        (_QUALITY_SOURCE + "docs_site/node_tools.py",),
        "quality_tools",
    ),
)
# Single cross-reader exception table shared by input_consumers() and changed_shared(), and
# enforced repo-wide by tools/quality/tests/source_ownership/test_docs_site_reference_census.py.
DOCS_SITE_CROSS_READERS: tuple[DocsSiteCrossReader, ...] = tuple(
    DocsSiteCrossReader(reader_path, docs_path, consumer_component)
    for reader_path, docs_paths, consumer_component in _DOCS_CROSS_READER_SPECS
    for docs_path in docs_paths
)
# The native Rust builder imports these modules through its real environment/registry
# dependencies. Compiler receipts retain them; changing them invalidates Rust results,
# even though other verification-only leaves below remain quality-owned.
_RUST_BUILDER_INPUTS = frozenset(
    _QUALITY_SOURCE + leaf
    for leaf in (
        "coverage_core/coverage_artifacts.py",
        "coverage_execution/coverage_command_policy.py",
        "coverage_dotnet/coverage_dotnet.py",
        "coverage_dotnet/coverage_dotnet_build.py",
        "coverage_dotnet/coverage_dotnet_build_inputs.py",
        "coverage_dotnet/coverage_dotnet_model.py",
        "coverage_core/coverage_gate.py",
        "coverage_core/coverage_source.py",
        "gate_execution.py",
    )
)
# The configured formatter builds this one crate after resolving its workspace manifests.
_MOJO_FORMATTER_INPUTS = frozenset(
    {
        "src/rust/.cargo/config.toml",
        "src/rust/Cargo.lock",
        "src/rust/Cargo.toml",
        "src/rust/burn/Cargo.toml",
        "src/rust/configuration/Cargo.toml",
        "src/rust/contracts/Cargo.toml",
        "src/rust/cryptography/Cargo.toml",
        "src/rust/cubecl/Cargo.toml",
        "src/rust/determinism/Cargo.toml",
        "src/rust/device_support/Cargo.toml",
        "src/rust/diagnostics/Cargo.toml",
        "src/rust/dtypes/Cargo.toml",
        "src/rust/educational/Cargo.toml",
        "src/rust/host_optimizer/Cargo.toml",
        "src/rust/host_parameters/Cargo.toml",
        "src/rust/host_runner/Cargo.toml",
        "src/rust/native_inputs/Cargo.toml",
        "src/rust/optimized/Cargo.toml",
        "src/rust/runner_support/Cargo.toml",
        "src/rust/rust-toolchain.toml",
        "src/rust/ryu-js-ffi/Cargo.toml",
        "src/rust/ryu-js-ffi/src/lib.rs",
        "src/rust/tensorpack/Cargo.toml",
    }
)
_VERIFICATION_LEAVES = frozenset(
    {
        "architecture_edges/architecture_edges_rust_units.py",
        "architecture_edges/architecture_edges_rust_manifest.py",
        "architecture_edges/architecture_edges_units.py",
        "architecture_edges/architecture_edges_numeric_owners.py",
        "checker_controls/checker_controls.py",
        "checker_controls/checker_dotnet_fixtures.py",
        "coverage_core/coverage_artifacts.py",
        "coverage_execution/coverage_command_policy.py",
        "coverage_dotnet/coverage_dotnet.py",
        "coverage_dotnet/coverage_dotnet_model.py",
        "coverage_dotnet/coverage_dotnet_build.py",
        "coverage_dotnet/coverage_dotnet_build_inputs.py",
        "coverage_core/coverage_gate.py",
        "provenance_current_benchmark_paths.py",
        "provenance_current_quality_paths.py",
        "development/development_selection.py",
        "coverage_evidence/coverage_retention_results.py",
        "coverage_execution/coverage_execution_parallel.py",
        "coverage_evidence/coverage_evidence.py",
        "coverage_core/coverage_source.py",
        "coverage_evidence/coverage_part_replay.py",
        "coverage_execution/coverage_execution_dependencies.py",
        "gate_execution.py",
        "coverage_execution/coverage_execution.py",
    }
)


def cpp_consumers(path: str) -> frozenset[str] | None:
    """Known native diagnostic readers; coverage settings are verification-tool inputs."""
    if path == "spec/coverage/cpp-nonreportable-files.json":
        return frozenset({"quality_tools"})
    if path.startswith("tools/test-harness/probes/hardware_limits/rocm/"):
        return frozenset({"hardware_limits_native", "quality_tools", "smoke_harness"})
    return None


_RULE_INPUTS = frozenset(
    {
        "spec/checker-registry.json",
        ".coveragerc",
        "spec/decisions/COV-001.json",
        "spec/coverage/python.coveragerc",
        "spec/coverage/rust-nonreportable-files.json",
        "spec/coverage/julia-nonreportable-files.json",
        "spec/coverage/dotnet-nonreportable-files.json",
        "spec/coverage/cpp-nonreportable-files.json",
    }
)


def docs_site_consumers(path: str, *, instrumented: bool = False) -> frozenset[str] | None:
    """Docs subtrees stay isolated from engines; real cross-reads and coverage stay fail-closed."""
    if not any(
        path == prefix.rstrip("/") or path.startswith(prefix) for prefix in DOCS_SITE_SUBTREES
    ):
        return None
    owners = {"docs_site"}
    owners.update(
        entry.consumer_component for entry in DOCS_SITE_CROSS_READERS if entry.docs_path == path
    )
    if instrumented:
        # quality_tools coverage executes tests/docs_site/test_build.py against the real docs.
        owners.add("quality_tools")
    return frozenset(owners)


def _shared_code_consumers(
    path: str, components: Sequence[InputComponent], all_components: frozenset[str]
) -> frozenset[str] | None:
    # Loaded lazily so importing kamerton_smoke.source_inputs keeps its exact five-module seam.
    shared_map = importlib.import_module("kamerton_smoke.shared_code_map")
    rule = shared_map.shared_code_rule(path)
    if rule is None:
        return None
    family_prefix = f"src/{rule.family}/"
    family_owners = frozenset(
        component.component_id
        for component in components
        if (component.path.as_posix().rstrip("/") + "/").startswith(family_prefix)
    )
    family_targets = (
        frozenset(rule.consumers) - frozenset(shared_map.TOOLING_CONSUMERS)
    ) | family_owners
    if not (family_targets & all_components):
        # Fail closed when a partial roster omits the rule's target family.
        return all_components
    return (frozenset(rule.consumers) | family_owners) & all_components


def input_consumers(
    path: str, components: Sequence[InputComponent], *, instrumented: bool = False
) -> frozenset[str]:
    # Unknown, canonical and shared inputs remain conservatively global.
    all_components = frozenset(component.component_id for component in components)
    docs_owners = docs_site_consumers(path, instrumented=instrumented)
    if docs_owners is not None and "docs_site" in all_components:
        return docs_owners & all_components
    if (
        path.startswith("src/mojo/tests/max_gpu/compiled/")
        or path == "tools/quality/tests/source_organization/test_mojo_source_inputs.py"
    ):
        mojo_owners = {"mojo", "quality_tools", "smoke_harness"}
        if path.startswith("src/"):
            mojo_owners.add("canonical_reference")
        return frozenset(mojo_owners) & all_components
    if instrumented and (
        path in _RULE_INPUTS
        or path.startswith(("spec/coverage/", "tools/quality/src/", "tools/test-harness/src/"))
    ):
        # These are actual collector/configuration/validator inputs. The
        # instrumented route must not borrow measurements made under different code
        # or child policy. Preserve the ordinary-baseline map below unchanged.
        return all_components
    shared_owners = _shared_code_consumers(path, components, all_components)
    if shared_owners is not None:
        return shared_owners
    ordinary = _ordinary_input_consumers(path, components)
    shared_map = importlib.import_module("kamerton_smoke.shared_code_map")
    extra = shared_map.cross_family_source_consumers(path)
    if path.startswith("src/"):
        extra = extra | frozenset(shared_map.SHARED_SOURCE_CONSUMERS)
    if extra:
        ordinary = ordinary | (extra & all_components)
    if path.startswith("tools/quality/src/"):
        # Python producers conservatively consume this complete source root.
        # Keep its existing native/verifier consumers as well as those producers.
        python_owners = frozenset(
            component.component_id
            for component in components
            if component.path.parts[:2] == ("src", "python")
        )
        return ordinary | python_owners
    return ordinary


def _ordinary_input_consumers(path: str, components: Sequence[InputComponent]) -> frozenset[str]:
    all_components = frozenset(component.component_id for component in components)
    shared = (
        frozenset({"mojo", *_CONSUMERS["src/rust/"]})
        if path in _MOJO_FORMATTER_INPUTS
        else cpp_consumers(path)
    )
    if shared is not None:
        return shared & all_components
    if path == "tools/test-harness/tests/benchmark_registered_runtime_support.py":
        return frozenset({"smoke_harness", "quality_tools"}) & all_components
    if path in _RUST_BUILDER_INPUTS or path in {
        _QUALITY_SOURCE + "coverage_rust/coverage_rust_environment.py",
        _QUALITY_SOURCE + "coverage_evidence/coverage_raw_reuse.py",
        _QUALITY_SOURCE + "coverage_evidence/coverage_raw_bindings.py",
        _QUALITY_SOURCE + "coverage_evidence/coverage_parts_annex.py",
        _QUALITY_SOURCE + "authority_stamps.py",
    }:
        return frozenset(_CONSUMERS["src/rust/"]) & all_components
    if (
        path in _RULE_INPUTS
        or path.startswith("tools/quality/tests/")
        or (
            path.startswith(_QUALITY_SOURCE)
            and path.removeprefix(_QUALITY_SOURCE) in _VERIFICATION_LEAVES
        )
    ):
        return frozenset({"quality_tools"}) & all_components
    for prefix, consumers in _CONSUMERS.items():
        if path.startswith(prefix):
            # A family change reaches every registered family owner, including new engines.
            family_owners = frozenset(
                component.component_id
                for component in components
                if (component.path.as_posix().rstrip("/") + "/").startswith(prefix)
            )
            return (frozenset(consumers) | family_owners) & all_components
    owners = frozenset(
        component.component_id
        for component in components
        if path.startswith(component.path.as_posix().rstrip("/") + "/")
    )
    return (owners or all_components) if path.startswith("src/") else all_components


def mojo_has_standalone_cpu_gates(quality_registry: Mapping[str, object]) -> bool:
    """Return whether the bound tree's quality registry declares Mojo standalone CPU gates."""
    raw_components = quality_registry.get("components")
    if not isinstance(raw_components, list):
        raise ValueError("quality registry components list is missing")
    mojo_rows = [
        row
        for row in raw_components
        if isinstance(row, Mapping) and row.get("component_id") == "mojo"
    ]
    if len(mojo_rows) != 1:
        raise ValueError("quality registry must declare exactly one mojo component")
    development = mojo_rows[0].get("development")
    if not isinstance(development, Mapping):
        raise ValueError("mojo component development declaration is missing or malformed")
    if "standalone_cpu_gates" not in development:
        return False
    standalone = development["standalone_cpu_gates"]
    if not isinstance(standalone, Mapping) or not standalone:
        raise ValueError("mojo standalone_cpu_gates declaration is empty or malformed")
    return True
