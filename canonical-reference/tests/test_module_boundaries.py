"""Executable checks for the canonical package's public and one-way module boundaries."""

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

import kamerton_canonical
import kamerton_canonical.diagnostics as diagnostics_module
import kamerton_canonical.optimizer as optimizer_facade
from kamerton_canonical.kernels.numeric_trace import (
    ElementaryFunctionTrace,
    NumericTraceRecorder,
)
from tests.dependency_inspection import (
    depends_on,
    inspect_module_dependencies,
    inspect_package_closure,
    module_name_for_path,
    package_concerns,
)

_PACKAGE_ROOT = Path(__file__).parents[1] / "src" / "kamerton_canonical"


def _diagnostics_closure(package_root: Path) -> frozenset[str]:
    units = tuple(sorted((package_root / "diagnostics").rglob("*.py")))
    assert units, "Diagnostics discovery must be nonempty"
    assert package_root / "diagnostics/tolerance.py" in units, "Requires tolerance"
    closure = inspect_package_closure(
        units, package_root=package_root, package_name="kamerton_canonical"
    )
    concerns = {name.split(".")[1] for name in closure if "." in name}
    assert concerns <= {
        "artifact_identity",
        "configuration",
        "data_type",
        "diagnostics",
        "engine",
        "errors",
        "kernels",
        "random_number_generation",
        "tensorpack",
    }, f"Forbidden indirect diagnostics import: {sorted(concerns)}"
    return closure


def _package_dependencies(module_path: Path) -> frozenset[str]:
    return package_concerns(
        inspect_module_dependencies(
            module_path,
            module_name_for_path(
                module_path,
                package_root=_PACKAGE_ROOT,
                package_name="kamerton_canonical",
            ),
        )
    )


# Concerns owning numerical (engine, kernel, optimizer core, diagnostics), evidence, live-state or
# capability implementation. Inside them a contract leaf may execute only the named contract units.
_IMPLEMENTATION_CONCERNS = ("diagnostics", "engine", "kernels", "optimizer", "runner")
_CONTRACT_UNITS_OF_IMPLEMENTATION_CONCERNS = frozenset(
    f"kamerton_canonical.{unit}"
    for unit in (
        "optimizer",
        "optimizer.artifact_ports",
        "optimizer.cohorts",
        "optimizer.ports",
        "optimizer.neuron_reset",
        "optimizer.neuron_reset.neuron_reset_ledger",
        "optimizer.state_persistence",
        "optimizer.state_persistence.state_artifact",
        "runner",
        "runner.protocol",
        "runner.selftest",
        "runner.protocol._manifest_wire",
        "runner.protocol.artifact_identity",
        "runner.protocol.consumed_versions",
        "runner.protocol.initialization_record",
        "runner.protocol.protocol_records",
        "runner.protocol.report_records",
        "runner.protocol.request_records",
        "runner.selftest.selftest_fixture_records",
    )
)
# Top-level contract packages a leaf may execute in full. Any other canonical module, including a
# top-level package added later, fails closed until it is reviewed and named here, as an
# implementation concern, or as a contract unit above.
_ADMITTED_CONTRACT_PACKAGES = frozenset(
    f"kamerton_canonical.{package}"
    for package in (
        "configuration",
        "data_type",  # provisional: pending the open Triton data_type decision (bf16 helpers)
        "errors",
        "random_number_generation",  # the ARCH-001 determinism leaf
        "tensorpack",
    )
)


def _fresh_interpreter_modules(module_name: str) -> frozenset[str]:
    """Import one module in an isolated interpreter and return every module it executed."""

    probe = "\n".join(
        (
            "import json",
            "import sys",
            f"sys.path.insert(0, {_PACKAGE_ROOT.parent.as_posix()!r})",
            f"import {module_name}",
            "print(json.dumps(sorted(sys.modules)))",
        )
    )
    completed = subprocess.run(
        (sys.executable, "-I", "-B", "-c", probe),
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return frozenset(cast(list[str], json.loads(completed.stdout)))


def _unadmitted_modules(loaded: frozenset[str]) -> tuple[str, ...]:
    canonical = (
        name
        for name in loaded
        if name == "kamerton_canonical" or name.startswith("kamerton_canonical.")
    )
    return tuple(
        sorted(
            name
            for name in canonical
            # The inert package root is admitted by its exact name only.
            if name != "kamerton_canonical"
            and name not in _CONTRACT_UNITS_OF_IMPLEMENTATION_CONCERNS
            and not any(
                name == package or name.startswith(f"{package}.")
                for package in _ADMITTED_CONTRACT_PACKAGES
            )
        )
    )


class WhenTrainingInferenceAndCacheImportsAreInspected:
    def should_keep_the_training_dependency_one_way(self) -> None:
        # Given: the modules around the forward/cache/backward boundary
        # When: all statically resolvable package dependencies are inspected
        engine_root = _PACKAGE_ROOT / "engine"
        inference_dependencies = inspect_module_dependencies(
            engine_root / "inference.py",
            "kamerton_canonical.engine.inference",
        )
        training_dependencies = inspect_module_dependencies(
            engine_root / "training.py",
            "kamerton_canonical.engine.training",
        )
        cache_dependencies = inspect_module_dependencies(
            engine_root / "activation_cache.py",
            "kamerton_canonical.engine.activation_cache",
        )

        # Then: both directions consume the cache leaf without introducing a reverse edge
        cache_module = "kamerton_canonical.engine.activation_cache"
        inference_module = "kamerton_canonical.engine.inference"
        training_module = "kamerton_canonical.engine.training"
        assert depends_on(training_dependencies, inference_module)
        assert depends_on(inference_dependencies, cache_module)
        assert depends_on(training_dependencies, cache_module)
        assert not depends_on(inference_dependencies, training_module)
        assert not depends_on(cache_dependencies, inference_module)
        assert not depends_on(cache_dependencies, training_module)


class WhenOptimizerStorageImportsAreInspected:
    def should_keep_the_storage_dependency_one_way(self) -> None:
        # Given: the public arithmetic module and its variant-storage dependency leaf
        # When: all statically resolvable package dependencies are inspected
        optimizer_root = _PACKAGE_ROOT / "optimizer"
        optimizer_dependencies = inspect_module_dependencies(
            optimizer_root / "update" / "core.py",
            "kamerton_canonical.optimizer.update.core",
        )
        storage_dependencies = inspect_module_dependencies(
            optimizer_root / "state_persistence" / "storage.py",
            "kamerton_canonical.optimizer.state_persistence.storage",
        )
        cohort_dependencies = inspect_module_dependencies(
            optimizer_root / "cohorts.py",
            "kamerton_canonical.optimizer.cohorts",
        )

        # Then: arithmetic consumes both leaves while neither leaf imports public dispatch
        assert depends_on(
            optimizer_dependencies, "kamerton_canonical.optimizer.state_persistence.storage"
        )
        assert depends_on(optimizer_dependencies, "kamerton_canonical.optimizer.cohorts")
        assert not depends_on(storage_dependencies, "kamerton_canonical.optimizer.update.core")
        assert not depends_on(cohort_dependencies, "kamerton_canonical.optimizer.update.core")


class WhenTensorPackImportsAreInspected:
    def should_depend_only_on_the_project_error_boundary(self) -> None:
        # Given: TensorPack uses no numerical conversion from the optional data-type edge
        module_paths = tuple(sorted((_PACKAGE_ROOT / "tensorpack").glob("*.py")))

        # When: all statically resolvable package dependencies are inspected
        dependencies = frozenset().union(
            *(_package_dependencies(module_path) for module_path in module_paths)
        )

        # Then: serialization consumes only the inert typed-error support boundary
        assert dependencies - {"tensorpack"} == frozenset({"errors"})


class WhenInitializationAndCanonicalMathImportsAreInspected:
    def should_keep_sampler_math_scale_mapping_and_graph_witnesses_in_their_owners(self) -> None:
        # Given: the split engine, sampler, and canonical-reference math units
        modules = {
            "binary32": _PACKAGE_ROOT / "data_type" / "binary32.py",
            "graph_math": _PACKAGE_ROOT / "runner" / "tolerance_evidence" / "graph_math.py",
            "initialization": _PACKAGE_ROOT / "engine" / "initialization.py",
            "initialization_scale": _PACKAGE_ROOT / "engine" / "initialization_scale.py",
            "strict_normal_math": (
                _PACKAGE_ROOT / "random_number_generation" / "strict_normal_math.py"
            ),
        }

        # When: their statically resolvable package dependencies are inspected
        concerns = {name: _package_dependencies(path) for name, path in modules.items()}
        initialization = inspect_module_dependencies(
            modules["initialization"],
            "kamerton_canonical.engine.initialization",
        )

        # Then: each unit consumes only its declared lower or same-concern owners
        assert concerns == {
            "binary32": frozenset(),
            "graph_math": frozenset({"data_type", "diagnostics", "errors", "kernels"}),
            "initialization": frozenset(
                {"configuration", "data_type", "engine", "random_number_generation"}
            ),
            "initialization_scale": frozenset({"configuration", "engine", "data_type"}),
            "strict_normal_math": frozenset({"random_number_generation", "data_type"}),
        }
        assert not depends_on(
            initialization,
            "kamerton_canonical.random_number_generation.errors._require_unsigned",
        )


class WhenDiagnosticsImportsAreInspected:
    def should_keep_witness_producers_in_the_runner_and_out_of_diagnostics(
        self,
    ) -> None:
        # Given: the entire connected graph-witness producer cluster, not one isolated module.
        names = ("graph_math", "graph_tolerance_routes", "tolerance_asset")
        producer_root = _PACKAGE_ROOT / "runner" / "tolerance_evidence"
        # When: actual owner paths and every production import are inspected.
        inspections = tuple(
            inspect_module_dependencies(
                path,
                module_name_for_path(
                    path, package_root=_PACKAGE_ROOT, package_name="kamerton_canonical"
                ),
            )
            for path in _PACKAGE_ROOT.rglob("*.py")
        )
        # Then: producers live under the runner; nothing imports them from diagnostics.
        assert all((producer_root / f"{name}.py").is_file() for name in names)
        assert all(not (_PACKAGE_ROOT / "diagnostics" / f"{name}.py").exists() for name in names)
        assert all(
            not depends_on(inspection, f"kamerton_canonical.diagnostics.{name}")
            for inspection in inspections
            for name in names
        )

    def should_keep_the_complete_tolerance_cluster_in_one_internal_concern(self) -> None:
        # Given: every recursive implementation unit in the extracted diagnostics concern
        diagnostics_root = _PACKAGE_ROOT / "diagnostics"

        # When: the existing dependency inspector follows imports and package initializers
        closure = _diagnostics_closure(_PACKAGE_ROOT)

        # Then: every discovered unit was inspected, with no direct or indirect forbidden concern
        assert {
            module_name_for_path(
                path, package_root=_PACKAGE_ROOT, package_name="kamerton_canonical"
            )
            for path in diagnostics_root.rglob("*.py")
        } <= closure
        assert tuple(diagnostics_module.__all__) == ()

    @pytest.mark.parametrize(
        "defect",
        (
            pytest.param("empty", id="empty"),
            pytest.param("missing-tolerance", id="missing-tolerance"),
            pytest.param("direct-runner", id="direct-runner"),
            pytest.param("indirect-optimizer", id="indirect-optimizer"),
        ),
    )
    def should_refuse_a_broken_diagnostics_boundary(self, tmp_path: Path, defect: str) -> None:
        # Given: an empty/missing required cluster, or a planted forbidden dependency
        diagnostics = tmp_path / "diagnostics"
        diagnostics.mkdir()
        if defect != "empty":
            (diagnostics / "__init__.py").write_text("")
        if defect in {"direct-runner", "indirect-optimizer"}:
            (diagnostics / "tolerance.py").write_text("")
            nested = diagnostics / "nested"
            nested.mkdir()
            (tmp_path / "runner").mkdir()
            (tmp_path / "runner/__init__.py").write_text("")
            (tmp_path / "optimizer").mkdir()
            (tmp_path / "optimizer/__init__.py").write_text("")
            (tmp_path / "configuration.py").write_text("from . import optimizer\n")
            target = "runner" if defect == "direct-runner" else "configuration"
            (nested / "extra.py").write_text(f"from kamerton_canonical import {target}\n")

        # When: the real discovery and existing dependency inspector traverse the fixture
        # Then: each defect fails, including an indirect import in a recursively found new unit
        with pytest.raises(
            AssertionError,
            match=r"Diagnostics discovery|Requires tolerance|Forbidden indirect diagnostics import",
        ):
            _diagnostics_closure(tmp_path)

    def should_keep_diagnostics_modules_out_of_the_package_root(self) -> None:
        # Given: the complete production tree and the diagnostics package modules.
        production_modules = tuple(_PACKAGE_ROOT.rglob("*.py"))
        module_names = (
            "adversarial_certificate",
            "elementary_envelope",
            "elementary_envelope_codec",
            "graph_tolerance_routes",
            "norm2",
            "tolerance",
            "tolerance_asset",
            "tolerance_asset_codec",
            "tolerance_asset_codec_records",
            "tolerance_asset_validation",
            "tolerance_comparison",
            "tolerance_contract",
            "tolerance_resolution",
            "tolerance_trace",
        )

        # When: the package root and production imports are inspected.
        root_modules = tuple(f"kamerton_canonical.{module_name}" for module_name in module_names)

        # Then: the root neither exposes these modules nor serves as their import path.
        assert all(not (_PACKAGE_ROOT / f"{name}.py").exists() for name in module_names)
        assert all(
            not depends_on(_package_inspection, root_module)
            for module in production_modules
            for _package_inspection in (
                inspect_module_dependencies(
                    module,
                    module_name_for_path(
                        module,
                        package_root=_PACKAGE_ROOT,
                        package_name="kamerton_canonical",
                    ),
                ),
            )
            for root_module in root_modules
        )


class WhenThePublicPackageIsImported:
    def should_keep_the_package_root_and_optimizer_facade_inert(self) -> None:
        # Given: every public name is owned and exported by its concern module
        expected_names: tuple[str, ...] = ()

        # When: the root and optimizer facades' explicitly declared names are observed
        exported_names = (tuple(kamerton_canonical.__all__), tuple(optimizer_facade.__all__))

        # Then: neither facade re-exports implementation that a narrow leaf import would execute
        assert exported_names == (expected_names, expected_names)

    @pytest.mark.parametrize(
        "leaf",
        (
            pytest.param("configuration", id="configuration"),
            pytest.param("runner.protocol.protocol_records", id="runner-protocol-records"),
            pytest.param(
                "runner.selftest.selftest_fixture_records", id="runner-selftest-fixture-records"
            ),
            pytest.param("runner.protocol.request_records", id="runner-request-records"),
            pytest.param("runner.protocol.report_records", id="runner-report-records"),
            pytest.param(
                "runner.protocol.initialization_record", id="runner-initialization-record"
            ),
            pytest.param("runner.protocol.artifact_identity", id="runner-artifact-identity"),
            pytest.param(
                "optimizer.state_persistence.state_artifact", id="optimizer-state-records"
            ),
            pytest.param(
                "optimizer.neuron_reset.neuron_reset_ledger", id="optimizer-ledger-records"
            ),
            pytest.param("optimizer.cohorts", id="optimizer-cohort-records"),
            pytest.param("random_number_generation", id="prng-leaf"),
            pytest.param("tensorpack", id="tensorpack"),
        ),
    )
    def should_execute_no_implementation_when_one_contract_leaf_is_imported_fresh(
        self, leaf: str
    ) -> None:
        # Given: one narrow contract leaf whose parent packages execute before it
        module_name = f"kamerton_canonical.{leaf}"

        # When: only that leaf is imported in a fresh isolated interpreter
        loaded = _fresh_interpreter_modules(module_name)

        # Then: it loaded without any engine, kernel, optimizer-core, evidence, live-state or
        # capability module; only admitted contract packages and named contract units may execute
        assert module_name in loaded
        assert _unadmitted_modules(loaded) == ()

    def should_classify_every_top_level_canonical_entry(self) -> None:
        # Given: every importable top-level package or module under the canonical package root
        observed = frozenset(
            path.name if path.is_dir() else path.stem
            for path in _PACKAGE_ROOT.iterdir()
            if (path.is_dir() and path.name != "__pycache__")
            or (path.suffix == ".py" and path.name != "__init__.py")
        )

        # When: the reviewed admitted packages and implementation concerns are combined
        classified = frozenset(_IMPLEMENTATION_CONCERNS) | frozenset(
            package.removeprefix("kamerton_canonical.") for package in _ADMITTED_CONTRACT_PACKAGES
        )

        # Then: a new top-level package fails here until reviewed, even before a leaf imports it
        assert observed == classified


class WhenTheNumericTraceRecorderReceivesAForeignTrace:
    def should_refuse_at_the_exact_internal_boundary(self) -> None:
        # Given: a lookalike value outside the elementary-function trace record type
        recorder = NumericTraceRecorder()

        # When: the recorder is asked to retain it
        # Then: exact internal evidence typing rejects the foreign value
        with pytest.raises(TypeError, match="exact ElementaryFunctionTrace"):
            recorder.record_elementary_function(cast(ElementaryFunctionTrace, object()))
