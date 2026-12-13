"""Given/When/Then proof that python_triton imports only designated canonical contract closures.

The firewall tables and fresh-interpreter instruments live in ``canonical_closure_test_support``;
call-level proofs that executed python_triton routes enter no canonical implementation are in
``test_canonical_call_closure``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.architecture.canonical_closure_test_support import (
    ADMITTED_CANONICAL_CLOSURE,
    CANONICAL,
    CANONICAL_SOURCE_ROOT,
    DECLARED_DATA_TYPE_TAIL,
    DESIGNATED_CANONICAL_CLOSURE,
    DESIGNATED_CANONICAL_SYMBOLS,
    DESIGNATED_JUDGE_CLOSURE,
    ENGINE,
    FAMILY,
    FAMILY_RNG_ARITHMETIC_MODULES,
    FAMILY_RNG_CANONICAL_SYMBOLS,
    FORBIDDEN_CANONICAL_MODULES,
    NUMERICAL,
    PROCESS_ENTRY,
    REPOSITORY_ROOT,
    canonical_module_inventory,
    canonical_violations,
    closure_violations,
    engine_production_modules,
    family_production_modules,
    fresh_modules,
    module_source,
    project_modules,
    undesignated_imports,
)
from tests.architecture.canonical_family_test_support import (
    family_ownership_findings,
    triton_family_consumer_modules,
)
from tests.architecture.canonical_string_census_test_support import forbidden_module_strings


class WhenTheCanonicalFirewallTablesAreInspected:
    def should_keep_current_permissions_disjoint_when_the_layout_is_read(self) -> None:
        # Given: every canonical module that currently exists on disk
        inventory = canonical_module_inventory()

        # When: the forbidden, closure, tail and symbol designations are compared with it
        forbidden = frozenset(FORBIDDEN_CANONICAL_MODULES)
        stale = sorted(
            (ADMITTED_CANONICAL_CLOSURE | DESIGNATED_CANONICAL_SYMBOLS.keys()) - inventory
        )
        overlap = sorted(forbidden & ADMITTED_CANONICAL_CLOSURE)
        tail_designated = sorted(DECLARED_DATA_TYPE_TAIL & DESIGNATED_CANONICAL_CLOSURE)
        outside = sorted(
            set(DESIGNATED_CANONICAL_SYMBOLS)
            - (DESIGNATED_CANONICAL_CLOSURE | DESIGNATED_JUDGE_CLOSURE)
            - {f"{CANONICAL}.data_type.errors"}
        )

        # Then: no renamed module silently escapes and no module is both admitted and forbidden
        assert stale == []
        assert overlap == []
        assert tail_designated == []
        assert outside == []
        # The explicitly designated exception class is not a dtype-producing function.
        assert DESIGNATED_CANONICAL_SYMBOLS[f"{CANONICAL}.data_type.errors"] == {"DataTypeError"}
        assert all(DESIGNATED_CANONICAL_SYMBOLS.values())

    def should_execute_no_forbidden_or_undesignated_canonical_module(self) -> None:
        # Given: the ARCH-001 designated symbol tables, not a second hand-maintained roster
        modules = sorted(
            {CANONICAL, f"{CANONICAL}.random_number_generation"}
            | DESIGNATED_CANONICAL_SYMBOLS.keys()
            | FAMILY_RNG_CANONICAL_SYMBOLS.keys()
        )

        # When: every designated leaf import executes in its own fresh interpreter
        observations = []
        for module in modules:
            if module == CANONICAL or module in FAMILY_RNG_CANONICAL_SYMBOLS:
                statement = f"from {FAMILY} import random_number_generation"
            else:
                symbols = DESIGNATED_CANONICAL_SYMBOLS[module]
                statement = f"from {module} import {', '.join(sorted(symbols))}"
            loaded = project_modules(statement)
            observations.append((module, loaded, canonical_violations(loaded)))

        # Then: every selected leaf loaded, with module-local errors naming ARCH-001
        assert observations
        for module, loaded, (forbidden, undesignated) in observations:
            assert module in loaded, f"ARCH-001 designated leaf not loaded: {module}"
            assert forbidden == (), f"ARCH-001 {module}: {forbidden}"
            assert undesignated == (), f"ARCH-001 {module}: {undesignated}"


class WhenTheOrdinaryProcessEntryIsImportedFresh:
    def should_execute_only_the_designated_canonical_closure(self) -> None:
        # Given: the python_triton forward/train-step process entry module
        statement = f"import {PROCESS_ENTRY}"

        # When: it is imported in a fresh interpreter, which also runs every package root
        loaded = project_modules(statement)
        forbidden, undesignated = canonical_violations(loaded)

        # Then: the real process closure carries no canonical implementation or evidence code
        assert {PROCESS_ENTRY, f"{ENGINE}.runner.training.ordinary_train_step"} <= loaded
        assert forbidden == ()
        assert undesignated == ()

    def should_import_only_designated_canonical_symbols_from_its_engine_modules(self) -> None:
        # Given: every python_triton module the process entry actually executes
        loaded = project_modules(f"import {PROCESS_ENTRY}")
        engine_modules = sorted(name for name in loaded if name.split(".")[0] == ENGINE)
        sources = [path for name in engine_modules if (path := module_source(name)) is not None]

        # When: each executed module's canonical imports are compared with the symbol designation
        violations = [
            violation
            for path in sources
            for violation in undesignated_imports(
                path.read_text(encoding="utf-8"),
                path.relative_to(REPOSITORY_ROOT).as_posix(),
            )
        ]

        # Then: runtime-reachable engine code names only designated contract symbols
        assert f"{ENGINE}.runner.graph.ordinary_forward" in engine_modules
        assert violations == []


class WhenEngineSourceOutsideTheAdmittedClosureIsCensused:
    def should_find_no_undesignated_canonical_import_when_all_engine_source_is_inspected(
        self,
    ) -> None:
        # Given: every Triton production module, whether or not the process entry executes it; the
        # architecture audit covers all engine source, so unreachable delegation still fails
        modules = engine_production_modules()

        # When: canonical imports are compared with the symbol designation module by module
        violations = [
            violation
            for _name, path in modules
            for violation in undesignated_imports(
                path.read_text(encoding="utf-8"),
                path.relative_to(REPOSITORY_ROOT).as_posix(),
            )
        ]

        # Then: the census really covered product source and no module anywhere delegates
        inspected = {name for name, _path in modules}
        assert {
            f"{ENGINE}.runner.training.ordinary_train_step",
            f"{ENGINE}.optimizer.state",
        } <= inspected
        assert violations == []

    def should_name_no_forbidden_canonical_module_when_engine_strings_are_inspected(self) -> None:
        # Given: every Triton production module; a dynamic import needs its target name as data
        modules = engine_production_modules()

        # When: each non-docstring string constant is matched against the forbidden table
        hits = [
            hit
            for _name, path in modules
            for hit in forbidden_module_strings(
                path.read_text(encoding="utf-8"),
                path.relative_to(REPOSITORY_ROOT).as_posix(),
            )
        ]

        # Then: no importlib, sys.modules or file-path route reaches reset or other delegation
        assert hits == []


class WhenThePythonFamilyUsesTheCanonicalJudge:
    @pytest.mark.parametrize(
        ("planted_import", "rule_id"),
        (
            pytest.param(
                "from kamerton_canonical.engine.inference import forward\n",
                "ARCH_EDGE_EXCEPTION_SCOPE",
                id="reference-producer",
            ),
            pytest.param(
                "from kamerton_canonical.diagnostics.native_graph_comparison "
                "import compare_native_graph_roles\n",
                "ARCH_EDGE_UNCLASSIFIED",
                id="designated-symbol-foreign-owner",
            ),
            pytest.param(
                "from kamerton_canonical.diagnostics.native_graph_comparison "
                "import unlisted_judge_symbol\n",
                "ARCH_EDGE_UNCLASSIFIED",
                id="unlisted-symbol",
            ),
            pytest.param(
                "from kamerton_canonical.diagnostics.tolerance_comparison_identity "
                "import phase_comparison_id\n",
                "ARCH_EDGE_UNCLASSIFIED",
                id="comparison-identity-foreign-owner",
            ),
            pytest.param(
                "from kamerton_canonical.diagnostics.tolerance_comparison_identity "
                "import gradient_trace_site\n",
                "ARCH_EDGE_UNCLASSIFIED",
                id="comparison-identity-unlisted-symbol",
            ),
        ),
    )
    def should_reject_an_unadmitted_import_when_the_actual_family_reader_is_used(
        self, monkeypatch: pytest.MonkeyPatch, planted_import: str, rule_id: str
    ) -> None:
        # Given: one actual family owner with a planted producer, foreign-owner or symbol defect.
        owner = REPOSITORY_ROOT / "src/python/shared/src" / FAMILY / "source_identity.py"
        read_text = Path.read_text

        def planted_source(
            path: Path, encoding: str | None = None, errors: str | None = None
        ) -> str:
            source = read_text(path, encoding=encoding, errors=errors)
            return source + planted_import if path == owner else source

        monkeypatch.setattr(Path, "read_text", planted_source)
        # When: the same complete owner/symbol census evaluates the mutated source.
        findings = family_ownership_findings()
        # Then: an existing classified rule refuses it; no consumer permission is widened.
        assert findings
        assert all(
            finding.path == owner.relative_to(REPOSITORY_ROOT).as_posix() for finding in findings
        )
        assert all(finding.rule_id == rule_id for finding in findings)

    def should_admit_only_designated_symbols_when_every_family_leaf_is_censused(self) -> None:
        # Given: the actual selected family, including source bindings and all private leaves.
        modules = family_production_modules()

        # When: the installed whole-family owner/symbol reader and string firewall inspect it.
        violations = [
            violation
            for _name, path in modules
            for violation in forbidden_module_strings(path.read_text(), path.as_posix())
        ]

        # Then: no copied judge or direct/indirect producer import escapes that firewall.
        inspected = {name for name, _path in modules}
        assert {
            f"{FAMILY}.diagnostics.self_check",
            f"{FAMILY}.initialization.values",
            f"{FAMILY}.data_type.storage",
            f"{FAMILY}.diagnostics.raw.inspection",
        } <= inspected
        assert violations == []
        assert family_ownership_findings() == ()

    def should_load_only_the_designated_judge_when_all_family_leaves_are_imported(self) -> None:
        # Given: Triton's declared consumer modules and their real transitive family dependencies.
        modules = triton_family_consumer_modules()

        # When: fresh imports reveal their complete executed reference dependency closure.
        loaded = project_modules("; ".join(f"import {name}" for name, _path in modules))

        # Then: the shared judge is real and the reference producer remains unreachable.
        assert f"{FAMILY}.diagnostics.self_check" in loaded
        assert f"{CANONICAL}.diagnostics.tolerance_asset_codec" in loaded
        assert canonical_violations(loaded) == ((), ())

    def should_reject_a_real_planted_family_producer_import(self, tmp_path: Path) -> None:
        # Given: a family-owned defect which imports the actual reference producer.
        package = tmp_path / FAMILY
        package.mkdir()
        source = f"from {CANONICAL}.engine.inference import forward\n"
        planted = package / "planted.py"
        planted.write_text(source)

        # When: both the actual source classifier and fresh closure instrument inspect it.
        static = undesignated_imports(planted.read_text(), planted.as_posix())
        loaded = fresh_modules(
            f"from {FAMILY}.planted import forward",
            (tmp_path, CANONICAL_SOURCE_ROOT),
            (FAMILY, CANONICAL),
        )
        forbidden, _unselected = canonical_violations(loaded)

        # Then: hiding production behind the family fails; no model evaluation was invoked.
        assert len(static) == 1
        assert f"{CANONICAL}.engine.inference: {NUMERICAL}" in forbidden


class WhenTheDeclaredDataTypeTailIsCensused:
    def should_load_exactly_the_eager_tail_when_the_lazy_process_entry_is_imported(self) -> None:
        # Given: unchanged admitted modules; materialization exports wait until requested.
        materialization = f"{CANONICAL}.data_type.tensor_view_materialization"
        assert materialization in DECLARED_DATA_TYPE_TAIL
        expected_eager = DECLARED_DATA_TYPE_TAIL - {materialization}

        # When: the process entry is imported in a fresh interpreter
        loaded = project_modules(f"import {PROCESS_ENTRY}")
        tail = frozenset(
            name
            for name in loaded
            if name == f"{CANONICAL}.data_type" or name.startswith(f"{CANONICAL}.data_type.")
        )

        # Then: only that known eager import disappears; no permission or producer ban changes.
        assert materialization not in loaded
        assert tail - FAMILY_RNG_ARITHMETIC_MODULES == expected_eager
        assert tail >= FAMILY_RNG_ARITHMETIC_MODULES


class WhenTheFirewallInstrumentMeetsKnownDefects:
    def should_report_a_forbidden_module_when_an_eager_package_root_executes(
        self, tmp_path: Path
    ) -> None:
        # Given: an eager package root that imports implementation modules on package entry
        package = tmp_path / "eager_fixture"
        (package / "engine").mkdir(parents=True)
        (package / "runner").mkdir()
        (package / "__init__.py").write_text("from . import engine\n", encoding="utf-8")
        (package / "engine" / "__init__.py").write_text("LOADED = True\n", encoding="utf-8")
        (package / "runner" / "__init__.py").write_text("", encoding="utf-8")
        (package / "runner" / "request_records.py").write_text("VALUE = 1\n", encoding="utf-8")

        # When: only the narrow leaf is imported through the same fresh-interpreter instrument
        loaded = fresh_modules(
            "from eager_fixture.runner.request_records import VALUE",
            (tmp_path,),
            ("eager_fixture",),
        )
        forbidden, undesignated = closure_violations(
            loaded,
            "eager_fixture",
            {"eager_fixture.engine": NUMERICAL},
            frozenset(
                {"eager_fixture", "eager_fixture.runner", "eager_fixture.runner.request_records"}
            ),
        )

        # Then: the eager root is caught even though the leaf never names the implementation
        assert forbidden == (f"eager_fixture.engine: {NUMERICAL}",)
        assert undesignated == ()

    def should_report_real_canonical_engine_modules_when_they_are_imported(self) -> None:
        # Given: a direct import of canonical forward orchestration
        statement = f"from {CANONICAL}.engine.inference import forward"

        # When: the real canonical tree is probed
        forbidden, _undesignated = canonical_violations(project_modules(statement))

        # Then: the forbidden table names the real modules that the probe observed
        assert f"{CANONICAL}.engine.inference: {NUMERICAL}" in forbidden
        assert f"{CANONICAL}.kernels.operators: {NUMERICAL}" in forbidden

    @pytest.mark.parametrize(
        ("source", "accepted"),
        [
            pytest.param(
                f"from {CANONICAL}.configuration import model_sha256\n", True, id="designated"
            ),
            pytest.param(f"from {CANONICAL}.engine import forward\n", False, id="engine"),
            pytest.param(
                f"from {CANONICAL}.diagnostics.tolerance_numeric import ComparisonNoEvidence\n",
                True,
                id="judge_refusal_carrier",
            ),
            pytest.param(
                f"from {CANONICAL}.diagnostics.tolerance_numeric "
                "import numeric_comparison_diagnostic\n",
                False,
                id="undesignated_judge_function",
            ),
            pytest.param(
                f"from {CANONICAL}.configuration import OptimizerConfigurationError\n",
                False,
                id="undesignated_symbol",
            ),
            pytest.param(f"import {CANONICAL}.errors\n", False, id="module_import"),
            pytest.param(
                f"def owner() -> None:\n    from {CANONICAL}.runner.cancellation import cancel\n",
                False,
                id="function_local",
            ),
        ],
    )
    def should_accept_only_designated_symbols_when_source_is_inspected(
        self, source: str, accepted: bool
    ) -> None:
        # Given: one engine-like source fragment
        # When: the static symbol designation inspects it
        violations = undesignated_imports(source, "fixture.py")

        # Then: only an exact designated symbol import is accepted
        assert (violations == ()) is accepted

    @pytest.mark.parametrize(
        ("source", "flagged"),
        [
            pytest.param(
                "import importlib\nMODULE = importlib.import_module("
                f'"{CANONICAL}.runner.optimizer_composition.optimizer_reset_material")\n',
                True,
                id="importlib_reset_material",
            ),
            pytest.param(
                f"import sys\n"
                f'MODULE = sys.modules["{CANONICAL}.optimizer.neuron_reset.neuron_reset"]\n',
                True,
                id="sys_modules_neuron_reset",
            ),
            pytest.param(
                f'PATH = "canonical-reference/src/{CANONICAL}/engine/initialization.py"\n',
                True,
                id="source_path_initialization",
            ),
            pytest.param(
                f'"""Unlike {CANONICAL}.runner.'
                'optimizer_composition.optimizer_reset_material."""\n',
                False,
                id="docstring_prose",
            ),
            pytest.param(
                f'NAME = "{CANONICAL}.runner.protocol.report_records"\n',
                False,
                id="designated_leaf",
            ),
            pytest.param(f'NAME = "{CANONICAL}.engineering"\n', False, id="longer_identifier"),
        ],
    )
    def should_flag_only_forbidden_module_names_when_string_constants_are_inspected(
        self, source: str, flagged: bool
    ) -> None:
        # Given: one engine-like source fragment carrying a canonical module name as data
        # When: the dynamic-import string guard inspects it
        hits = forbidden_module_strings(source, "fixture.py")

        # Then: a real delegation route is flagged while prose and designated leaves are not
        assert (hits != ()) is flagged
