"""Given/When/Then pins that Triton's own reset material executes no canonical implementation.

Under Route 2 Triton owns reset material. Each owning module is imported alone through the same
fresh-interpreter instrument and designation tables as canonical_closure_test_support: it may
execute only designated contract leaves and the Python determinism leaf, never a canonical
engine module or a canonical runner module beyond the contract-record leaves. A control proves
the instrument flags the canonical reset delegation these modules replace.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import pytest

from tests.architecture.canonical_closure_test_support import (
    CANONICAL,
    ENGINE,
    LIVE_STATE,
    NUMERICAL,
    REPOSITORY_ROOT,
    canonical_violations,
    module_source,
    project_modules,
    undesignated_imports,
)

# Triton-owned reset material (Route 2). Each module is imported alone; the value is the full set
# of canonical concerns its closure may execute, or None where only the designations bound it.
_RESET_MATERIAL_MODULES: Final[Mapping[str, frozenset[str] | None]] = {
    "kamerton_python_shared.random_number_generation": frozenset(
        {"data_type", "random_number_generation"}
    ),
    f"{ENGINE}.random_number_generation.neuron_reset_sampler": frozenset(
        {"data_type", "random_number_generation"}
    ),
    f"{ENGINE}.engine.parameters.neuron_reset_weights": frozenset(
        # The native engine facade imports its already-designated artifact codec/records.
        # No canonical model execution or optimizer delegation follows from those imports.
        {"configuration", "data_type", "errors", "random_number_generation", "tensorpack"}
    ),
    f"{ENGINE}.runner.reset._reset_material_authority": None,
    f"{ENGINE}.runner.reset.optimizer_reset_material": None,
}
# The only canonical runner modules a reset-material closure may execute: contract-record leaves.
_RUNNER_CONTRACT_RECORDS: Final = frozenset(
    {
        f"{CANONICAL}.runner",
        f"{CANONICAL}.runner.protocol",
        *(
            f"{CANONICAL}.runner.protocol.{module}"
            for module in (
                "artifact_identity",
                "initialization_record",
                "protocol_records",
                "report_records",
                "request_records",
            )
        ),
    }
)


def _concern(module: str) -> str:
    return module.split(".")[1]


def _is_canonical(module: str) -> bool:
    return module == CANONICAL or module.startswith(f"{CANONICAL}.")


class WhenAPythonTritonResetMaterialModuleIsImportedFresh:
    @pytest.mark.parametrize(
        "module",
        (
            pytest.param(
                "kamerton_triton.engine.parameters.neuron_reset_weights", id="neuron_reset_weights"
            ),
            pytest.param(
                "kamerton_python_shared.random_number_generation",
                id="family_random_number_generation",
            ),
            pytest.param(
                "kamerton_triton.random_number_generation.neuron_reset_sampler",
                id="neuron_reset_sampler",
            ),
            pytest.param(
                "kamerton_triton.runner.reset._reset_material_authority",
                id="_reset_material_authority",
            ),
            pytest.param(
                "kamerton_triton.runner.reset.optimizer_reset_material",
                id="optimizer_reset_material",
            ),
        ),
    )
    def should_execute_no_canonical_engine_or_runner_implementation(self, module: str) -> None:
        # Given: one python_triton-owned reset-material module and the concerns it may import
        concerns, statement = _RESET_MATERIAL_MODULES[module], f"import {module}"

        # When: it is imported alone in a fresh interpreter with only the two source roots
        loaded = project_modules(statement)
        forbidden, undesignated = canonical_violations(loaded)
        canonical = frozenset(name for name in loaded if _is_canonical(name) and name != CANONICAL)

        # Then: only designated leaves ran; no canonical engine or runner implementation did
        assert module in loaded
        assert forbidden == ()
        assert undesignated == ()
        assert {name for name in canonical if _concern(name) == "engine"} == set()
        assert {name for name in canonical if _concern(name) == "runner"} <= (
            _RUNNER_CONTRACT_RECORDS
        )
        assert concerns is None or {_concern(name) for name in canonical} <= concerns

    def should_import_only_designated_canonical_symbols_when_sources_are_inspected(self) -> None:
        # Given: the source of every python_triton-owned reset-material module
        sources = {
            module: (
                REPOSITORY_ROOT
                / "src/python/shared/src/kamerton_python_shared/random_number_generation.py"
                if module == "kamerton_python_shared.random_number_generation"
                else module_source(module)
            )
            for module in _RESET_MATERIAL_MODULES
        }

        # When: each module's canonical imports are compared with the exact symbol designation
        violations = [
            violation
            for _module, path in sorted(sources.items())
            if path is not None
            for violation in undesignated_imports(
                path.read_text(encoding="utf-8"),
                path.relative_to(REPOSITORY_ROOT).as_posix(),
            )
        ]

        # Then: reset material names only designated contract symbols and the determinism leaf
        assert all(path is not None for path in sources.values())
        assert violations == []

    def should_flag_the_replaced_canonical_delegation_when_it_is_imported(self) -> None:
        # Given: the exact defect these pins replace, reset material taken from canonical
        statement = (
            f"from {CANONICAL}.runner.optimizer_composition.optimizer_reset_material "
            "import canonical_optimizer_reset_material_provider"
        )

        # When: it is probed with the same fresh-interpreter instrument
        loaded = project_modules(statement)
        forbidden, _undesignated = canonical_violations(loaded)
        runner = {
            name
            for name in loaded
            if _is_canonical(name) and name != CANONICAL and _concern(name) == "runner"
        }

        # Then: the instrument names the canonical provider and the engine code it executes
        assert (
            f"{CANONICAL}.runner.optimizer_composition.optimizer_reset_material: {LIVE_STATE}"
            in forbidden
        )
        assert f"{CANONICAL}.engine.initialization: {NUMERICAL}" in forbidden
        assert runner - _RUNNER_CONTRACT_RECORDS == {
            f"{CANONICAL}.runner.optimizer_composition",
            f"{CANONICAL}.runner.optimizer_composition.optimizer_reset_material",
        }
