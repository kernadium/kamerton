"""Given/When/Then contract: literal parametrized rows stay equal to the registries they cover.

The test-contract audit requires literal pytest.param rows; where rows stand for a registry, a
registry entry added later must not silently escape its test. Each guard reads the literal rows
of one parametrized test and compares them with the registry they enumerate, or observes the
registry-driven fresh-import closure test directly.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from kamerton_canonical.configuration.tensor_shape import _MAXIMUM_RANK

import tests.architecture.test_canonical_contract_closure as canonical_closure
import tests.data_type.test_tensor_conversion_contract as conversion_contract
import tests.data_type.test_tensor_conversion_triton as conversion_device
import tests.kernels.matrix_multiplication.test_matrix_multiplication_contract as matrix_contract
import tests.kernels.matrix_multiplication.test_matrix_multiplication_triton as matrix_device
import tests.kernels.mean_squared_error.test_mean_squared_error_triton as squared_error_device
import tests.runner.reset.test_reset_material_contract_closure as reset_material_closure
import tests.runner.test_unimplemented_operations_contract as unimplemented
from kamerton_triton.data_type import TensorViewClass
from tests.architecture.canonical_closure_test_support import (
    CANONICAL,
    DESIGNATED_CANONICAL_SYMBOLS,
    FAMILY,
    FAMILY_RNG_CANONICAL_SYMBOLS,
    project_modules,
)
from tests.runner.selftest.parametrized_rows_test_support import parametrized_values


class WhenViewClassRowsAreRead:
    @pytest.mark.parametrize(
        ("module", "test_class"),
        (
            pytest.param(
                matrix_contract,
                "WhenEveryMatrixLayoutAndComputeRouteIsAdmitted",
                id="matrix-multiplication-contract",
            ),
            pytest.param(
                matrix_device,
                "WhenEveryMatrixLayoutAndComputeRouteExecutesOnTriton",
                id="matrix-multiplication-device",
            ),
            pytest.param(
                squared_error_device,
                "WhenMeanSquaredErrorReceivesEachLayoutClass",
                id="mean-squared-error-device",
            ),
            pytest.param(
                conversion_contract,
                "WhenEveryTensorConversionLayoutAndRouteIsAdmitted",
                id="tensor-conversion-contract",
            ),
            pytest.param(
                conversion_device,
                "WhenEachTensorConversionLayoutExecutesOnTriton",
                id="tensor-conversion-device",
            ),
        ),
    )
    def should_enumerate_every_layout_class_once(self, module: ModuleType, test_class: str) -> None:
        # Given: the literal view-class rows of one parametrized layout test class
        values = parametrized_values(getattr(module, test_class), "view_class")

        # When: they are compared with the LAYOUT-001 view-class registry
        missing = set(TensorViewClass) - set(values)

        # Then: every class is a row exactly once
        assert (missing, len(values)) == (set(), len(TensorViewClass))


class WhenModuleAndVerbRowsAreRead:
    def should_import_every_designated_canonical_leaf(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the current registry-driven closure test and its real fresh-import instrument
        test = canonical_closure.WhenTheCanonicalFirewallTablesAreInspected()
        observations: list[frozenset[str]] = []
        statements: list[str] = []

        def observe_import(statement: str) -> frozenset[str]:
            statements.append(statement)
            loaded = project_modules(statement)
            observations.append(loaded)
            return loaded

        monkeypatch.setattr(canonical_closure, "project_modules", observe_import)

        # When: the real closure test executes every selected leaf, retaining its firewall checks
        test.should_execute_no_forbidden_or_undesignated_canonical_module()
        designated = set(DESIGNATED_CANONICAL_SYMBOLS) | set(FAMILY_RNG_CANONICAL_SYMBOLS)
        selected = designated | {CANONICAL, f"{CANONICAL}.random_number_generation"}
        expected_statements = [
            f"from {FAMILY} import random_number_generation"
            if module == CANONICAL or module in FAMILY_RNG_CANONICAL_SYMBOLS
            else f"from {module} import {', '.join(sorted(DESIGNATED_CANONICAL_SYMBOLS[module]))}"
            for module in selected
        ]

        # Then: every leaf loaded and the exact probe multiset includes repeated RNG doorways
        assert designated <= frozenset().union(*observations)
        assert sorted(statements) == sorted(expected_statements)

    def should_import_every_reset_material_module(self) -> None:
        # Given: the literal module rows of the reset-material closure test
        test = reset_material_closure.WhenAPythonTritonResetMaterialModuleIsImportedFresh
        rows = parametrized_values(
            test.should_execute_no_canonical_engine_or_runner_implementation, "module"
        )

        # When: they are compared with the reset-material module table
        table = sorted(reset_material_closure._RESET_MATERIAL_MODULES)

        # Then: every table module is imported by exactly one row
        assert sorted(str(row) for row in rows) == table and len(rows) == len(table)

    def should_reach_every_unimplemented_registered_verb(self) -> None:
        # Given: the literal verb rows of the unimplemented-route test
        test = unimplemented.WhenARegisteredVerbIsNotImplemented
        rows = parametrized_values(
            test.should_publish_operation_not_implemented_when_the_native_route_is_reached, "verb"
        )

        # When: they are compared with the registered verbs outside the implemented scope
        expected = unimplemented._UNIMPLEMENTED

        # Then: the rows are exactly those verbs in protocol order
        assert rows == expected

    def should_convert_every_admitted_rank(self) -> None:
        # Given: the literal rank rows of the rank-preservation conversion test
        test = conversion_contract.WhenEveryTensorConversionRankReachesTheProvider
        rows = parametrized_values(test, "rank")

        # When: they are compared with the admitted ranks
        admitted = tuple(range(_MAXIMUM_RANK + 1))

        # Then: every rank from the scalar to the maximum is a row
        assert rows == admitted
