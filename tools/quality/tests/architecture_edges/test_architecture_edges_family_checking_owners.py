"""Exact family checking leaves retain the canonical producer and RNG firewall."""

import json
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.architecture_edges.architecture_edges import check_architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_model import ArchitectureEdgeError
from kamerton_quality.architecture_edges.architecture_edges_units import (
    _numeric_canonical_import_owners,
)

from tools.quality.tests.architecture_edges.test_architecture_edges import _family_fixture


@pytest.mark.parametrize(
    "spelling",
    (
        pytest.param("from-import", id="from-import"),
        pytest.param("module-attribute", id="module-attribute"),
    ),
)
@pytest.mark.parametrize(
    ("placement", "symbol", "expected_status"),
    (
        pytest.param("first", "compare", "passed", id="first-checking-owner"),
        pytest.param("second", "compare", "passed", id="second-checking-owner"),
        pytest.param("foreign", "compare", "failed", id="unlisted-family-owner"),
        pytest.param("first", "produce", "failed", id="canonical-producing-symbol"),
        pytest.param("foreign", None, "failed", id="unlisted-module-import"),
    ),
)
def test_should_admit_only_listed_checking_leaves_when_actual_family_imports_are_scanned(
    tmp_path: Path, placement: str, symbol: str | None, expected_status: str, spelling: str
) -> None:
    # Given: two selected checking owners and a third real but undesignated family leaf.
    root, leaf, _consumer = _family_fixture(tmp_path)
    module = "kamerton_canonical.optimizer.tolerance.tolerance_comparison"
    canonical = root / "canonical-reference/src/kamerton_canonical/optimizer/tolerance"
    canonical.mkdir(parents=True, exist_ok=True)
    (canonical.parent / "__init__.py").write_text("", encoding="utf-8")
    (canonical / "__init__.py").write_text("", encoding="utf-8")
    (canonical / "tolerance_comparison.py").write_text(
        "def compare(): pass\n\ndef produce(): pass\n", encoding="utf-8"
    )
    leaves = {
        "first": leaf,
        "second": leaf.with_name("second.py"),
        "foreign": leaf.with_name("foreign.py"),
    }
    for path in leaves.values():
        path.write_text("", encoding="utf-8")
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text())
    numeric = layout["shared_numeric_family_designation"]
    numeric["facade_paths"] = [
        {"path": path.relative_to(root).as_posix(), "facade_id": "runner"}
        for path in leaves.values()
    ]
    namespace = "kamerton_canonical.optimizer"
    numeric["permitted_canonical_modules"] = [namespace, module]
    numeric["permitted_canonical_symbols"] = [
        {"module": namespace, "symbols": ["tolerance_comparison"]},
        {"module": module, "symbols": ["compare"]},
    ]
    numeric["permitted_canonical_import_owners"] = [
        {
            "module": namespace,
            "symbol": "tolerance_comparison",
            "consumer_paths": [leaves["first"].relative_to(root).as_posix()],
        },
        {
            "module": module,
            "symbol": "compare",
            "consumer_paths": [
                leaves[name].relative_to(root).as_posix() for name in ("first", "second")
            ],
        },
    ]
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    source = (
        f"import {module} as judge\njudge.{symbol}()\n"
        if symbol is not None and spelling == "module-attribute"
        else f"from {module} import {symbol}\n"
        if symbol is not None
        else f"import {module}\n"
    )
    leaves[placement].write_text(source, encoding="utf-8")
    # When: the existing scanner, owner reader and ARCH matrix evaluate actual source imports.
    result = check_architecture_edges(root)
    # Then: only the two selected checking leaves and exact checking symbol are admitted.
    assert result.status == expected_status
    assert expected_status == "passed" or any(
        row.path == leaves[placement].relative_to(root).as_posix()
        and row.rule_id in {"ARCH_EDGE_UNCLASSIFIED", "ARCH_EDGE_EXCEPTION_SCOPE"}
        for row in result.findings
    )


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("module", id="unselected-module"),
        pytest.param("symbol", id="unselected-symbol"),
        pytest.param("missing", id="missing-leaf"),
        pytest.param("outside", id="outside-family"),
        pytest.param("rng", id="rng-doorway-rebinding"),
    ),
)
def test_should_refuse_unknown_owner_when_family_designation_is_read(
    tmp_path: Path, fault: str
) -> None:
    # Given: a selected symbol whose exact owner or module/symbol admission is corrupted.
    family = tmp_path / "family"
    family.mkdir()
    leaf = family / "checking.py"
    leaf.write_text("", encoding="utf-8")
    module = "kamerton_canonical.random_number_generation" if fault == "rng" else "judge"
    numeric: dict[str, Any] = {
        "permitted_canonical_modules": [module],
        "permitted_canonical_symbols": [{"module": module, "symbols": ["compare"]}],
        "permitted_canonical_import_owners": [
            {"module": module, "symbol": "compare", "consumer_paths": ["family/checking.py"]}
        ],
    }
    row = numeric["permitted_canonical_import_owners"][0]
    if fault in {"module", "symbol"}:
        row[fault] = "unlisted"
    elif fault == "missing":
        row["consumer_paths"] = ["family/missing.py"]
    elif fault == "outside":
        outside = tmp_path / "foreign.py"
        outside.write_text("", encoding="utf-8")
        row["consumer_paths"] = ["foreign.py"]
    # When: the existing family reader consumes the explicit prospective designation.
    with pytest.raises(ArchitectureEdgeError, match="family canonical owner"):
        _numeric_canonical_import_owners(tmp_path, family, numeric)
    # Then: invalid metadata never extends the designated checking surface or RNG doorway.
    assert leaf.read_bytes() == b""


@pytest.mark.parametrize(
    ("symbol", "owner", "allowed"),
    (
        ("multiply_binary32_bits", "random_number_generation.py", True),
        ("stable_inverse_square_root_bits", "random_number_generation.py", True),
        ("fused_multiply_add_binary32_bits", "random_number_generation.py", False),
        ("multiply_binary32_bits", "checking.py", False),
    ),
    ids=("multiply-doorway", "inverse-root-doorway", "direct-fma-refused", "foreign-owner-refused"),
)
def test_should_preserve_the_rng_doorway_when_its_arithmetic_leaf_changes_owner(
    tmp_path: Path, symbol: str, owner: str, allowed: bool
) -> None:
    # Given: only the same two scalar symbols and one family doorway from the actual designation.
    family = tmp_path / "family"
    family.mkdir()
    for name in ("random_number_generation.py", "checking.py"):
        (family / name).write_text("", encoding="utf-8")
    module = "kamerton_canonical.data_type.binary32"
    numeric = {
        "permitted_canonical_modules": [module],
        "permitted_canonical_symbols": [
            {
                "module": module,
                "symbols": ["multiply_binary32_bits", "stable_inverse_square_root_bits"],
            }
        ],
        "permitted_canonical_import_owners": [
            {"module": module, "symbol": symbol, "consumer_paths": ["family/" + owner]}
        ],
    }
    # When: the real owner reader evaluates the moved leaf and adjacent authorization defects.
    if allowed:
        owners = _numeric_canonical_import_owners(tmp_path, family, numeric)
        # Then: the exact symbol remains bound only to the existing family RNG leaf.
        assert owners[module + "." + symbol] == frozenset({family / "random_number_generation.py"})
    else:
        with pytest.raises(ArchitectureEdgeError, match="family canonical owner"):
            _numeric_canonical_import_owners(tmp_path, family, numeric)
