"""Consumer-local judge designation uses exact checking source owners."""

import json
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.architecture_edges.architecture_edges import check_architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_model import ArchitectureEdgeError
from kamerton_quality.architecture_edges.architecture_edges_units import (
    _consumer_designation_for_engine,
)

from tools.quality.tests.architecture_edges.test_architecture_edges import _family_fixture


def _retarget_triton_engine(
    path: Path, consumer: str, document: dict[str, Any] | None = None
) -> None:
    loaded = json.loads(path.read_bytes()) if document is None else document
    for row in loaded["engines"]:
        if row["engine_id"] == "python_triton":
            row["engine_id"] = consumer
    path.write_text(json.dumps(loaded), encoding="utf-8")


@pytest.mark.parametrize(
    "engine_id",
    (
        pytest.param("python_triton", id="triton"),
        pytest.param("python_jax", id="jax"),
        pytest.param("python_iree", id="iree"),
    ),
)
def test_should_refuse_test_support_when_production_engine_imports_it(
    tmp_path: Path, engine_id: str
) -> None:
    # Given: the already-owned test-only family sibling, never a production designation.
    root, _leaf, source = _family_fixture(tmp_path)
    helper = root / "src/python/shared/src/kamerton_python_test_support"
    helper.mkdir()
    (helper / "__init__.py").write_text("def fixture(): pass\n", encoding="utf-8")
    for relative in ("spec/python-package-layout.json", "spec/engines.json"):
        _retarget_triton_engine(root / relative, engine_id)
    source.write_text("from kamerton_python_test_support import fixture\n", encoding="utf-8")
    # When: the actual engine specification classifies its production import.
    result = check_architecture_edges(root)
    # Then: a test-only sibling never masquerades as a permitted external SDK.
    findings = [row for row in result.findings if row.path == source.relative_to(root).as_posix()]
    assert len(findings) == 1
    assert findings[0].rule_id == "ARCH_EDGE_UNCLASSIFIED"
    assert "kamerton_python_test_support" in findings[0].message


@pytest.mark.parametrize(
    "missing",
    (
        pytest.param("designated_symbols", id="missing-symbol-inventory"),
        pytest.param("symbols", id="missing-symbol-field"),
        pytest.param("consumer_paths", id="missing-owner-field"),
    ),
)
def test_should_refuse_incomplete_extension_when_exact_leaf_fields_are_absent(
    tmp_path: Path, missing: str
) -> None:
    # Given: one proposed checking-only consumer whose exact required field is removed.
    symbol_row = {"module": "judge", "symbols": ["compare"]}
    owner_row = {"module": "judge", "symbol": "compare", "consumer_paths": ["judge.py"]}
    extension: dict[str, object] = {
        "engine_id": "python_iree",
        "designated_symbols": [symbol_row],
        "import_owners": [owner_row],
    }
    if missing == "designated_symbols":
        del extension[missing]
    elif missing == "symbols":
        del symbol_row[missing]
    else:
        del owner_row[missing]
    # When: the actual existing reader interprets the malformed proposal.
    with pytest.raises(ArchitectureEdgeError, match="canonical extension"):
        _consumer_designation_for_engine(
            tmp_path, {"consumer_extensions": [extension]}, "python_iree"
        )
    # Then: absence never turns into a bare KeyError or an admitted empty inventory.
    assert extension["engine_id"] == "python_iree"


@pytest.mark.parametrize(
    ("consumer", "symbol", "placement", "expected_status"),
    (
        pytest.param("python_iree", "compare_optimizer_apply", "judge", "passed", id="iree-judge"),
        pytest.param(
            "python_triton", "compare_optimizer_apply", "judge", "failed", id="triton-unselected"
        ),
        pytest.param("python_iree", "apply_step", "judge", "failed", id="iree-producer-refused"),
        pytest.param(
            "python_iree",
            "compare_optimizer_apply",
            "engine",
            "failed",
            id="judge-producing-output",
        ),
    ),
)
def test_should_isolate_judge_extension_when_actual_consumer_import_is_scanned(
    tmp_path: Path, consumer: str, symbol: str, placement: str, expected_status: str
) -> None:
    # Given: an python_iree-only checking leaf, never a global producer designation.
    root, _leaf, source = _family_fixture(tmp_path)
    module = "kamerton_canonical.optimizer.tolerance.tolerance_comparison"
    canonical = root / "canonical-reference/src/kamerton_canonical/optimizer/tolerance"
    canonical.mkdir(parents=True, exist_ok=True)
    (canonical.parent / "__init__.py").write_text("", encoding="utf-8")
    (canonical / "__init__.py").write_text("", encoding="utf-8")
    (canonical / "tolerance_comparison.py").write_text(
        "def compare_optimizer_apply(): pass\n\ndef apply_step(): pass\n", encoding="utf-8"
    )
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text())
    layout["shared_python_designation"]["consumer_extensions"] = [
        {
            "engine_id": "python_iree",
            "designated_modules": [module],
            "designated_symbols": [{"module": module, "symbols": ["compare_optimizer_apply"]}],
            "import_owners": [
                {
                    "module": module,
                    "symbol": "compare_optimizer_apply",
                    "consumer_paths": [source.relative_to(root).as_posix()],
                }
            ],
        }
    ]
    _retarget_triton_engine(layout_path, consumer, layout)
    _retarget_triton_engine(root / "spec/engines.json", consumer)
    if placement == "engine":
        source = root / "src/python/triton/src/kamerton_triton/engine/output.py"
    source.write_text(
        f"from {module} import {symbol}\n\ndef produce_output(): return {symbol}()\n",
        encoding="utf-8",
    )
    # When: the existing scanner follows that consumer's exact layout leaves.
    result = check_architecture_edges(root)
    # Then: only python_iree's judge import is admitted; peer and producer imports still fail.
    assert result.status == expected_status
    assert expected_status == "passed" or any(
        row.rule_id in {"ARCH_EDGE_UNCLASSIFIED", "ARCH_EDGE_EXCEPTION_SCOPE"}
        for row in result.findings
    )


@pytest.mark.parametrize(
    ("consumer", "placement", "expected_status"),
    (
        pytest.param("python_jax", "diagnostics", "passed", id="jax-raw-consumer"),
        pytest.param("python_triton", "diagnostics", "failed", id="triton-unselected-raw"),
        pytest.param("python_jax", "engine", "failed", id="raw-inspection-producing-output"),
    ),
)
def test_should_isolate_raw_family_leaf_when_actual_import_owner_is_scanned(
    tmp_path: Path, consumer: str, placement: str, expected_status: str
) -> None:
    # Given: one actual family formula owner and exact JAX diagnostic consumer leaves.
    root, leaf, source = _family_fixture(tmp_path)
    module = "kamerton_python_shared.initialization"
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text())
    selected = root / "src/python/triton/src/kamerton_triton/diagnostics/inspection.py"
    layout["shared_numeric_family_designation"]["consumer_extensions"] = [
        {
            "engine_id": "python_jax",
            "designated_modules": [module],
            "designated_symbols": [{"module": module, "symbols": ["inspect_raw"]}],
            "import_owners": [
                {
                    "module": module,
                    "symbol": "inspect_raw",
                    "consumer_paths": [selected.relative_to(root).as_posix()],
                }
            ],
        }
    ]
    _retarget_triton_engine(layout_path, consumer, layout)
    _retarget_triton_engine(root / "spec/engines.json", consumer)
    leaf.write_text("def selected(): pass\n\ndef inspect_raw(): pass\n", encoding="utf-8")
    source.write_text("", encoding="utf-8")
    if placement == "engine":
        selected = root / "src/python/triton/src/kamerton_triton/engine/output.py"
    selected.write_text(
        f"from {module} import inspect_raw\n\ndef output(): return inspect_raw()\n",
        encoding="utf-8",
    )
    # When: the existing scanner follows the exact family/consumer layout together.
    result = check_architecture_edges(root)
    # Then: an unselected peer and a producing engine owner remain refused.
    assert result.status == expected_status
    assert expected_status == "passed" or any(
        row.rule_id in {"ARCH_EDGE_UNCLASSIFIED", "ARCH_EDGE_EXCEPTION_SCOPE"}
        for row in result.findings
    )
