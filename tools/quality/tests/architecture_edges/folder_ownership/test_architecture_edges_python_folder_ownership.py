"""Folder-level Python layout ownership preserves all four ARCH-001 invariants."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.architecture_edges.architecture_edges import check_architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_model import ArchitectureEdgeError

from tools.quality.tests.architecture_edges.test_architecture_edges import _family_fixture


def _folder_family_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    root, _leaf, consumer = _family_fixture(tmp_path)
    family = root / "src/python/shared/src/kamerton_python_shared"
    runner_dir = family / "runner"
    runner_dir.mkdir(parents=True, exist_ok=True)
    (runner_dir / "__init__.py").write_text("", encoding="utf-8")
    port = runner_dir / "backend_port.py"
    port.write_text(
        "class BackendPort:\n    pass\n\ndef _private_helper():\n    return 1\n",
        encoding="utf-8",
    )
    layout_path = root / "spec/python-package-layout.json"
    layout: dict[str, Any] = json.loads(layout_path.read_text(encoding="utf-8"))
    numeric = layout["shared_numeric_family_designation"]
    numeric["consumer_access"] = "declared_public_facades"
    numeric.pop("designated_modules", None)
    numeric.pop("designated_symbols", None)
    numeric.pop("consumer_extensions", None)
    numeric["facade_paths"] = [
        {
            "path": (family / "initialization.py").relative_to(root).as_posix(),
            "facade_id": "random_number_generation",
        },
        {
            "path": runner_dir.relative_to(root).as_posix(),
            "facade_id": "runner",
        },
    ]
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    consumer.write_text(
        "from kamerton_python_shared.runner.backend_port import BackendPort\n",
        encoding="utf-8",
    )
    return root, family, consumer


def test_should_admit_new_shared_module_and_public_symbol_when_folder_access_is_declared(
    tmp_path: Path,
) -> None:
    # Given: a folder-owned shared runner directory with a brand-new module and public symbol.
    root, family, consumer = _folder_family_fixture(tmp_path)
    extra = family / "runner/protocol_helper.py"
    extra.write_text("class ProtocolReply:\n    pass\n", encoding="utf-8")
    consumer.write_text(
        "from kamerton_python_shared.runner.backend_port import BackendPort\n"
        "from kamerton_python_shared.runner.protocol_helper import ProtocolReply\n",
        encoding="utf-8",
    )
    # When: the registry-derived architecture audit scans the tree without any layout edit.
    result = check_architecture_edges(root)
    # Then: both new shared modules and their public imports pass cleanly.
    assert result.status == "passed"
    assert result.findings == ()


def test_should_admit_moved_canonical_protocol_import_when_folder_owner_is_declared(
    tmp_path: Path,
) -> None:
    # Given: a canonical protocol symbol owned at the shared runner folder level.
    root, family, _consumer = _folder_family_fixture(tmp_path)
    canonical = root / "canonical-reference/src/kamerton_canonical/runner/protocol"
    canonical.mkdir(parents=True, exist_ok=True)
    (canonical / "__init__.py").write_text("", encoding="utf-8")
    (canonical / "records.py").write_text("class ProtocolRecord:\n    pass\n", encoding="utf-8")
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    numeric = layout["shared_numeric_family_designation"]
    module = "kamerton_canonical.runner.protocol.records"
    numeric["permitted_canonical_modules"] = [module]
    numeric["permitted_canonical_symbols"] = [{"module": module, "symbols": ["ProtocolRecord"]}]
    numeric["permitted_canonical_import_owners"] = [
        {
            "module": module,
            "consumer_paths": ["src/python/shared/src/kamerton_python_shared/runner"],
        }
    ]
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    moved = family / "runner/moved_protocol.py"
    moved.write_text(f"from {module} import ProtocolRecord\n", encoding="utf-8")
    # When: a newly moved module inside the declared runner folder imports that canonical record.
    result = check_architecture_edges(root)
    # Then: folder-level canonical ownership admits the move without per-file edits.
    assert result.status == "passed"
    assert result.findings == ()


@pytest.mark.parametrize(
    "source",
    (
        pytest.param("import kamerton_jax\n", id="direct-peer-engine-import"),
        pytest.param("from kamerton_jax.runner import entry\n", id="peer-engine-submodule"),
    ),
)
def test_should_reject_cross_engine_imports_when_folder_ownership_is_enabled(
    tmp_path: Path, source: str
) -> None:
    # Given: folder-level shared ownership and one planted engine-to-engine import.
    root, _family, consumer = _folder_family_fixture(tmp_path)
    consumer.write_text(source, encoding="utf-8")
    # When: the real architecture audit evaluates the consumer engine.
    result = check_architecture_edges(root)
    # Then: Invariant 1 (no cross-engine imports) still fails closed.
    assert result.status == "failed"
    assert any(
        hit.rule_id == "ARCH_EDGE_ENGINE_IMPORT"
        and hit.path == consumer.relative_to(root).as_posix()
        for hit in result.findings
    )


@pytest.mark.parametrize(
    ("target_role", "source", "expected_rules"),
    (
        pytest.param(
            "engine_consumer",
            "from kamerton_canonical.kernels import evaluate\n",
            {"ARCH_EDGE_EXCEPTION_SCOPE", "ARCH_EDGE_UNCLASSIFIED"},
            id="engine-canonical-kernels",
        ),
        pytest.param(
            "engine_consumer",
            "from kamerton_canonical.configuration import _unlisted_symbol\n",
            {"ARCH_EDGE_UNCLASSIFIED"},
            id="engine-undesignated-symbol",
        ),
        pytest.param(
            "engine_kernels",
            "from kamerton_canonical.runner.protocol.records import ProtocolRecord\n",
            {"ARCH_EDGE_UNCLASSIFIED"},
            id="engine-symbol-outside-owner-folder",
        ),
        pytest.param(
            "shared_runner",
            "from kamerton_canonical.engine import forward\n",
            {"ARCH_EDGE_EXCEPTION_SCOPE"},
            id="shared-canonical-engine",
        ),
        pytest.param(
            "shared_runner",
            "from kamerton_canonical.random_number_generation import philox4x32_10\n",
            {"ARCH_EDGE_UNCLASSIFIED", "ARCH_EDGE_EXCEPTION_SCOPE"},
            id="shared-rng-outside-doorway",
        ),
    ),
)
def test_should_keep_canonical_firewall_and_rng_doorway_when_folder_ownership_is_enabled(
    tmp_path: Path, target_role: str, source: str, expected_rules: set[str]
) -> None:
    # Given: folder-level ownership with canonical protocol records scoped strictly to runner/.
    root, family, consumer = _folder_family_fixture(tmp_path)
    canonical = root / "canonical-reference/src/kamerton_canonical"
    (canonical / "runner/protocol").mkdir(parents=True, exist_ok=True)
    (canonical / "runner/protocol/__init__.py").write_text("", encoding="utf-8")
    (canonical / "runner/protocol/records.py").write_text(
        "class ProtocolRecord:\n    pass\n", encoding="utf-8"
    )
    (canonical / "random_number_generation").mkdir(parents=True, exist_ok=True)
    (canonical / "random_number_generation/__init__.py").write_text(
        "def philox4x32_10():\n    pass\n", encoding="utf-8"
    )
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    layout["shared_python_designation"]["designated_symbols"] = [
        {"module": "kamerton_canonical.configuration", "symbols": ["selected"]}
    ]
    layout["shared_python_designation"]["consumer_extensions"] = [
        {
            "engine_id": "python_triton",
            "designated_modules": ["kamerton_canonical.runner.protocol.records"],
            "designated_symbols": [
                {
                    "module": "kamerton_canonical.runner.protocol.records",
                    "symbols": ["ProtocolRecord"],
                }
            ],
            "import_owners": [
                {
                    "module": "kamerton_canonical.runner.protocol.records",
                    "consumer_paths": ["src/python/triton/src/kamerton_triton/runner"],
                }
            ],
        }
    ]
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    planted_path = (
        consumer
        if target_role == "engine_consumer"
        else (
            root / "src/python/triton/src/kamerton_triton/kernels/planted.py"
            if target_role == "engine_kernels"
            else family / "runner/planted.py"
        )
    )
    planted_path.write_text(source, encoding="utf-8")
    # When: the real architecture audit scans the planted canonical import.
    result = check_architecture_edges(root)
    # Then: Invariant 2 (canonical firewall and single RNG doorway) refuses every bypass.
    assert result.status == "failed"
    assert any(
        hit.path == planted_path.relative_to(root).as_posix() and hit.rule_id in expected_rules
        for hit in result.findings
    )


@pytest.mark.parametrize(
    ("mutation", "expected_rule", "expected_line"),
    (
        pytest.param("shared-imports-engine", "ARCH_EDGE_ENGINE_IMPORT", 1, id="shared-to-engine"),
        pytest.param("private-symbol", "ARCH_EDGE_UNCLASSIFIED", 1, id="private-symbol"),
        pytest.param("private-attribute", "ARCH_EDGE_UNCLASSIFIED", 2, id="private-attribute"),
        pytest.param("wildcard-import", "ARCH_EDGE_UNCLASSIFIED", 1, id="wildcard-import"),
        pytest.param("private-module", "ARCH_EDGE_EXCEPTION_SCOPE", 1, id="private-module"),
        pytest.param("unregistered-consumer", "ARCH_EDGE_EXCEPTION_SCOPE", 1, id="unregistered"),
        pytest.param(
            "private-exception-wrong-folder",
            "ARCH_EDGE_UNCLASSIFIED",
            1,
            id="private-exception-wrong-folder",
        ),
    ),
)
def test_should_enforce_one_way_shared_direction_and_public_api_when_folder_access_is_declared(
    tmp_path: Path, mutation: str, expected_rule: str, expected_line: int
) -> None:
    # Given: a folder-owned shared package with one planted direction or visibility defect.
    root, family, consumer = _folder_family_fixture(tmp_path)
    expected_path = consumer.relative_to(root).as_posix()
    if mutation == "shared-imports-engine":
        shared_port = family / "runner/backend_port.py"
        shared_port.write_text("import kamerton_jax\n", encoding="utf-8")
        expected_path = shared_port.relative_to(root).as_posix()
    elif mutation == "private-symbol":
        consumer.write_text(
            "from kamerton_python_shared.runner.backend_port import _private_helper\n",
            encoding="utf-8",
        )
    elif mutation == "private-attribute":
        consumer.write_text(
            "import kamerton_python_shared.runner.backend_port as port\nport._private_helper()\n",
            encoding="utf-8",
        )
    elif mutation == "wildcard-import":
        consumer.write_text(
            "from kamerton_python_shared.runner.backend_port import *\n", encoding="utf-8"
        )
    elif mutation == "private-module":
        (family / "runner/_secret_module.py").write_text("VALUE = 1\n", encoding="utf-8")
        consumer.write_text(
            "from kamerton_python_shared.runner._secret_module import VALUE\n", encoding="utf-8"
        )
    elif mutation == "unregistered-consumer":
        for name in ("spec/python-package-layout.json", "spec/engines.json"):
            path = root / name
            document = json.loads(path.read_text(encoding="utf-8"))
            for row in document["engines"]:
                if row["engine_id"] == "python_triton":
                    row["engine_id"] = "python_third"
            path.write_text(json.dumps(document), encoding="utf-8")
    else:
        layout_path = root / "spec/python-package-layout.json"
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        layout["shared_numeric_family_designation"]["private_symbol_exceptions"] = [
            {
                "engine_id": "python_triton",
                "module": "kamerton_python_shared.runner.backend_port",
                "symbols": ["_private_helper"],
                "consumer_paths": ["src/python/triton/src/kamerton_triton/optimizer"],
            }
        ]
        layout_path.write_text(json.dumps(layout), encoding="utf-8")
        consumer.write_text(
            "from kamerton_python_shared.runner.backend_port import _private_helper\n",
            encoding="utf-8",
        )
    # When: the real scanner and matrix audit the mutated source tree.
    result = check_architecture_edges(root)
    # Then: Invariant 3 (one-way shared direction + public-only surface) rejects at exact path/line.
    assert result.status == "failed"
    assert any(
        hit.rule_id == expected_rule and hit.path == expected_path and hit.line == expected_line
        for hit in result.findings
    )


@pytest.mark.parametrize(
    "placement",
    (
        pytest.param("shared-undeclared-folder", id="shared-undeclared-folder"),
        pytest.param("shared-top-level-stray", id="shared-top-level-stray"),
        pytest.param("engine-undeclared-folder", id="engine-undeclared-folder"),
    ),
)
def test_should_reject_undeclared_folders_and_stray_files_when_folder_ownership_is_enabled(
    tmp_path: Path, placement: str
) -> None:
    # Given: folder-level ownership and one planted file outside every declared folder.
    root, family, _consumer = _folder_family_fixture(tmp_path)
    planted = (
        family / "rogue/hack.py"
        if placement == "shared-undeclared-folder"
        else (
            family / "stray.py"
            if placement == "shared-top-level-stray"
            else root / "src/python/triton/src/kamerton_triton/rogue/hack.py"
        )
    )
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_text("VALUE = 1\n", encoding="utf-8")
    # When: the closed-world architecture scanner audits the tree.
    result = check_architecture_edges(root)
    # Then: Invariant 4 (closed world) flags the unknown file as ARCH_EDGE_UNCLASSIFIED.
    assert result.status == "failed"
    assert any(
        hit.rule_id == "ARCH_EDGE_UNCLASSIFIED" and hit.path == planted.relative_to(root).as_posix()
        for hit in result.findings
    )


@pytest.mark.parametrize(
    ("defect", "expected_match"),
    (
        pytest.param(
            "bare-shared-root-facade", "outside the package", id="bare-shared-root-facade"
        ),
        pytest.param(
            "bare-engine-root-canonical-owner",
            "inside engine package",
            id="bare-engine-root-canonical-owner",
        ),
        pytest.param(
            "folder-rng-doorway", "cannot extend the RNG doorway", id="folder-rng-doorway"
        ),
        pytest.param(
            "module-owner-without-symbols",
            "no designated symbols",
            id="module-owner-without-symbols",
        ),
        pytest.param(
            "unknown-private-exception-engine",
            "unknown consumer engine_id",
            id="unknown-private-exception-engine",
        ),
    ),
)
def test_should_refuse_invalid_python_folder_declarations_when_folder_layout_is_loaded(
    tmp_path: Path, defect: str, expected_match: str
) -> None:
    # Given: a folder-level layout mutated with root widening or silently ignored owner rows.
    root, family, _consumer = _folder_family_fixture(tmp_path)
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    if defect == "bare-shared-root-facade":
        layout["shared_numeric_family_designation"]["facade_paths"].append(
            {"path": "src/python/shared/src/kamerton_python_shared", "facade_id": "runner"}
        )
    elif defect == "bare-engine-root-canonical-owner":
        layout["shared_python_designation"]["consumer_extensions"] = [
            {
                "engine_id": "python_triton",
                "designated_modules": ["kamerton_canonical.configuration"],
                "designated_symbols": [
                    {"module": "kamerton_canonical.configuration", "symbols": ["selected"]}
                ],
                "import_owners": [
                    {
                        "module": "kamerton_canonical.configuration",
                        "consumer_paths": ["src/python/triton/src/kamerton_triton"],
                    }
                ],
            }
        ]
    elif defect == "folder-rng-doorway":
        rng_dir = family / "rng_folder"
        rng_dir.mkdir()
        numeric = layout["shared_numeric_family_designation"]
        numeric["permitted_canonical_modules"] = ["kamerton_canonical.random_number_generation"]
        numeric["permitted_canonical_symbols"] = [
            {"module": "kamerton_canonical.random_number_generation", "symbols": ["philox4x32_10"]}
        ]
        numeric["permitted_canonical_import_owners"] = [
            {
                "module": "kamerton_canonical.random_number_generation",
                "consumer_paths": [rng_dir.relative_to(root).as_posix()],
            }
        ]
    elif defect == "module-owner-without-symbols":
        layout["shared_python_designation"]["consumer_extensions"] = [
            {
                "engine_id": "python_triton",
                "designated_modules": ["kamerton_canonical.configuration"],
                "designated_symbols": [],
                "import_owners": [
                    {
                        "module": "kamerton_canonical.configuration",
                        "consumer_paths": ["src/python/triton/src/kamerton_triton/runner"],
                    }
                ],
            }
        ]
    else:
        layout["shared_numeric_family_designation"]["private_symbol_exceptions"] = [
            {
                "engine_id": "python_nonexistent",
                "module": "kamerton_python_shared.runner.backend_port",
                "symbols": ["_private_helper"],
                "consumer_paths": ["src/python/triton/src/kamerton_triton/runner"],
            }
        ]
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    # When: the layout loader audits the mutated folder declarations.
    with pytest.raises(ArchitectureEdgeError, match=expected_match) as refusal:
        check_architecture_edges(root)
    # Then: the exact expected architecture error refuses the invalid declaration.
    assert refusal.value is not None


@pytest.mark.parametrize(
    ("section", "stale_path"),
    (
        pytest.param(
            "shared",
            "src/python/shared/src/kamerton_python_shared/stale_folder",
            id="shared-stale-folder",
        ),
        pytest.param(
            "engine",
            "src/python/triton/src/kamerton_triton/stale_folder",
            id="engine-stale-folder",
        ),
    ),
)
def test_should_report_unclassified_when_declared_python_folder_does_not_exist(
    tmp_path: Path, section: str, stale_path: str
) -> None:
    # Given: a Python layout declaring a facade folder that does not exist on disk.
    root, _family, _consumer = _folder_family_fixture(tmp_path)
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    if section == "shared":
        layout["shared_numeric_family_designation"]["facade_paths"].append(
            {"path": stale_path, "facade_id": "runner"}
        )
    else:
        for engine in layout["engines"]:
            if engine["engine_id"] == "python_triton":
                engine["facade_paths"].append({"path": stale_path, "facade_id": "runner"})
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    # When: the architecture audit validates declared Python folders against disk.
    result = check_architecture_edges(root)
    # Then: the stale declared folder produces an ARCH_EDGE_UNCLASSIFIED finding.
    assert result.status == "failed"
    assert any(
        hit.rule_id == "ARCH_EDGE_UNCLASSIFIED" and hit.path == stale_path
        for hit in result.findings
    )
