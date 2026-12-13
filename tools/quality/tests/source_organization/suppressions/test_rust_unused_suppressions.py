"""Behavior tests for Rust unused-code #[expect] admission and standard Clippy/Ruff lint config."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from kamerton_quality.checker_controls.checker_registry import collect_integrity_findings
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.source_audit.source_audit_rust import (
    admitted_rust_suppressions,
    audit_registered_rust,
    audit_rust_file,
)

_ROOT = Path(__file__).resolve().parents[5]
_BUDGETS = SourceBudgets(450, 80, 300, 10)
_EXPECTED_RUST_CLIPPY_ROWS = 7


def test_should_reject_used_attribute_and_cfg_attr_used_when_audited(tmp_path: Path) -> None:
    # Given: Rust sources using #[used] or #[cfg_attr(..., used)] to silence dead_code.
    direct = tmp_path / "direct.rs"
    direct.write_text("#[used]\nstatic KEPT: u32 = 1;\n", encoding="utf-8")
    conditional = tmp_path / "cond.rs"
    conditional.write_text("#[cfg_attr(test, used)]\nstatic KEPT: u32 = 1;\n", encoding="utf-8")

    # When: the Rust source audit inspects both files.
    direct_findings = audit_rust_file(direct, _BUDGETS)
    cond_findings = audit_rust_file(conditional, _BUDGETS)

    # Then: both are rejected as SOURCE_SUPPRESSION_FORBIDDEN and nothing is listed.
    assert [item.rule_id for item in direct_findings] == ["SOURCE_SUPPRESSION_FORBIDDEN"]
    assert [item.rule_id for item in cond_findings] == ["SOURCE_SUPPRESSION_FORBIDDEN"]
    assert admitted_rust_suppressions(direct) == ()
    assert admitted_rust_suppressions(conditional) == ()


def test_should_list_admitted_suppressions_when_registered_rust_audit_runs(tmp_path: Path) -> None:
    # Given: a registered Rust tree with one reasoned dead_code expectation and one cast expect.
    source_dir = tmp_path / "src/rust/crate/src"
    source_dir.mkdir(parents=True)
    source_file = source_dir / "lib.rs"
    source_file.write_text(
        '#[expect(dead_code, reason = "Retained for diagnostic CLI")]\n'
        "fn helper() {}\n"
        '#[expect(clippy::cast_sign_loss, reason = "Non-negative checked above")]\n'
        "fn cast_checked(val: i32) -> u32 { val as u32 }\n",
        encoding="utf-8",
    )
    component = QualityComponent("rust_educational", "compiled", Path("src/rust"), {}, _BUDGETS)
    decision: dict[str, object] = {
        "denominator": {"python": {"production_roots": [], "test_roots": []}}
    }

    # When: registered Rust and integrity audits run.
    audit = audit_registered_rust(tmp_path, (component,))
    integrity = collect_integrity_findings(
        tmp_path, (component,), (), decision, frozenset({"rust"})
    )

    # Then: zero findings fire and only the unused-code expectation is emitted as a notice.
    rendered = "src/rust/crate/src/lib.rs:1: dead_code: Retained for diagnostic CLI"
    assert audit.findings == ()
    assert [item.render(tmp_path) for item in audit.suppressions] == [rendered]
    assert list(integrity.suppressions) == [f"RUST_ADMITTED_SUPPRESSION: {rendered}"]


def test_should_enable_standard_rust_suppression_lints_when_cargo_manifests_are_read() -> None:
    # Given: the live Rust workspace, member, and wasm manifests plus registered Clippy gates.
    workspace = tomllib.loads((_ROOT / "src/rust/Cargo.toml").read_text(encoding="utf-8"))
    registry = json.loads((_ROOT / "spec/quality-gates.json").read_text(encoding="utf-8"))
    clippy_rows = [
        row
        for comp in registry["components"]
        if comp["component_id"].startswith("rust_")
        for row in comp["gates"].get("lint", [])
        if "clippy" in row
    ]

    # When: inspecting [workspace.lints], every member manifest, and standalone [lints] tables.
    ws_lints = workspace["workspace"]["lints"]
    standalone_tables: list[tuple[str, dict[str, dict[str, object]]]] = [
        ("src/rust/Cargo.toml", ws_lints),
        (
            "src/rust/wasm/Cargo.toml",
            tomllib.loads((_ROOT / "src/rust/wasm/Cargo.toml").read_text(encoding="utf-8"))[
                "lints"
            ],
        ),
    ]
    for member in workspace["workspace"]["members"]:
        rel = f"src/rust/{member}/Cargo.toml"
        lints = tomllib.loads((_ROOT / rel).read_text(encoding="utf-8"))["lints"]
        if not lints.get("workspace"):
            standalone_tables.append((rel, lints))

    # Then: every Rust crate enforces the three lints via Cargo manifests, not CLI flags.
    for rel, table in standalone_tables:
        assert table["rust"]["unfulfilled_lint_expectations"] == "deny", rel
        assert table["clippy"]["allow_attributes"] == "deny", rel
        assert table["clippy"]["allow_attributes_without_reason"] == "deny", rel
    assert len(clippy_rows) == _EXPECTED_RUST_CLIPPY_ROWS
    for row in clippy_rows:
        assert "clippy::allow_attributes" not in row, row
        assert "clippy::allow_attributes_without_reason" not in row, row
        assert "unfulfilled_lint_expectations" not in row, row


def test_should_sync_standalone_rust_lints_with_workspace_when_manifests_are_read() -> None:
    # Given: the root Rust [workspace.lints] table and the standalone lint manifests whose
    # explicit unsafe boundary prevents inheriting unsafe_code = "forbid".
    workspace = tomllib.loads((_ROOT / "src/rust/Cargo.toml").read_text(encoding="utf-8"))
    workspace_lints = workspace["workspace"]["lints"]
    expected_unsafe_boundary = {
        "rust": {
            **workspace_lints["rust"],
            "unsafe_code": "allow",
            "unsafe_op_in_unsafe_fn": "deny",
        },
        "clippy": {
            **workspace_lints["clippy"],
            "undocumented_unsafe_blocks": "deny",
        },
    }
    standalone_manifests = {
        "src/rust/wasm/Cargo.toml": expected_unsafe_boundary,
        "src/rust/ryu-js-ffi/Cargo.toml": expected_unsafe_boundary,
    }

    # When: inspecting every Rust workspace member plus standalone lint tables.
    non_inheriting_members = [
        f"src/rust/{member}/Cargo.toml"
        for member in workspace["workspace"]["members"]
        if not tomllib.loads((_ROOT / f"src/rust/{member}/Cargo.toml").read_text(encoding="utf-8"))[
            "lints"
        ].get("workspace")
    ]
    observed_standalone = {
        rel: tomllib.loads((_ROOT / rel).read_text(encoding="utf-8"))["lints"]
        for rel in standalone_manifests
    }

    # Then: only documented unsafe-boundary crates omit workspace inheritance, and every
    # standalone [lints] table equals [workspace.lints] plus the declared unsafe-boundary rules.
    assert non_inheriting_members == [
        "src/rust/ryu-js-ffi/Cargo.toml",
    ]
    for rel, expected in standalone_manifests.items():
        assert observed_standalone[rel] == expected, rel


def test_should_enable_standard_python_lints_when_pyproject_configs_are_read() -> None:
    # Given: every Python package pyproject.toml configuring Ruff lint rules.
    configs = (
        "pyproject.toml",
        "canonical-reference/pyproject.toml",
        "src/python/iree/pyproject.toml",
        "src/python/jax/pyproject.toml",
        "src/python/pytorch/pyproject.toml",
        "src/python/triton/pyproject.toml",
    )

    # When: reading [tool.ruff.lint].select from each config.
    selected_by_file = {
        rel: set(
            tomllib.loads((_ROOT / rel).read_text(encoding="utf-8"))["tool"]["ruff"]["lint"][
                "select"
            ]
        )
        for rel in configs
    }

    # Then: every Python package enables RUF (RUF100) and PGH004 for suppression hygiene.
    for rel, selected in selected_by_file.items():
        assert "RUF" in selected, rel
        assert "PGH004" in selected, rel
