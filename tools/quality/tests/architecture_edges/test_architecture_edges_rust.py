"""Behavior of the Rust module tree and path graph used by the ARCH-001 edge audit."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.architecture_edges.architecture_edges_rust import (
    RustCrate,
    RustModuleFile,
    RustUnitSpec,
    rust_file_edges,
    rust_module_files,
    rust_root_aliases,
)

_ROLES = {"kernels": "kernels", "runner": "runner", "engine": "engine", "tensorpack": "tensorpack"}


def _crate(tmp_path: Path, files: dict[str, str]) -> RustUnitSpec:
    root = tmp_path / "engine" / "src"
    base = {
        "lib.rs": "pub mod kernels;\npub mod runner;\npub mod engine;\n"
        "pub use shared_pack as tensorpack;\n#[cfg(test)]\nmod test_support;\n",
        "runner.rs": "pub struct Runner;\n",
        "engine.rs": "pub struct Engine;\n",
        "test_support.rs": "use crate::runner::Runner;\n",
    }
    for relative, text in {**base, **files}.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    crate = RustCrate(
        "engine-crate", "engine_crate", "engine:fixture", root, root.parent / "C.toml"
    )
    shared = RustCrate("shared-pack", "shared_pack", "shared", tmp_path / "s", tmp_path / "s.toml")
    other = RustCrate(
        "other-engine", "other_engine", "engine:other", tmp_path / "o", tmp_path / "o"
    )
    return RustUnitSpec(
        crate=crate,
        module_roles=_ROLES,
        fixed_role=None,
        workspace={"engine_crate": crate, "shared_pack": shared, "other_engine": other},
        external_crates=frozenset({"ryu_js"}),
        root_aliases=rust_root_aliases(root),
    )


def _module(spec: RustUnitSpec, name: str) -> RustModuleFile:
    return next(
        row for row in rust_module_files(spec.crate.production_root) if row.path.name == name
    )


def _edges(tmp_path: Path, kernels: str) -> set[tuple[int, str, str, str]]:
    spec = _crate(tmp_path, {"kernels.rs": kernels})
    return {
        (edge.line, edge.target.kind, edge.target.name, edge.target.role)
        for edge in rust_file_edges(spec, _module(spec, "kernels.rs"), "kernels", tmp_path)
    }


def test_should_expand_use_trees_with_braces_aliases_and_globs_when_scanned(
    tmp_path: Path,
) -> None:
    # Given: nested brace, alias and glob use trees
    source = "use crate::{runner::Runner as R, engine::*};\nuse super::engine::{self, Engine};\n"
    # When: the kernels module is scanned
    observed = _edges(tmp_path, source)
    # Then: every leaf resolves to its top-level module facade
    assert observed == {
        (1, "role", "crate::runner", "runner"),
        (1, "role", "crate::engine", "engine"),
        (2, "role", "crate::engine", "engine"),
    }


def test_should_resolve_super_against_an_inline_module_when_nested(tmp_path: Path) -> None:
    # Given: a private inline module that climbs through its own parent
    source = "mod sealed {\n    use super::super::runner::Runner;\n}\n"
    # When: the kernels module is scanned
    observed = _edges(tmp_path, source)
    # Then: two supers from kernels::sealed reach the crate root and the runner module
    assert observed == {(2, "role", "crate::runner", "runner")}


def test_should_exclude_test_gated_items_and_files_when_scanned(tmp_path: Path) -> None:
    # Given: a cfg(test) inline module importing the runner beside a production engine import
    source = (
        "use crate::engine::Engine;\n#[cfg(test)]\nmod tests {\n    use crate::runner::Runner;\n}\n"
    )
    spec = _crate(tmp_path, {"kernels.rs": source})
    # When: the tree and the kernels module are scanned
    files = {row.path.name: row.test_only for row in rust_module_files(spec.crate.production_root)}
    edges = list(rust_file_edges(spec, _module(spec, "kernels.rs"), "kernels", tmp_path))
    # Then: the test-support file is test-only and only the production edge remains
    assert files["test_support.rs"] is True
    assert [(edge.line, edge.target.role) for edge in edges] == [(1, "engine")]


@pytest.mark.parametrize(
    "shared_file",
    [
        pytest.param("canonical_comparison.rs", id="full-root"),
        pytest.param("canonical_comparison_optimizer.rs", id="optimizer-root"),
    ],
)
@pytest.mark.parametrize(
    "parent_gate,child_gate,allowed",
    [
        pytest.param("#[cfg(test)]", "", True, id="test-gated-ancestor"),
        pytest.param("", '#[cfg(all(test, feature = "hip"))]', True, id="test-gated-child"),
        pytest.param("", "", False, id="same-path-production-include"),
        pytest.param("", '#[cfg(any(test, feature = "hip"))]', False, id="test-not-required"),
        pytest.param("", "#[cfg(not(test))]", False, id="explicit-production-gate"),
    ],
)
def test_should_allow_only_test_required_shared_path_when_same_designated_source_is_included(
    tmp_path: Path, shared_file: str, parent_gate: str, child_gate: str, allowed: bool
) -> None:
    # Given: the same designated transport bytes and path under different actual cfg ancestry.
    spec = _crate(
        tmp_path,
        {
            "lib.rs": f"pub mod runner;\npub mod engine;\n{parent_gate}\nmod test_support;\n",
            "test_support.rs": (
                f"{child_gate}\n"
                f'#[path = "../../test_support/{shared_file}"]\n'
                "mod canonical_comparison;\n"
            ),
        },
    )
    shared = tmp_path / "test_support" / shared_file
    shared.parent.mkdir()
    shared.write_text("pub fn authenticate() {}\n", encoding="utf-8")
    # When: the existing architecture module walker authenticates the designated shared path.
    rows = rust_module_files(spec.crate.production_root, shared_test_sources=frozenset({shared}))
    # Then: test ancestry passes; identical production/conditional includes fire unsafe-path.
    failures = [row for row in rows if row.unclassified_reason]
    if allowed:
        assert not failures
        assert next(row for row in rows if row.path == shared).test_only
    else:
        assert any(
            row.unclassified_reason == "an unresolved or unsafe #[path] module" for row in failures
        )
        assert all(row.path != shared for row in rows)


@pytest.mark.parametrize(
    "gate,refused",
    [
        pytest.param("", True, id="production-macro"),
        pytest.param("#[cfg(test)]", False, id="required-test-macro"),
        pytest.param('#[cfg(any(test, feature="hip"))]', True, id="optional-test-macro"),
    ],
)
def test_should_refuse_production_macro_inclusion_when_test_source_path_is_identical(
    tmp_path: Path, gate: str, refused: bool
) -> None:
    # Given: include! uses the same shared source as the admitted test-only module declaration.
    spec = _crate(
        tmp_path,
        {
            "kernels.rs": f'{gate}\ninclude!("../../test_support/canonical_comparison.rs");\n',
        },
    )
    # When: the existing module census checks source inclusion rather than trusting a path spelling.
    rows = rust_module_files(spec.crate.production_root)
    # Then: only required-test inclusion can avoid a production completeness finding.
    assert (
        any(row.unclassified_reason == "an unclassified production include! source" for row in rows)
        is refused
    )


def test_should_classify_expression_paths_and_crates_when_scanned(tmp_path: Path) -> None:
    # Given: qualified expression paths into the runner, a shared crate, another engine and std
    source = (
        "fn probe() {\n    crate::runner::seeded!();\n    let _ = shared_pack::Codec;\n"
        "    let _ = other_engine::Kernel;\n    let _ = std::mem::size_of::<u8>();\n"
        "    let _ = ryu_js::Buffer::new();\n}\n"
    )
    # When: the kernels module is scanned
    observed = {(line, kind, role) for line, kind, _name, role in _edges(tmp_path, source)}
    # Then: the aliased shared crate is the tensorpack facade and each other class is kept
    assert observed == {
        (2, "role", "runner"),
        (3, "role", "tensorpack"),
        (4, "engine", ""),
        (5, "standard_library", ""),
        (6, "external", ""),
    }


def test_should_report_orphan_path_and_unresolved_modules_when_the_tree_is_walked(
    tmp_path: Path,
) -> None:
    # Given: an undeclared file, a #[path] module and a declaration without a file
    spec = _crate(
        tmp_path,
        {
            "kernels.rs": '#[path = "elsewhere.rs"]\nmod moved;\nmod missing;\n',
            "orphan.rs": "pub struct Orphan;\n",
        },
    )
    # When: the module tree is walked
    reasons = sorted(
        row.unclassified_reason
        for row in rust_module_files(spec.crate.production_root)
        if row.unclassified_reason is not None
    )
    # Then: all three fail closed with their own reason
    assert reasons == [
        "a source file outside the declared module tree",
        "an unresolved module missing",
        "an unresolved or unsafe #[path] module",
    ]


def test_should_preserve_declared_roles_and_test_gates_when_literal_paths_are_resolved(
    tmp_path: Path,
) -> None:
    # Given: renamed production/test files, a nested path and an adjacent ordinary module.
    spec = _crate(
        tmp_path,
        {
            "kernels.rs": '#[path="renamed.rs"]\nmod moved;\nmod ordinary;\n'
            '#[cfg(test)]\n#[path="checks.rs"]\nmod tests;\n',
            "renamed.rs": '#[path="nested.rs"]\nmod nested;\nuse crate::runner::Runner;\n',
            "nested.rs": "use crate::engine::Engine;\n",
            "kernels/ordinary.rs": "pub struct Ordinary;\n",
            "checks.rs": '#[path="nested_checks.rs"]\nmod nested;\n',
            "nested_checks.rs": "use crate::runner::Runner;\n",
        },
    )
    # When: the existing module reader walks the same physical production root.
    files = {row.path.name: row for row in rust_module_files(spec.crate.production_root)}
    # Then: paths change file location, not owner; test-only descendants remain excluded.
    assert all(row.unclassified_reason is None for row in files.values())
    assert files["renamed.rs"].module_path == ("kernels", "moved")
    assert files["nested.rs"].module_path == ("kernels", "moved", "nested")
    assert files["ordinary.rs"].module_path == ("kernels", "ordinary")
    assert files["checks.rs"].test_only and files["nested_checks.rs"].test_only
    edges = list(rust_file_edges(spec, files["renamed.rs"], "kernels", tmp_path))
    assert [(row.target.kind, row.target.role) for row in edges] == [("role", "runner")]


@pytest.mark.parametrize(
    "attribute",
    [
        '#[path="../outside.rs"]',
        '#[path="/outside.rs"]',
        '#[path="./renamed.rs"]',
        '#[path="renamed.rs"]\n#[path="other.rs"]',
        '#[path=concat!("renamed.rs")]',
        '#[path="missing.rs"]',
    ],
    ids=["parent-escape", "absolute", "dot-prefix", "duplicate", "computed", "missing"],
)
def test_should_fail_closed_when_a_path_override_is_not_safe_and_resolvable(
    tmp_path: Path,
    attribute: str,
) -> None:
    # Given: a noncanonical, escaping, duplicate, computed or missing override on a test module.
    spec = _crate(tmp_path, {"kernels.rs": f"#[cfg(test)]\n{attribute}\nmod moved;\n"})
    # When: module classification runs without accepting unresolved test paths as exclusions.
    problems = [
        row for row in rust_module_files(spec.crate.production_root) if row.unclassified_reason
    ]
    # Then: the declaration cannot hide production files or fabricate an admitted module.
    assert len(problems) == 1
    assert problems[0].unclassified_reason == "an unresolved or unsafe #[path] module"


def test_should_reject_a_symlink_when_a_literal_module_path_is_resolved(tmp_path: Path) -> None:
    # Given: a path override points at a symlink, even to a file in the production root.
    spec = _crate(tmp_path, {"kernels.rs": '#[path="linked.rs"]\nmod moved;\n'})
    root = spec.crate.production_root
    (root / "linked.rs").symlink_to(root / "engine.rs")
    # When: the module reader considers the declared override.
    reasons = [row.unclassified_reason for row in rust_module_files(root)]
    # Then: a filesystem indirection cannot change the authenticated source owner.
    assert "an unresolved or unsafe #[path] module" in reasons


def test_should_reject_conflicting_owners_when_test_and_production_paths_alias(
    tmp_path: Path,
) -> None:
    # Given: one physical file is declared as both a production module and a test exclusion.
    spec = _crate(
        tmp_path,
        {
            "kernels.rs": '#[path="same.rs"]\nmod live;\n'
            '#[cfg(test)]\n#[path="same.rs"]\nmod checks;\n',
            "same.rs": "pub struct Same;\n",
        },
    )
    # When: either queue order reaches the conflicting physical identity.
    reasons = [row.unclassified_reason for row in rust_module_files(spec.crate.production_root)]
    # Then: no test-only declaration may hide the production dependency graph.
    assert "conflicting declared module owners" in reasons


@pytest.mark.parametrize(
    ("exports", "role"),
    [
        ("pub use engine::{Engine as Public};", "engine"),
        ("pub use crate::runner::Runner as Public;", "runner"),
        ("pub use engine::Engine as First; pub use crate::First as Public;", "engine"),
        ("pub use shared_pack::{Codec as Public};", "tensorpack"),
    ],
    ids=["engine-alias", "runner-alias", "chained-alias", "shared-alias"],
)
def test_should_keep_the_defining_owner_when_a_root_item_is_reexported(
    tmp_path: Path,
    exports: str,
    role: str,
) -> None:
    # Given: a public root binding changes a spelling, not the definition's concern owner.
    spec = _crate(
        tmp_path,
        {
            "lib.rs": "pub mod kernels; pub mod engine; pub mod runner; "
            "pub use shared_pack as tensorpack; " + exports,
            "kernels.rs": "use crate::Public;",
        },
    )
    # When: a numerical module consumes that public binding.
    edges = list(rust_file_edges(spec, _module(spec, "kernels.rs"), "kernels", tmp_path))
    # Then: even a forbidden runner edge cannot be disguised as a composition-root import.
    assert len(edges) == 1
    assert edges[0].target.kind == "role"
    assert edges[0].target.role == role


@pytest.mark.parametrize(
    "exports",
    [
        "pub use crate::Second as Public; pub use crate::Public as Second;",
        "pub use engine::Engine as Public; pub use runner::Runner as Public;",
    ],
    ids=["cyclic", "ambiguous"],
)
def test_should_fail_closed_when_root_aliases_are_cyclic_or_ambiguous(
    tmp_path: Path,
    exports: str,
) -> None:
    # Given: no single defining owner exists for an ambiguous or cyclic public binding.
    spec = _crate(
        tmp_path,
        {
            "lib.rs": "pub mod kernels; pub mod engine; pub mod runner; " + exports,
            "kernels.rs": "use crate::Public;",
        },
    )
    # When: the alias is followed by the existing path reader.
    edges = list(rust_file_edges(spec, _module(spec, "kernels.rs"), "kernels", tmp_path))
    # Then: it is unclassified, never a lawful composition-root escape.
    assert len(edges) == 1
    assert edges[0].target.kind == "unclassified"


@pytest.mark.parametrize(
    ("predicate", "test_only"),
    [
        ('all(test, feature = "rocm")', True),
        ('all(feature = "rocm", all(test, unix))', True),
        ('any(test, feature = "rocm")', False),
        ("not(test)", False),
        ('all(feature = "test", unix)', False),
    ],
    ids=["required-test", "nested-required-test", "optional-test", "negated-test", "literal-test"],
)
def test_should_exclude_only_positive_test_conjunctions_when_cfg_is_nested(
    tmp_path: Path,
    predicate: str,
    test_only: bool,
) -> None:
    # Given: a test token can be required, optional, negated, or merely a string literal.
    spec = _crate(
        tmp_path,
        {
            "kernels.rs": f"#[cfg({predicate})]\nmod gated;",
            "kernels/gated.rs": "use crate::runner::Runner;",
        },
    )
    # When: the Cargo source tree is walked.
    module = _module(spec, "gated.rs")
    # Then: only a positively required test condition removes production dependencies.
    assert module.unclassified_reason is None
    assert module.test_only is test_only


def test_should_classify_production_roots_when_cargo_bins_are_declared_or_default(
    tmp_path: Path,
) -> None:
    # Given: Cargo declares a feature-gated named executable and discovers another bin.
    spec = _crate(
        tmp_path,
        {
            "kernels.rs": "pub struct Kernel;",
            "bin/named.rs": '#[path="named/helper.rs"] mod helper; use engine_crate::Engine;',
            "bin/named/helper.rs": "pub fn helper() {}",
            "bin/automatic/main.rs": "fn main() {}",
        },
    )
    spec.crate.manifest_path.write_text(
        '[package]\nname="engine-crate"\n'
        '[[bin]]\nname="named"\npath="src/bin/named.rs"\nrequired-features=["rocm"]\n',
        encoding="utf-8",
    )
    # When: the same reader consumes the actual owning manifest.
    modules = {
        row.path.name: row
        for row in rust_module_files(
            spec.crate.production_root,
            spec.crate.manifest_path,
        )
    }
    # Then: named roots are composition roots, their modules resolve locally and neither is a test.
    assert modules["named.rs"].module_path == ()
    assert not modules["named.rs"].test_only
    assert modules["main.rs"].module_path == ()
    assert modules["helper.rs"].module_path == ("helper",)
    assert all(row.unclassified_reason is None for row in modules.values())


@pytest.mark.parametrize(
    "bin_path", ["../outside.rs", "src/bin/missing.rs"], ids=["parent-escape", "missing"]
)
def test_should_reject_missing_or_escaping_cargo_bin_paths_when_declared(
    tmp_path: Path,
    bin_path: str,
) -> None:
    # Given: a declared bin cannot safely resolve inside the recorded production source root.
    spec = _crate(tmp_path, {"kernels.rs": "pub struct Kernel;"})
    spec.crate.manifest_path.write_text(
        f'[[bin]]\nname="named"\npath="{bin_path}"\n',
        encoding="utf-8",
    )
    # When: Cargo metadata contributes that binary root to the existing module reader.
    reasons = [
        row.unclassified_reason
        for row in rust_module_files(
            spec.crate.production_root,
            spec.crate.manifest_path,
        )
    ]
    # Then: feature/target metadata cannot hide an unresolved shipped executable.
    assert "unsafe or missing Cargo bin root" in reasons
