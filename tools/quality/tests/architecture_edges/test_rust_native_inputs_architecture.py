"""Live manifest-edge enforcement for the enumerated native authentication package."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.architecture_edges.architecture_edges_model import (
    RULE_ENGINE_IMPORT,
    RULE_PACKAGE_REFERENCE,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_rust_units import (
    _crates,
    _manifest_findings,
)
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput
from kamerton_quality.coverage_rust import coverage_rust_roots

from tools.quality.tests.rust_inputs.rust_shared_layout_fixture import _fixture

_ROOT = Path(__file__).resolve().parents[4]
_RUST_OPTIMIZED_CRATE_COUNT = 17


def _enumerated_shared_layout(
    tmp_path: Path,
    extra_engines: tuple[str, ...],
    crate_dir: str,
    crate_name: str,
) -> LayoutInput:
    root = _fixture(tmp_path, extra_engines)
    document = json.loads((root / "spec/rust-package-layout.json").read_bytes())
    document["crates"].append(
        {
            "crate_name": crate_name,
            "manifest_path": f"src/rust/{crate_dir}/Cargo.toml",
            "production_root": f"src/rust/{crate_dir}/src",
            "owner": "shared",
        }
    )
    crate_root = root / f"src/rust/{crate_dir}"
    crate_root.mkdir()
    (crate_root / "Cargo.toml").write_text(f'[package]\nname="{crate_name}"\n', encoding="utf-8")
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    return LayoutInput(
        root,
        document,
        "spec/rust-package-layout.json",
        frozenset({"rust_educational", *extra_engines}),
        decision,
        load_dependency_matrix(decision),
    )


def _native_input_layout(tmp_path: Path) -> LayoutInput:
    return _enumerated_shared_layout(
        tmp_path, ("rust_cubecl", "rust_burn"), "native_inputs", "kamerton-native-inputs"
    )


@pytest.mark.parametrize(
    ("consumer", "refused"),
    [("burn", False), ("cubecl", False), ("contracts", True), ("educational", True)],
    ids=["burn-native", "cubecl-native", "common-refused", "educational-refused"],
)
def test_should_restrict_native_input_dependencies_when_the_live_manifest_is_audited(
    tmp_path: Path, consumer: str, refused: bool
) -> None:
    # Given: the existing serial layout and one explicitly enumerated native-family input crate.
    layout = _native_input_layout(tmp_path)
    root = layout.repository_root
    manifest = root / f"src/rust/{consumer}/Cargo.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write('[dependencies]\nkamerton-native-inputs={path="../native_inputs"}\n')
    crates = _crates(root, layout.document)
    # When: the production manifest-edge audit resolves the real declared path dependency.
    _, findings = _manifest_findings(root, crates[f"kamerton_{consumer}"], crates, {}, layout)
    # Then: only the two native engines may consume it; common and educational edges fire the rule.
    assert bool(findings) is refused
    if refused:
        assert [(row.rule_id, row.path) for row in findings] == [
            (RULE_ENGINE_IMPORT, f"src/rust/{consumer}/Cargo.toml")
        ]
        assert "kamerton-native-inputs" in findings[0].message


@pytest.mark.parametrize(
    ("dependency", "refused"),
    [("contracts", False), ("cryptography", False), ("configuration", True)],
    ids=["contracts-admitted", "cryptography-admitted", "other-shared-refused"],
)
def test_should_restrict_reverse_shared_edges_when_native_input_manifest_is_audited(
    tmp_path: Path, dependency: str, refused: bool
) -> None:
    # Given: the same shared owner on each target, isolating the authentication-only guard.
    layout = _native_input_layout(tmp_path)
    root = layout.repository_root
    manifest = root / "src/rust/native_inputs/Cargo.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(f'[dependencies]\nkamerton-{dependency}={{path="../{dependency}"}}\n')
    crates = _crates(root, layout.document)
    # When: the real production edge checker resolves native-inputs' own declared dependency.
    _, findings = _manifest_findings(root, crates["kamerton_native_inputs"], crates, {}, layout)
    # Then: only contracts/cryptography pass; another shared crate fires the reverse-edge rule.
    assert bool(findings) is refused
    if refused:
        assert [(row.rule_id, row.path, row.message) for row in findings] == [
            (
                RULE_ENGINE_IMPORT,
                "src/rust/native_inputs/Cargo.toml",
                "shared -> shared crate kamerton-configuration",
            )
        ]


@pytest.mark.parametrize(
    ("section", "dependency", "refused"),
    [("dev-dependencies", "rstest", False), ("dependencies", "regex", True)],
    ids=["test-only-rstest-admitted", "external-runtime-refused"],
)
def test_should_refuse_external_runtime_dependencies_when_native_input_manifest_is_audited(
    tmp_path: Path, section: str, dependency: str, refused: bool
) -> None:
    # Given: an explicit permitted test tool or an external runtime dependency in the same crate.
    layout = _native_input_layout(tmp_path)
    root = layout.repository_root
    manifest = root / "src/rust/native_inputs/Cargo.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(f'[{section}]\n{dependency}="1"\n')
    crates = _crates(root, layout.document)
    # When: the actual production manifest checker resolves the external declaration.
    externals, findings = _manifest_findings(
        root, crates["kamerton_native_inputs"], crates, {}, layout
    )
    # Then: the named test tool passes and the runtime dependency fires its specific rule.
    assert externals == frozenset({dependency})
    assert bool(findings) is refused
    if refused:
        assert [(row.rule_id, row.path, row.message) for row in findings] == [
            (
                RULE_PACKAGE_REFERENCE,
                "src/rust/native_inputs/Cargo.toml",
                "native-input authentication has an external runtime dependency",
            )
        ]


@pytest.mark.parametrize(
    "missing",
    [None, "host_runner", "native_inputs", "ryu-js-ffi"],
    ids=["complete", "shared-owner", "native-authentication", "formatter"],
)
def test_should_require_the_complete_current_crate_roster_when_rust_optimized_is_proposed(
    tmp_path: Path, missing: str | None
) -> None:
    # Given: rust_optimized follows the full Rust crate cut, never a partial shared extraction.
    root = _fixture(tmp_path, ("rust_cubecl", "rust_burn", "rust_optimized"))
    path = root / "spec/rust-package-layout.json"
    document = json.loads(path.read_text())
    if missing is not None:
        document["crates"] = [
            row for row in document["crates"] if row["production_root"] != f"src/rust/{missing}/src"
        ]
        path.write_text(json.dumps(document))
    # When: the existing exact layout/workspace reader consumes the proposed serial cut.
    # Then: all seventeen designated crates are present or the unchanged strict reader refuses.
    if missing is not None:
        refusal = (
            r"^Rust coverage layout is not the selected serial crate census$"
            if missing == "host_runner"
            else r"^Rust rust_optimized requires the complete current native crate census$"
        )
        with pytest.raises(ValueError, match=refusal):
            coverage_rust_roots.crate_names(root)
    else:
        assert len(coverage_rust_roots.crate_names(root)) == _RUST_OPTIMIZED_CRATE_COUNT


def _device_support_layout(tmp_path: Path) -> LayoutInput:
    return _enumerated_shared_layout(
        tmp_path,
        ("rust_cubecl", "rust_burn", "rust_optimized"),
        "device_support",
        "kamerton-device-support",
    )


@pytest.mark.parametrize(
    ("consumer", "refused"),
    [
        ("burn", False),
        ("cubecl", False),
        ("contracts", True),
        ("educational", True),
        ("optimized", True),
    ],
    ids=[
        "burn-admitted",
        "cubecl-admitted",
        "common-refused",
        "educational-refused",
        "optimized-refused",
    ],
)
def test_should_restrict_device_support_consumers_when_manifest_is_audited(
    tmp_path: Path, consumer: str, refused: bool
) -> None:
    # Given: the full four-engine layout with kamerton-device-support registered.
    layout = _device_support_layout(tmp_path)
    root = layout.repository_root
    manifest = root / f"src/rust/{consumer}/Cargo.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write('[dependencies]\nkamerton-device-support={path="../device_support"}\n')
    crates = _crates(root, layout.document)
    # When: the production manifest-edge audit resolves the path dependency.
    _, findings = _manifest_findings(root, crates[f"kamerton_{consumer}"], crates, {}, layout)
    # Then: only Burn and CubeCL may depend on kamerton-device-support; other crates fail.
    assert bool(findings) is refused
    if refused:
        assert [(row.rule_id, row.path) for row in findings] == [
            (RULE_ENGINE_IMPORT, f"src/rust/{consumer}/Cargo.toml")
        ]
        assert "kamerton-device-support" in findings[0].message


@pytest.mark.parametrize(
    ("dependency", "refused"),
    [
        ("contracts", False),
        ("dtypes", False),
        ("configuration", True),
        ("cryptography", True),
        ("determinism", True),
        ("diagnostics", True),
        ("host_optimizer", True),
        ("burn", True),
        ("educational", True),
        ("host_runner", True),
        ("runner_support", True),
        ("host_parameters", True),
        ("tensorpack", True),
        ("native_inputs", True),
        ("ryu-js-ffi", True),
    ],
    ids=[
        "contracts-admitted",
        "dtypes-admitted",
        "configuration-refused",
        "cryptography-refused",
        "determinism-refused",
        "diagnostics-refused",
        "host-optimizer-refused",
        "burn-engine-refused",
        "educational-engine-refused",
        "host-runner-refused",
        "runner-support-refused",
        "host-parameters-refused",
        "tensorpack-refused",
        "native-inputs-refused",
        "formatter-refused",
    ],
)
def test_should_restrict_device_support_dependencies_when_manifest_is_audited(
    tmp_path: Path, dependency: str, refused: bool
) -> None:
    # Given: a device-support manifest declaring an internal workspace dependency.
    layout = _device_support_layout(tmp_path)
    root = layout.repository_root
    manifest = root / "src/rust/device_support/Cargo.toml"
    crate_name = f"kamerton-{dependency.replace('_', '-')}"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(f'[dependencies]\n{crate_name}={{path="../{dependency}"}}\n')
    crates = _crates(root, layout.document)
    # When: the production edge checker resolves kamerton-device-support's own dependency.
    _, findings = _manifest_findings(root, crates["kamerton_device_support"], crates, {}, layout)
    # Then: only allowlisted shared crates pass; engines and unlisted shared crates refuse.
    assert bool(findings) is refused
    if refused:
        assert [(row.rule_id, row.path) for row in findings] == [
            (RULE_ENGINE_IMPORT, "src/rust/device_support/Cargo.toml")
        ]
        assert crate_name in findings[0].message


@pytest.mark.parametrize(
    ("section", "dependency", "refused"),
    [("dev-dependencies", "rstest", False), ("dependencies", "regex", True)],
    ids=["test-only-rstest-admitted", "external-runtime-refused"],
)
def test_should_refuse_external_runtime_dependencies_when_device_support_manifest_is_audited(
    tmp_path: Path, section: str, dependency: str, refused: bool
) -> None:
    # Given: either permitted test-only rstest or a forbidden external runtime crate.
    layout = _device_support_layout(tmp_path)
    root = layout.repository_root
    manifest = root / "src/rust/device_support/Cargo.toml"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(f'[{section}]\n{dependency}="1"\n')
    crates = _crates(root, layout.document)
    # When: the manifest checker audits external crate references.
    externals, findings = _manifest_findings(
        root, crates["kamerton_device_support"], crates, {}, layout
    )
    # Then: rstest passes while any external runtime crate fires RULE_PACKAGE_REFERENCE.
    assert externals == frozenset({dependency})
    assert bool(findings) is refused
    if refused:
        assert [(row.rule_id, row.path, row.message) for row in findings] == [
            (
                RULE_PACKAGE_REFERENCE,
                "src/rust/device_support/Cargo.toml",
                "device-support crate has an external runtime dependency",
            )
        ]


def test_should_refuse_device_support_when_both_native_engines_are_not_registered(
    tmp_path: Path,
) -> None:
    # Given: a layout declaring kamerton-device-support without rust_burn registered.
    root = _fixture(tmp_path, ("rust_cubecl",))
    path = root / "spec/rust-package-layout.json"
    document = json.loads(path.read_text())
    document["crates"].append(
        {
            "crate_name": "kamerton-device-support",
            "manifest_path": "src/rust/device_support/Cargo.toml",
            "production_root": "src/rust/device_support/src",
            "owner": "shared",
        }
    )
    path.write_text(json.dumps(document))
    # When: the strict layout reader loads the partial native crate cut.
    with pytest.raises(
        ValueError,
        match=r"^Rust device-support crate requires both native engine owners$",
    ) as exc_info:
        coverage_rust_roots.crate_names(root)
    # Then: the exact missing-owner refusal message is raised.
    assert str(exc_info.value) == "Rust device-support crate requires both native engine owners"
