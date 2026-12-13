"""Exercise Rust test tracing with real Cargo metadata and the live repository registry."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.rust_source_scan import (
    extract_test_functions,
    is_rust_test,
    strip_rust_comments,
)
from kamerton_quality.rust_tests import unrun_rust

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _write_crate(root: Path, files: dict[str, str]) -> list[str]:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return sorted(files)


def test_should_trace_modules_features_and_paths_when_cargo_test_rows_are_registered(
    tmp_path: Path,
) -> None:
    # Given: a Cargo crate with inline/external/path/feature-gated test modules, a macro helper
    # mentioning #[rstest], an unreferenced test file, and an untested feature-gated test file.
    files = {
        "Cargo.toml": (
            '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2024"\n\n'
            "[features]\nactive = []\ninactive = []\n"
        ),
        "src/lib.rs": (
            "#[cfg(test)]\nmod unit_tests;\n"
            '#[cfg(all(test, feature = "active"))]\n#[path = "nested/path_tests.rs"]\n'
            "mod active_path_tests;\n"
            '#[cfg(all(test, feature = "inactive"))]\nmod inactive_tests;\n'
            "#[cfg(test)]\nmod gated_fn_only_tests;\n"
            "mod helper_macros;\n"
        ),
        "src/unit_tests.rs": "#[test]\nfn should_run_unit_case() {}\n",
        "src/nested/path_tests.rs": "#[test]\nfn should_run_active_feature_case() {}\n",
        "src/inactive_tests.rs": "#[test]\nfn should_report_inactive_feature_case() {}\n",
        "src/gated_fn_only_tests.rs": (
            '#[cfg(feature = "inactive")]\n#[test]\nfn should_report_dead_gated_fn() {}\n'
        ),
        "src/unreferenced_tests.rs": "#[test]\nfn should_report_orphan_file() {}\n",
        "src/helper_macros.rs": (
            "#[macro_export]\nmacro_rules! cases {\n"
            "    ($item:item) => { #[rstest::rstest] $item };\n}\n"
        ),
        "tests/integration_tests.rs": "#[test]\nfn should_run_integration_case() {}\n",
    }
    tracked = _write_crate(tmp_path, files)
    row = [
        "cargo",
        "test",
        "--manifest-path",
        "Cargo.toml",
        "--features",
        "active",
        "--all-targets",
    ]
    # When: Rust tracing runs against the registered command.
    missing = unrun_rust(tmp_path, tracked, [row])
    # Then: active modules and integration tests pass; helpers skip; orphan and inactive fail.
    assert missing == [
        "src/gated_fn_only_tests.rs",
        "src/inactive_tests.rs",
        "src/unreferenced_tests.rs",
    ]


def test_should_require_every_test_function_when_cargo_test_uses_exact_filters(
    tmp_path: Path,
) -> None:
    # Given: a crate whose two test files are only reached by filtered --exact cargo test rows,
    # one covering all its functions and one omitting a function.
    files = {
        "Cargo.toml": '[package]\nname = "filtered"\nversion = "0.1.0"\nedition = "2024"\n',
        "src/lib.rs": "#[cfg(test)]\nmod complete_tests;\n#[cfg(test)]\nmod partial_tests;\n",
        "src/complete_tests.rs": (
            "#[test]\nfn should_run_first() {}\n#[test]\nfn should_run_second() {}\n"
        ),
        "src/partial_tests.rs": (
            "#[test]\nfn should_run_selected() {}\n#[test]\nfn should_flag_omitted() {}\n"
        ),
    }
    tracked = _write_crate(tmp_path, files)
    rows = [
        [
            "cargo",
            "test",
            "--manifest-path",
            "Cargo.toml",
            "--lib",
            "complete_tests::should_run_first",
            "--",
            "--exact",
        ],
        [
            "cargo",
            "test",
            "--manifest-path",
            "Cargo.toml",
            "--lib",
            "complete_tests::should_run_second",
            "--",
            "--exact",
        ],
        [
            "cargo",
            "test",
            "--manifest-path",
            "Cargo.toml",
            "--lib",
            "partial_tests::should_run_selected",
            "--",
            "--exact",
        ],
    ]
    # When: the filtered rows are traced.
    missing = unrun_rust(tmp_path, tracked, rows)
    # Then: the completely covered file counts as run and the partially covered file is reported.
    assert missing == ["src/partial_tests.rs"]


def test_should_fail_closed_when_cargo_test_row_uses_doc_only_or_skip_flag(
    tmp_path: Path,
) -> None:
    # Given: a crate with one unit test file and either a --doc row or a --skip harness flag.
    files = {
        "Cargo.toml": '[package]\nname = "closed"\nversion = "0.1.0"\nedition = "2024"\n',
        "src/lib.rs": "#[test]\nfn should_require_non_doc_row() {}\n",
    }
    tracked = _write_crate(tmp_path, files)
    doc_row = ["cargo", "test", "--manifest-path", "Cargo.toml", "--doc"]
    skip_row = ["cargo", "test", "--manifest-path", "Cargo.toml", "--", "--skip", "foo"]
    # When: each row is traced.
    # Then: --doc leaves the test file unrun and --skip raises RegistryError.
    assert unrun_rust(tmp_path, tracked, [doc_row]) == ["src/lib.rs"]
    with pytest.raises(RegistryError, match="Cannot trace Cargo test harness option"):
        unrun_rust(tmp_path, tracked, [skip_row])


def _live_repository_files_and_commands() -> tuple[list[str], list[list[str]]]:
    listing = subprocess.run(
        [str(fixture_executable("git")), "-C", str(_REPOSITORY_ROOT), "ls-files", "-z"],
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    files = [name for name in listing.split("\0") if name and not name.startswith("vendor/")]
    document = cast(
        dict[str, Any],
        json.loads((_REPOSITORY_ROOT / "spec/quality-gates.json").read_text(encoding="utf-8")),
    )
    commands = [
        list(command)
        for component in cast(list[dict[str, Any]], document["components"])
        for command in component["gates"].get("test", [])
    ]
    return files, commands


def test_should_reach_every_live_repository_rust_test_file_when_quality_gates_are_traced() -> None:
    # Given: the live repository tracked files and registered test commands.
    files, commands = _live_repository_files_and_commands()
    exceptions_document = cast(
        dict[str, Any],
        json.loads(
            (_REPOSITORY_ROOT / "spec/unrun-test-exceptions.json").read_text(encoding="utf-8")
        ),
    )
    excepted_rust = sorted(
        row["path"]
        for row in cast(list[dict[str, str]], exceptions_document["exceptions"])
        if row["path"].endswith(".rs")
    )
    # When: the Rust unrun-test tracer runs over the live repository.
    missing = unrun_rust(_REPOSITORY_ROOT, files, commands)
    # Then: unrun Rust test files match the reviewed exceptions list exactly.
    assert missing == excepted_rust


def test_should_keep_module_paths_and_tests_when_rust_uses_char_literals_and_brace_strings(
    tmp_path: Path,
) -> None:
    # Given: Rust sources with odd '"' / b'"' char literals, lifetimes, macro brace strings,
    # and brace/mod strings inside inline #[cfg(test)] mod tests alongside live byte-quote files.
    files = {
        "Cargo.toml": '[package]\nname = "lex"\nversion = "0.1.0"\nedition = "2024"\n',
        "src/lib.rs": (
            'macro_rules! ignore_me { () => { let _ = "}"; #[test] fn fake() {} }; }\n'
            "pub fn quote_byte<'a>(input: &'a str) -> (char, u8, u8, char, char, char) {\n"
            "    let _ = input;\n"
            "    ('\"', b'\"', b'\"', '\\\\', '\\x22', '\\u{0022}')\n"
            "}\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    #[test]\n"
            '    fn first() { let _ = "}"; let _ = "mod ghost;"; let _ = \'}\'; }\n'
            "    #[test]\n"
            "    fn second() {}\n"
            "}\n"
        ),
    }
    tracked = _write_crate(tmp_path, files)
    canon_raw = (_REPOSITORY_ROOT / "src/rust/configuration/src/canonical_json.rs").read_text(
        encoding="utf-8"
    )
    parser_raw = (_REPOSITORY_ROOT / "src/rust/contracts/src/v1/json_parser.rs").read_text(
        encoding="utf-8"
    )
    # When: test discovery, function extraction, and filtered tracing run on those sources.
    functions = extract_test_functions(tmp_path, "src/lib.rs")
    only_first = [
        "cargo",
        "test",
        "--manifest-path",
        "Cargo.toml",
        "--lib",
        "tests::first",
        "--",
        "--exact",
    ]
    both = [
        only_first,
        [
            "cargo",
            "test",
            "--manifest-path",
            "Cargo.toml",
            "--lib",
            "tests::second",
            "--",
            "--exact",
        ],
    ]
    canon_masked = strip_rust_comments(canon_raw, mask_strings=True)
    parser_masked = strip_rust_comments(parser_raw, mask_strings=True)
    # Then: tests after odd char literals and brace strings keep exact module paths and intact code.
    assert is_rust_test(tmp_path, "src/lib.rs")
    assert [fn.full_name for fn in functions] == ["tests::first", "tests::second"]
    assert unrun_rust(tmp_path, tracked, [only_first]) == ["src/lib.rs"]
    assert unrun_rust(tmp_path, tracked, both) == []
    assert len(canon_masked) == len(strip_rust_comments(canon_raw))
    assert "ConfigurationError::Semantic(" in canon_masked
    assert len(parser_masked) == len(strip_rust_comments(parser_raw))
    assert "fn " in parser_masked and parser_masked.count("fn ") == parser_raw.count("fn ")


def test_should_restrict_to_default_members_when_workspace_flag_is_omitted(tmp_path: Path) -> None:
    # Given: a two-member Cargo workspace whose default-members includes only crate_a.
    files = {
        "Cargo.toml": (
            '[workspace]\nresolver = "2"\nmembers = ["crate_a", "crate_b"]\n'
            'default-members = ["crate_a"]\n'
        ),
        "crate_a/Cargo.toml": '[package]\nname = "crate_a"\nversion = "0.1.0"\nedition = "2024"\n',
        "crate_a/src/lib.rs": "#[test]\nfn should_run_in_default_member() {}\n",
        "crate_b/Cargo.toml": '[package]\nname = "crate_b"\nversion = "0.1.0"\nedition = "2024"\n',
        "crate_b/src/lib.rs": "#[test]\nfn should_require_workspace_flag() {}\n",
    }
    tracked = _write_crate(tmp_path, files)
    plain = ["cargo", "test", "--manifest-path", "Cargo.toml"]
    workspace = ["cargo", "test", "--manifest-path", "Cargo.toml", "--workspace"]
    all_flag = ["cargo", "test", "--manifest-path", "Cargo.toml", "--all"]
    # When: plain, --workspace, and --all Cargo test rows are traced.
    # Then: plain cargo test flags crate_b as unrun, while --workspace and --all cover both.
    assert unrun_rust(tmp_path, tracked, [plain]) == ["crate_b/src/lib.rs"]
    assert unrun_rust(tmp_path, tracked, [workspace]) == []
    assert unrun_rust(tmp_path, tracked, [all_flag]) == []


def test_should_honor_target_test_false_when_cargo_uses_default_or_tests_selection(
    tmp_path: Path,
) -> None:
    # Given: a Cargo crate whose [lib] target disables default testing via test = false.
    files = {
        "Cargo.toml": (
            '[package]\nname = "disabled-lib"\nversion = "0.1.0"\nedition = "2024"\n\n'
            "[lib]\ntest = false\n"
        ),
        "src/lib.rs": "#[test]\nfn should_not_run_under_default_or_tests() {}\n",
    }
    tracked = _write_crate(tmp_path, files)
    plain = ["cargo", "test", "--manifest-path", "Cargo.toml"]
    tests_flag = ["cargo", "test", "--manifest-path", "Cargo.toml", "--tests"]
    lib_flag = ["cargo", "test", "--manifest-path", "Cargo.toml", "--lib"]
    all_targets = ["cargo", "test", "--manifest-path", "Cargo.toml", "--all-targets"]
    # When: default, --tests, --lib, and --all-targets rows are traced.
    # Then: default and --tests leave src/lib.rs unrun, while --lib and --all-targets cover it.
    assert unrun_rust(tmp_path, tracked, [plain]) == ["src/lib.rs"]
    assert unrun_rust(tmp_path, tracked, [tests_flag]) == ["src/lib.rs"]
    assert unrun_rust(tmp_path, tracked, [lib_flag]) == []
    assert unrun_rust(tmp_path, tracked, [all_targets]) == []


def test_should_evaluate_file_and_inline_inner_cfg_when_rust_tests_gate_modules(
    tmp_path: Path,
) -> None:
    # Given: a crate with a file-level #![cfg] integration test and child mod, an inline mod
    # with #![cfg] guarding a child mod and include!, and a non-gating #![cfg_attr] crate root.
    files = {
        "Cargo.toml": (
            '[package]\nname = "inner-cfg"\nversion = "0.1.0"\nedition = "2024"\n\n'
            "[features]\nhip = []\n"
        ),
        "src/lib.rs": (
            '#![cfg_attr(target_family = "wasm", no_main)]\n'
            "#[test]\nfn should_run_unconditional_root_case() {}\n"
            "#[cfg(test)]\nmod inline_gated {\n"
            '    #![cfg(feature = "hip")]\n'
            "    mod inline_child;\n"
            '    include!("inline_included_tests.rs");\n'
            "    #[test]\n    fn should_run_inline_hip_case() {}\n"
            "}\n"
        ),
        "src/inline_gated/inline_child.rs": "#[test]\nfn should_run_inline_child() {}\n",
        "src/inline_included_tests.rs": "#[test]\nfn should_run_included_case() {}\n",
        "tests/gated_integration.rs": (
            '#![cfg(all(not(target_family = "wasm"), feature = "hip"))]\n'
            '#[path = "support/sub_cases.rs"]\n'
            "mod sub_cases;\n"
            "#[test]\nfn should_run_gated_integration() {}\n"
        ),
        "tests/support/sub_cases.rs": "#[test]\nfn should_run_gated_sub_case() {}\n",
    }
    tracked = _write_crate(tmp_path, files)
    without_hip = ["cargo", "test", "--manifest-path", "Cargo.toml", "--all-targets"]
    with_hip = [*without_hip, "--features", "hip"]
    # When: tracing runs without and with the required feature, and test functions are extracted.
    missing_without_hip = unrun_rust(tmp_path, tracked, [without_hip])
    missing_with_hip = unrun_rust(tmp_path, tracked, [with_hip])
    functions = extract_test_functions(tmp_path, "tests/gated_integration.rs")
    # Then: unmet #![cfg] fails closed for the file and its children, and passes when enabled.
    assert missing_without_hip == [
        "src/inline_gated/inline_child.rs",
        "src/inline_included_tests.rs",
        "tests/gated_integration.rs",
        "tests/support/sub_cases.rs",
    ]
    assert missing_with_hip == []
    assert [fn.cfgs for fn in functions] == [('all(not(target_family = "wasm"), feature = "hip")',)]


def test_should_flag_cubecl_inner_cfg_integration_test_when_hip_feature_is_removed() -> None:
    # Given: the live repository's registered commands with --features hip stripped from cubecl.
    files, raw_commands = _live_repository_files_and_commands()
    commands: list[list[str]] = []
    for raw_command in raw_commands:
        command = list(raw_command)
        if "kamerton-cubecl" in command and "--features" in command:
            idx = command.index("--features")
            del command[idx : idx + 2]
        commands.append(command)
    # When: the Rust tracer evaluates the stripped cubecl rows against the live repository.
    missing = unrun_rust(_REPOSITORY_ROOT, files, commands)
    # Then: when_process_is_exercised.rs fails closed when its #![cfg(...)] hip feature is unmet.
    assert "src/rust/cubecl/tests/when_process_is_exercised.rs" in missing


@pytest.mark.parametrize(
    ("stdout", "expected_detail"),
    (
        pytest.param("{}", "missing object list 'packages'", id="missing-packages"),
        pytest.param(
            json.dumps(
                {
                    "packages": [
                        {
                            "id": "demo",
                            "name": "demo",
                            "targets": [{"name": "demo", "src_path": "src/lib.rs"}],
                        }
                    ],
                    "workspace_default_members": ["demo"],
                }
            ),
            "missing string list 'kind'",
            id="missing-target-kind",
        ),
    ),
)
def test_should_raise_registry_error_when_cargo_metadata_json_lacks_required_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    expected_detail: str,
) -> None:
    # Given: a Cargo test row whose cargo metadata JSON omits packages or target kind.
    tracked = _write_crate(tmp_path, {"src/lib.rs": "#[test]\nfn should_run() {}\n"})
    monkeypatch.setattr(
        "kamerton_quality.rust_tests.subprocess.run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(["cargo"], 0, stdout, ""),
    )
    row = ["cargo", "test", "--manifest-path", "Cargo.toml"]
    # When: Rust test tracing parses the malformed metadata listing.
    # Then: RegistryError is raised rather than an unhandled KeyError traceback.
    with pytest.raises(RegistryError, match=expected_detail):
        unrun_rust(tmp_path, tracked, [row])


def test_should_honor_path_attribute_on_inline_and_external_mods_when_tracing_rust_tests(
    tmp_path: Path,
) -> None:
    # Given: a crate using #[path] on inline mod blocks and an external #[path] file with sibling
    # submodules, plus a refusal crate whose inline #[path] directory lacks the declared child.
    valid_root = tmp_path / "valid"
    valid_tracked = _write_crate(
        valid_root,
        {
            "Cargo.toml": '[package]\nname = "inline-path"\nversion = "0.1.0"\nedition = "2024"\n',
            "src/lib.rs": 'mod suite;\n#[path = "support/native_execution.rs"]\nmod native;\n',
            "src/suite.rs": (
                '#[path = "canonical_comparison"]\n'
                "mod canonical {\n"
                "    pub(super) mod authentication;\n"
                '    #[path = "nested_dir"]\n'
                "    mod nested {\n"
                "        pub(super) mod deep;\n"
                "    }\n"
                "    mod sub {\n"
                "        pub(super) mod leaf;\n"
                "    }\n"
                "}\n"
            ),
            "src/canonical_comparison/authentication.rs": "#[test]\nfn should_run_auth() {}\n",
            "src/canonical_comparison/nested_dir/deep.rs": "#[test]\nfn should_run_deep() {}\n",
            "src/canonical_comparison/sub/leaf.rs": "#[test]\nfn should_run_leaf() {}\n",
            "src/support/native_execution.rs": "mod graph_phase;\n",
            "src/support/graph_phase.rs": "#[test]\nfn should_run_sibling() {}\n",
        },
    )
    missing_root = tmp_path / "missing"
    missing_tracked = _write_crate(
        missing_root,
        {
            "Cargo.toml": '[package]\nname = "missing-path"\nversion = "0.1.0"\nedition = "2024"\n',
            "src/lib.rs": "mod broken;\n",
            "src/broken.rs": '#[path = "missing_dir"]\nmod shifted {\n    mod absent;\n}\n',
            "src/broken/shifted/absent.rs": "#[test]\nfn should_not_fallback() {}\n",
        },
    )
    row = ["cargo", "test", "--manifest-path", "Cargo.toml", "--all-targets"]
    # When: the Rust tracer walks both #[path]-redirected crates.
    valid_missing = unrun_rust(valid_root, valid_tracked, [row])
    # Then: every child under inline and external #[path] bases is traced; absent fails closed.
    assert valid_missing == []
    with pytest.raises(RegistryError, match=r"Unresolved mod absent in src/broken\.rs"):
        unrun_rust(missing_root, missing_tracked, [row])
