"""A scoped check also runs the source audits and test-contract checks on changed files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_build import changed_components
from kamerton_quality.checker_controls import checker_registry, integrity_findings
from kamerton_quality.checker_controls.checker_registry import IntegrityFindings
from kamerton_quality.gate_registry import QualityComponent
from kamerton_quality.registry_values import SourceBudgets, SourceFinding
from kamerton_quality.shell_tripwire import ShellFinding
from kamerton_quality.source_ownership.source_ownership_roots import CPP_SOURCE_SUFFIXES

_ROOT = Path(__file__).resolve().parents[4]


def _findings(root: Path) -> IntegrityFindings:
    return IntegrityFindings(
        (
            SourceFinding(root / "src/changed.cs", 121, "SOURCE_LINE_WIDTH", "line is too long"),
            SourceFinding(root / "src/other.cs", 7, "SOURCE_FUNCTION_SIZE", "function too long"),
        ),
        (ShellFinding(root / "tools/changed.py", 3, "SHELL_PYTHON_FORBIDDEN"),),
        (
            f"{root}/tools/tests/test_changed.py:12: TEST_NAME",
            f"{root}/tools/tests/test_other.py:30: TEST_GIVEN_WHEN_THEN",
            "TEST_EMPTY: no C# test method executed",
        ),
        2,
    )


def test_should_report_every_finding_on_a_changed_file_when_the_others_are_unchanged(
    tmp_path: Path,
) -> None:
    # Given: source, shell and test findings on three changed files and on two unchanged ones.
    findings = _findings(tmp_path)
    changed = ["src/changed.cs", "tools/changed.py", "tools/tests/test_changed.py"]
    # When: the findings are narrowed to the change.
    reported = integrity_findings.select_changed(findings, tmp_path, changed)
    # Then: exactly the three findings on the changed files remain, each named by its rule.
    assert [line.split(": ")[1].split(".")[0] for line in reported] == [
        "SOURCE_LINE_WIDTH",
        "SHELL_PYTHON_FORBIDDEN",
        "TEST_NAME",
    ]


def test_should_report_nothing_when_no_file_changed(tmp_path: Path) -> None:
    # Given: findings on the tree and no changed file.
    findings = _findings(tmp_path)
    # When: the findings are narrowed to the change.
    reported = integrity_findings.select_changed(findings, tmp_path, [])
    # Then: nothing is reported, and the audit itself is not even read.
    assert reported == ()
    assert integrity_findings.findings_on_changed_files(tmp_path, []) == ()


def test_should_fail_the_check_when_a_changed_test_has_a_name_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a changed test file with a test-name finding.
    (tmp_path / "tools/tests").mkdir(parents=True)
    (tmp_path / "tools/tests/t.py").write_text("x = 1\n")
    monkeypatch.setattr(changed_components, "changed_paths", lambda *_args: ["tools/tests/t.py"])
    named = (f"{tmp_path}/tools/tests/t.py:4: TEST_NAME",)
    monkeypatch.setattr(
        integrity_findings,
        "_coverage_arguments",
        lambda _root: SimpleNamespace(
            quality_registry_path=tmp_path, engine_registry_path=tmp_path, decision_path=tmp_path
        ),
    )
    decision = {"denominator": {"python": {"production_roots": [], "test_roots": ["tools/tests"]}}}
    monkeypatch.setattr(integrity_findings, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(integrity_findings, "load_engine_ids", lambda *_args: ())
    monkeypatch.setattr(integrity_findings, "load_json_object", lambda *_args: decision)
    monkeypatch.setattr(
        integrity_findings,
        "collect_integrity_findings",
        lambda *_args: IntegrityFindings((), (), named, 1),
    )
    # When: the scoped check runs its changed-file checks.
    passed = changed_components.changed_file_checks(tmp_path, "main")
    # Then: it fails and names the finding.
    assert not passed
    assert "t.py:4: TEST_NAME" in capfd.readouterr().err


def test_should_pass_the_check_when_nothing_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a reference with no change against it.
    monkeypatch.setattr(changed_components, "changed_paths", lambda *_args: [])
    # When: the scoped check runs its changed-file checks.
    passed = changed_components.changed_file_checks(tmp_path, "main")
    # Then: it passes without reading any registry.
    assert passed


def test_should_find_nothing_when_the_changed_file_is_clean_in_the_real_tree() -> None:
    # Given: a registered test file of this repository that has no finding.
    changed = ["tools/quality/tests/gate_execution/test_timed_test_command.py"]
    # When: the real audits read the whole tree and are narrowed to it.
    reported = integrity_findings.findings_on_changed_files(_ROOT, changed)
    # Then: nothing is reported, so the registry, the roots and the audits are wired.
    assert reported == ()


def test_should_list_cpp_tolerance_annotations_when_changed_file_checks_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a changed C++ test carrying one valid // Tolerance: comment block.
    test_file = tmp_path / "src/cpp/diagnostics/tests/local_tests.cpp"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        'TEST_CASE("Should bound local delta when FMA shifts last bit") {\n'
        "  // Given: a reference value\n"
        "  const double expected = 0.5;\n"
        "  // When: the value is compared\n"
        "  // Then: the tolerance is explicitly listed\n"
        "  // Tolerance: FMA contraction shifts one bit; 1e-12 bounds [0, 1].\n"
        "  CHECK(std::abs(expected - 0.5) <= 1e-12);\n"
        "}\n",
        encoding="utf-8",
    )
    relative = "src/cpp/diagnostics/tests/local_tests.cpp"
    monkeypatch.setattr(changed_components, "changed_paths", lambda *_args: [relative])
    monkeypatch.setattr(integrity_findings, "findings_on_changed_files", lambda *_args: ())
    # When: changed-file checks run on the changed C++ file.
    passed = changed_components.changed_file_checks(tmp_path, "main")
    # Then: the check passes and lists the exact // Tolerance: line on stderr.
    assert passed
    stderr = capfd.readouterr().err
    assert (
        "TEST_TOLERANCE_ANNOTATION: src/cpp/diagnostics/tests/local_tests.cpp:6: "
        "Tolerance: FMA contraction shifts one bit; 1e-12 bounds [0, 1]."
    ) in stderr


def test_should_list_admitted_csharp_suppressions_when_changed_file_checks_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a changed C# file carrying one valid per-member IDE0051 SuppressMessage attribute.
    cs_file = tmp_path / "src/dotnet/Sample/Holder.cs"
    cs_file.parent.mkdir(parents=True)
    cs_file.write_text(
        "using System.Diagnostics.CodeAnalysis;\n\n"
        "namespace Sample;\n\n"
        "internal sealed class Holder\n{\n"
        '    [SuppressMessage("Style", "IDE0051", Justification = "Invoked via reflection")]\n'
        "    private void ReflectHook() {}\n"
        "}\n",
        encoding="utf-8",
    )
    relative = "src/dotnet/Sample/Holder.cs"
    monkeypatch.setattr(changed_components, "changed_paths", lambda *_args: [relative])
    monkeypatch.setattr(integrity_findings, "findings_on_changed_files", lambda *_args: ())
    # When: changed-file checks run on the changed C# file.
    passed = changed_components.changed_file_checks(tmp_path, "main")
    # Then: the check passes and lists the exact admitted suppression on stderr.
    assert passed
    stderr = capfd.readouterr().err
    assert (
        "CSHARP_ADMITTED_SUPPRESSION: src/dotnet/Sample/Holder.cs:7: "
        "IDE0051 (Style): Invoked via reflection"
    ) in stderr


def test_should_list_admitted_rust_and_cpp_suppressions_when_changed_file_checks_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: changed Rust and C++ files carrying valid unused-code suppressions.
    rs_file = tmp_path / "src/rust/src/lib.rs"
    rs_file.parent.mkdir(parents=True)
    rs_file.write_text(
        '#[expect(dead_code, reason = "Retained for witness CLI")]\nfn witness_hook() {}\n',
        encoding="utf-8",
    )
    cpp_file = tmp_path / "src/cpp/dtypes/source/sample.cpp"
    cpp_file.parent.mkdir(parents=True)
    cpp_file.write_text(
        "[[maybe_unused]] int reserved = 0; // kept for ABI layout\n"
        "void callback(int unused_tag) {} // NOLINT(misc-unused-parameters) -- C ABI slot\n",
        encoding="utf-8",
    )
    changed = ["src/rust/src/lib.rs", "src/cpp/dtypes/source/sample.cpp"]
    monkeypatch.setattr(changed_components, "changed_paths", lambda *_args: changed)
    monkeypatch.setattr(integrity_findings, "findings_on_changed_files", lambda *_args: ())
    # When: changed-file checks run on the changed Rust and C++ files.
    passed = changed_components.changed_file_checks(tmp_path, "main")
    # Then: the check passes and lists every admitted Rust and C++ suppression on stderr.
    assert passed
    stderr = capfd.readouterr().err
    assert (
        "RUST_ADMITTED_SUPPRESSION: src/rust/src/lib.rs:1: dead_code: Retained for witness CLI"
        in stderr
    )
    assert (
        "CPP_ADMITTED_SUPPRESSION: src/cpp/dtypes/source/sample.cpp:1: "
        "[[maybe_unused]]: kept for ABI layout" in stderr
    )
    assert (
        "CPP_ADMITTED_SUPPRESSION: src/cpp/dtypes/source/sample.cpp:2: "
        "NOLINT(misc-unused-parameters): C ABI slot" in stderr
    )


@pytest.mark.parametrize(
    ("changed", "languages"),
    (
        pytest.param(["tools/a.py", "tools/b.py"], {"python"}, id="python-only"),
        pytest.param(
            ["src/julia/p/t.jl", "src/julia/Kamerton/README.md"],
            {"julia"},
            id="julia-and-a-document",
        ),
        pytest.param(["src/mojo/native/x.c", "src/cpp/y.hpp"], {"mojo", "cpp"}, id="c-by-folder"),
        pytest.param(["README.md"], set(), id="no-code"),
    ),
)
def test_should_name_only_the_languages_of_the_changed_files_when_selecting_audits(
    changed: list[str], languages: set[str]
) -> None:
    # Given: a change of the listed files.
    # When: the audits it needs are selected.
    selected = integrity_findings.changed_languages(changed)
    # Then: only those languages are read, so a Python-only change needs no Julia runtime.
    assert selected == languages


def test_should_report_a_changed_code_file_when_no_audited_folder_holds_it() -> None:
    # Given: components and Python roots, and changed files inside and outside them.
    components = [
        QualityComponent(
            "rust_a", "compiled", Path("src/rust/a"), {}, SourceBudgets(450, 80, 300, 10)
        )
    ]
    decision = {"denominator": {"python": {"production_roots": ["tools/x"], "test_roots": []}}}
    changed = ["src/rust/a/lib.rs", "src/rust/b/lib.rs", "tools/x/m.py", "other/z.py", "vendor/q.c"]
    # When: the unaudited ones are listed.
    reported = integrity_findings.unaudited_findings(changed, components, decision)
    # Then: the file in no audited folder is named; src/rust/b is covered by its language folder.
    assert [line.split(":")[0] for line in reported] == ["other/z.py"]


def test_should_notice_a_changed_file_when_it_is_of_a_kind_no_audit_reads() -> None:
    # Given: a script, a node test and a Python file changed, and one under vendor.
    changed = ["tools/run.sh", "tools/t.test.mjs", "tools/a.py", "vendor/x.js"]
    # When: the kinds are checked.
    notices = integrity_findings.unaudited_kind_notices(changed)
    # Then: the script and the node test are noticed.
    assert [line.split(":")[0] for line in notices] == ["tools/run.sh", "tools/t.test.mjs"]


def test_should_audit_a_changed_file_when_its_suffix_is_one_the_cpp_audits_read(
    cpp_suffix: str,
) -> None:
    # Given: a changed file of each suffix the C++ source audit and test contract read.
    changed = [f"src/cpp/hip/kernel{cpp_suffix}"]
    # When: the audits it needs are selected.
    selected = integrity_findings.changed_languages(changed)
    # Then: the C++ audits run, so a .hip or .cxx file does not pass unaudited.
    assert selected == {"cpp"}


def test_should_read_only_the_named_languages_when_findings_are_collected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: finders that record which language asked for them.
    asked: list[str] = []

    def record(name: str) -> Callable[[object], IntegrityFindings]:
        def finder(_inputs: object) -> IntegrityFindings:
            asked.append(name)
            return IntegrityFindings((), (), (), 0)

        return finder

    monkeypatch.setattr(
        checker_registry,
        "_LANGUAGE_FINDINGS",
        {name: record(name) for name in ("python", "julia", "cpp")},
    )
    decision: dict[str, object] = {
        "denominator": {"python": {"production_roots": [], "test_roots": []}}
    }
    components = [
        QualityComponent("c", "interpreted", Path("x"), {}, SourceBudgets(450, 80, 300, 10))
    ]
    # When: only Python and C++ are collected.
    checker_registry.collect_integrity_findings(
        tmp_path, components, (), decision, frozenset({"python", "cpp"})
    )
    # Then: Julia is never asked.
    assert asked == ["python", "cpp"]


def test_should_skip_a_deleted_file_when_the_changed_file_checks_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a change that only deletes a Python file.
    monkeypatch.setattr(changed_components, "changed_paths", lambda *_args: ["tools/gone.py"])
    # When: the changed-file checks run on a root that has no registry at all.
    passed = changed_components.changed_file_checks(tmp_path, "main")
    # Then: nothing is read and the check passes.
    assert passed


def test_should_print_a_notice_when_a_changed_file_is_of_a_kind_no_audit_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a change of one shell script.
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/run.sh").write_text("echo ok\n")
    monkeypatch.setattr(changed_components, "changed_paths", lambda *_args: ["tools/run.sh"])
    # When: the changed-file checks run.
    passed = changed_components.changed_file_checks(tmp_path, "main")
    # Then: the notice is printed and the check still passes.
    assert passed
    assert "tools/run.sh: UNAUDITED_KIND" in capfd.readouterr().err


def test_should_list_every_suffix_the_cpp_audits_read_when_the_language_map_is_built() -> None:
    # Given: the suffix list the C++ audits themselves read.
    audited = CPP_SOURCE_SUFFIXES
    # When: each suffix is mapped to a language.
    mapped = {suffix for suffix in audited if integrity_findings.changed_languages([f"x{suffix}"])}
    # Then: none is missed, so the map cannot drift from the audits.
    assert mapped == audited
