"""Behavior tests for C# unused-code [SuppressMessage] rules and Roslyn suppression configs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.checker_controls.checker_registry import collect_integrity_findings
from kamerton_quality.csharp.audit import (
    audit_csharp_file,
    audit_registered_csharp,
    csharp_admitted_suppressions,
    registered_csharp_test_roots,
)
from kamerton_quality.gate_registry import (
    QualityComponent,
    RegistryError,
    SourceBudgets,
    load_engine_ids,
    load_json_object,
    validate_quality_registry,
)
from kamerton_quality.source_audit.source_audit_lexical import csharp_test_contract_findings

_ROOT = Path(__file__).resolve().parents[5]
_BUDGETS = SourceBudgets(450, 80, 300, 10)


@pytest.mark.parametrize(
    ("rule", "expected_id"),
    (
        pytest.param("IDE0051", "IDE0051", id="ide0051"),
        pytest.param("IDE0052:Remove unread private members", "IDE0052", id="ide0052-titled"),
        pytest.param("IDE0059", "IDE0059", id="ide0059"),
        pytest.param("IDE0060", "IDE0060", id="ide0060"),
    ),
)
def test_should_admit_and_list_reasoned_unused_suppress_message_when_scoped(
    tmp_path: Path, rule: str, expected_id: str
) -> None:
    # Given: a C# file with one per-member unused-code SuppressMessage with alphanumeric reason.
    source_file = tmp_path / "Holder.cs"
    source_file.write_text(
        "using System.Diagnostics.CodeAnalysis;\n\n"
        "namespace Sample;\n\n"
        "internal sealed class Holder\n{\n"
        f'    [SuppressMessage("Style", "{rule}", Justification = "Invoked via reflection")]\n'
        "    private void ReflectHook() {}\n"
        "}\n",
        encoding="utf-8",
    )

    # When: the C# source audit inspects the file and collects admitted suppressions.
    findings = audit_csharp_file(source_file, _BUDGETS)
    listed = csharp_admitted_suppressions((source_file,))

    # Then: no finding fires and the admitted suppression is explicitly listed.
    assert findings == []
    assert [item.render(tmp_path) for item in listed] == [
        f"Holder.cs:7: {expected_id} (Style): Invoked via reflection"
    ]


@pytest.mark.parametrize(
    "snippet",
    (
        pytest.param(
            '[SuppressMessage("Style", "IDE0051")]\nprivate void Unreasoned() {}',
            id="missing-justification",
        ),
        pytest.param(
            '[SuppressMessage("Style", "IDE0051", Justification = "   ")]\n'
            "private void BlankReason() {}",
            id="blank-justification",
        ),
        pytest.param(
            '[SuppressMessage("Style", "IDE0051", Justification = "---")]\n'
            "private void PunctuationReason() {}",
            id="punctuation-justification",
        ),
        pytest.param(
            '[SuppressMessage("Design", "CA1062", Justification = "Not unused code")]\n'
            "private void DisallowedRule() {}",
            id="disallowed-rule",
        ),
        pytest.param(
            '[assembly: SuppressMessage("Style", "IDE0051", Justification = "Too broad")]\n'
            "internal sealed class Broad {}",
            id="assembly-target",
        ),
        pytest.param(
            '[SuppressMessage("Style", "IDE0051", Scope = "member", Justification = "Broad")]\n'
            "private void ScopedArg() {}",
            id="scope-argument",
        ),
        pytest.param(
            '[UnconditionalSuppressMessage("Style", "IDE0051", Justification = "Forbidden")]\n'
            "private void Unconditional() {}",
            id="unconditional-suppress-message",
        ),
        pytest.param(
            "#pragma warning disable IDE0051\nprivate void Pragma() {}\n"
            "#pragma warning restore IDE0051",
            id="pragma-warning-disable",
        ),
        pytest.param("#nullable disable\ninternal sealed class NullableOff {}", id="nullable-off"),
    ),
)
def test_should_reject_unapproved_csharp_suppression_when_audited(
    tmp_path: Path, snippet: str
) -> None:
    # Given: a C# file with a forbidden, unreasoned, or broadened suppression.
    source_file = tmp_path / "Forbidden.cs"
    source_file.write_text(f"namespace Sample;\n{snippet}\n", encoding="utf-8")

    # When: the C# source audit runs on the file.
    findings = audit_csharp_file(source_file, _BUDGETS)

    # Then: SOURCE_SUPPRESSION_FORBIDDEN fires and nothing is listed as admitted.
    assert any(item.rule_id == "SOURCE_SUPPRESSION_FORBIDDEN" for item in findings)
    assert csharp_admitted_suppressions((source_file,)) == ()


def test_should_list_admitted_suppressions_when_registered_csharp_audit_runs(
    tmp_path: Path,
) -> None:
    # Given: a minimal registered C# repository with one admitted IDE0051 suppression.
    source_dir = tmp_path / "src/dotnet/Sample"
    test_dir = tmp_path / "src/dotnet/Sample.Tests"
    source_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)
    layout_path = tmp_path / "spec/dotnet-package-layout.json"
    layout_path.parent.mkdir(parents=True)
    layout_path.write_text('{"auxiliary_projects":[]}\n', encoding="utf-8")
    source_file = source_dir / "Holder.cs"
    source_file.write_text(
        "namespace Sample;\n"
        "internal sealed class Holder\n{\n"
        '    [SuppressMessage("Style", "IDE0051", Justification = "Entry hook")]\n'
        "    private void Hook() {}\n"
        "}\n",
        encoding="utf-8",
    )
    component = QualityComponent("dotnet_educational", "compiled", Path("src/dotnet"), {}, _BUDGETS)
    denominator: dict[str, object] = {
        "python": {"production_roots": [], "test_roots": []},
        "csharp_dotnet": {
            "activation": {"engine_id": "dotnet_educational"},
            "production_roots": ["src/dotnet/Sample"],
            "test_roots": ["src/dotnet/Sample.Tests"],
        },
    }

    # When: registered C# and integrity audits collect findings and suppression notices.
    audit = audit_registered_csharp(tmp_path, denominator, (component,), ("dotnet_educational",))
    integrity = collect_integrity_findings(
        tmp_path,
        (component,),
        ("dotnet_educational",),
        {"denominator": denominator},
        frozenset({"csharp"}),
    )

    # Then: zero findings fire and the notice appears on both registered and integrity outputs.
    expected = "src/dotnet/Sample/Holder.cs:4: IDE0051 (Style): Entry hook"
    assert audit.findings == ()
    assert [item.render(tmp_path) for item in audit.suppressions] == [expected]
    assert list(integrity.suppressions) == [f"CSHARP_ADMITTED_SUPPRESSION: {expected}"]


def test_should_enable_standard_roslyn_suppression_analyzers_when_editorconfig_is_read() -> None:
    # Given: the repository root .editorconfig read by Roslyn builds and IDE hosts.
    config = (_ROOT / ".editorconfig").read_text(encoding="utf-8")

    # When: checking the suppression analyzer severities in .editorconfig.
    severities = [
        f"dotnet_diagnostic.{rule_id}.severity = error"
        for rule_id in ("IDE0076", "IDE0077", "IDE0079")
    ]

    # Then: IDE0076/IDE0077 (CLI build) and IDE0079 (IDE host) are configured as errors.
    assert all(entry in config for entry in severities)


def test_should_audit_auxiliary_projects_when_declared_in_dotnet_layout(tmp_path: Path) -> None:
    # Given: a C# repository declaring auxiliary production and test projects with planted defects.
    for relative, content in {
        "src/dotnet/Sample/Clean.cs": "namespace Sample;\npublic sealed class Clean {}\n",
        "src/dotnet/Sample.Tests/CleanTests.cs": (
            "using Xunit;\nnamespace Sample.Tests;\npublic sealed class CleanTests\n{\n"
            "    [Fact]\n    public void ShouldPassWhenClean()\n    {\n"
            "        // Given: clean.\n        // When: run.\n        // Then: ok.\n"
            "        Assert.True(true);\n    }\n}\n"
        ),
        "src/dotnet/Aux/Bad.cs": "namespace Aux;\npublic sealed class Bad { int x; }\n",
        "src/dotnet/Aux.Tests/BadTests.cs": (
            "using Xunit;\nnamespace Aux.Tests;\npublic sealed class BadTests\n{\n"
            "    [Fact]\n    public void BadName()\n    {\n        Assert.True(true);\n    }\n}\n"
        ),
        "spec/dotnet-package-layout.json": (
            '{"auxiliary_projects":['
            '{"kind":"auxiliary","path":"src/dotnet/Aux/Aux.csproj"},'
            '{"kind":"auxiliary_test","path":"src/dotnet/Aux.Tests/Aux.Tests.csproj"}'
            "]}"
        ),
    }.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    component = QualityComponent("dotnet_educational", "compiled", Path("src/dotnet"), {}, _BUDGETS)
    denominator: dict[str, object] = {
        "python": {"production_roots": [], "test_roots": []},
        "csharp_dotnet": {
            "activation": {"engine_id": "dotnet_educational"},
            "production_roots": ["src/dotnet/Sample"],
            "test_roots": ["src/dotnet/Sample.Tests"],
        },
    }

    # When: registered C# integrity findings are collected over the repository.
    integrity = collect_integrity_findings(
        tmp_path,
        (component,),
        ("dotnet_educational",),
        {"denominator": denominator},
        frozenset({"csharp"}),
    )

    # Then: both the auxiliary source violation and the auxiliary test-contract violation fire.
    assert any(
        finding.rule_id == "SOURCE_SINGLE_CHARACTER_IDENTIFIER"
        and finding.path == tmp_path / "src/dotnet/Aux/Bad.cs"
        for finding in integrity.source
    )
    assert any("BadTests.cs" in finding and "TEST_NAME" in finding for finding in integrity.tests)


_FAULT_LAYOUTS: dict[str, str] = {
    "non-list": '{"auxiliary_projects":{}}\n',
    "null-auxiliary": '{"auxiliary_projects":null}\n',
    "unknown-kind": (
        '{"auxiliary_projects":[{"kind":"production","path":"src/dotnet/Aux/Aux.csproj"}]}\n'
    ),
    "overlapping-test-root": (
        '{"auxiliary_projects":'
        '[{"kind":"auxiliary_test","path":"src/dotnet/Sample.Tests/Sample.Tests.csproj"}]}\n'
    ),
    "duplicate-auxiliary-test": (
        '{"auxiliary_projects":['
        '{"kind":"auxiliary_test","path":"src/dotnet/Aux.Tests/First.csproj"},'
        '{"kind":"auxiliary_test","path":"src/dotnet/Aux.Tests/Second.csproj"}'
        "]}\n"
    ),
}


@pytest.mark.parametrize(
    ("fault", "match"),
    (
        pytest.param("missing-layout", "missing or not a regular file", id="missing-layout"),
        pytest.param("symlink-layout", "missing or not a regular file", id="symlink-layout"),
        pytest.param("non-list", "must be an array", id="non-list-auxiliary"),
        pytest.param("null-auxiliary", "must be an array", id="null-auxiliary"),
        pytest.param(
            "unknown-kind", "unsupported dotnet auxiliary project kind", id="unknown-kind"
        ),
        pytest.param(
            "overlapping-test-root",
            "duplicate or overlapping auxiliary roots",
            id="overlapping-test-root",
        ),
        pytest.param(
            "duplicate-auxiliary-test",
            "duplicate or overlapping auxiliary roots",
            id="duplicate-auxiliary-test",
        ),
    ),
)
def test_should_fail_closed_when_dotnet_auxiliary_layout_is_invalid(
    tmp_path: Path, fault: str, match: str
) -> None:
    # Given: a registered C# repository with a missing, symlinked, or malformed auxiliary layout.
    (tmp_path / "src/dotnet/Sample").mkdir(parents=True)
    (tmp_path / "src/dotnet/Sample.Tests").mkdir(parents=True)
    (tmp_path / "src/dotnet/Aux.Tests").mkdir(parents=True)
    layout_path = tmp_path / "spec/dotnet-package-layout.json"
    if fault == "symlink-layout":
        target = tmp_path / "other-layout.json"
        target.write_text('{"auxiliary_projects":[]}\n', encoding="utf-8")
        layout_path.parent.mkdir(parents=True)
        layout_path.symlink_to(target)
    elif fault in _FAULT_LAYOUTS:
        layout_path.parent.mkdir(parents=True)
        layout_path.write_text(_FAULT_LAYOUTS[fault], encoding="utf-8")
    component = QualityComponent("dotnet_educational", "compiled", Path("src/dotnet"), {}, _BUDGETS)
    csharp: dict[str, object] = {
        "activation": {"engine_id": "dotnet_educational"},
        "production_roots": ["src/dotnet/Sample"],
        "test_roots": ["src/dotnet/Sample.Tests"],
    }

    # When: auditing registered C# sources and test roots against the defective layout.
    # Then: both helpers fail closed with RegistryError instead of skipping or duplicating roots.
    with pytest.raises(RegistryError, match=match):
        registered_csharp_test_roots(tmp_path, csharp)
    with pytest.raises(RegistryError, match=match):
        audit_registered_csharp(
            tmp_path, {"csharp_dotnet": csharp}, (component,), ("dotnet_educational",)
        )


def test_should_cover_optimized_engine_tests_when_live_registered_csharp_audit_runs() -> None:
    # Given: the live repository registries, coverage denominator, and .NET package layout.
    components = validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    engines = load_engine_ids(_ROOT / "spec/engines.json")
    decision = load_json_object(_ROOT / "spec/decisions/COV-001.json")
    denominator = cast(Mapping[str, object], decision["denominator"])

    # When: registered C# auditing and C# test-contract rules run against the live repository.
    audit = audit_registered_csharp(_ROOT, denominator, components, engines)
    contract_findings = csharp_test_contract_findings(audit.test_paths)

    # Then: optimized engine tests are included in test_paths and pass all test rules.
    engine_tests = _ROOT / "src/dotnet/Kamerton.Optimized.Tests"
    assert any(path.is_relative_to(engine_tests) for path in audit.test_paths)
    assert not contract_findings


def test_should_reject_auxiliary_test_defect_when_csharp_test_contract_checks_run(
    tmp_path: Path,
) -> None:
    # Given: a C# layout declaring an auxiliary_test project containing an invalid test name.
    for relative, content in {
        "src/dotnet/Sample/Clean.cs": "namespace Sample;\npublic sealed class Clean {}\n",
        "src/dotnet/Sample.Tests/CleanTests.cs": (
            "using Xunit;\nnamespace Sample.Tests;\npublic sealed class CleanTests\n{\n"
            "    [Fact]\n    public void ShouldPassWhenClean()\n    {\n"
            "        // Given: clean.\n        // When: run.\n        // Then: ok.\n"
            "        Assert.True(true);\n    }\n}\n"
        ),
        "src/dotnet/Aux.Tests/InvalidTests.cs": (
            "using Xunit;\nnamespace Aux.Tests;\npublic sealed class InvalidTests\n{\n"
            "    [Fact]\n    public void BadMethod()\n    {\n        Assert.True(true);\n    }\n}\n"
        ),
        "spec/dotnet-package-layout.json": (
            '{"auxiliary_projects":'
            '[{"kind":"auxiliary_test","path":"src/dotnet/Aux.Tests/Aux.Tests.csproj"}]}\n'
        ),
    }.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    component = QualityComponent("dotnet_educational", "compiled", Path("src/dotnet"), {}, _BUDGETS)
    denominator: dict[str, object] = {
        "csharp_dotnet": {
            "activation": {"engine_id": "dotnet_educational"},
            "production_roots": ["src/dotnet/Sample"],
            "test_roots": ["src/dotnet/Sample.Tests"],
        },
    }

    # When: registered C# test paths are collected and passed to csharp_test_contract_findings.
    audit = audit_registered_csharp(tmp_path, denominator, (component,), ("dotnet_educational",))
    findings = csharp_test_contract_findings(audit.test_paths)

    # Then: the auxiliary test file is audited and its TEST_NAME contract violation is reported.
    assert any(path.name == "InvalidTests.cs" for path in audit.test_paths)
    assert any("InvalidTests.cs" in item and "TEST_NAME" in item for item in findings)


@dataclass(frozen=True, slots=True)
class _NestedRootCase:
    prod_root: str
    test_root: str
    aux_kind: str
    aux_project: str
    check_test_helper: bool
    match: str


@pytest.mark.parametrize(
    "case",
    (
        pytest.param(
            _NestedRootCase(
                "src/dotnet/Sample",
                "src/dotnet/Sample.Tests",
                "auxiliary_test",
                "src/dotnet/Sample/Sub.Tests/Sub.Tests.csproj",
                False,
                "must be disjoint",
            ),
            id="prod-contains-aux-test",
        ),
        pytest.param(
            _NestedRootCase(
                "src/dotnet/Sample/Sub",
                "src/dotnet/Sample.Tests",
                "auxiliary_test",
                "src/dotnet/Sample/Sample.csproj",
                False,
                "must be disjoint",
            ),
            id="aux-test-contains-prod",
        ),
        pytest.param(
            _NestedRootCase(
                "src/dotnet/Sample",
                "src/dotnet/Sample.Tests",
                "auxiliary",
                "src/dotnet/Sample.Tests/Helper/Helper.csproj",
                False,
                "must be disjoint",
            ),
            id="test-contains-aux-prod",
        ),
        pytest.param(
            _NestedRootCase(
                "src/dotnet/Sample",
                "src/dotnet/Aux/Sub.Tests",
                "auxiliary",
                "src/dotnet/Aux/Aux.csproj",
                False,
                "must be disjoint",
            ),
            id="aux-prod-contains-test",
        ),
        pytest.param(
            _NestedRootCase(
                "src/dotnet/Sample",
                "src/dotnet/Sample.Tests",
                "auxiliary_test",
                "src/dotnet/Sample.Tests/Sub.Tests/Sub.Tests.csproj",
                True,
                "duplicate or overlapping auxiliary roots",
            ),
            id="test-contains-aux-test",
        ),
        pytest.param(
            _NestedRootCase(
                "src/dotnet/Sample",
                "src/dotnet/Sample.Tests/Sub.Tests",
                "auxiliary_test",
                "src/dotnet/Sample.Tests/Sample.Tests.csproj",
                True,
                "duplicate or overlapping auxiliary roots",
            ),
            id="aux-test-contains-test",
        ),
        pytest.param(
            _NestedRootCase(
                "src/dotnet/Sample",
                "src/dotnet/Sample.Tests",
                "auxiliary",
                "src/dotnet/Sample/Helper/Helper.csproj",
                False,
                "duplicate or overlapping auxiliary roots",
            ),
            id="prod-contains-aux-prod",
        ),
    ),
)
def test_should_reject_nested_roots_when_dotnet_roots_contain_each_other(
    tmp_path: Path, case: _NestedRootCase
) -> None:
    # Given: a C# layout whose declared roots nest one another within or across root classes.
    (tmp_path / case.prod_root).mkdir(parents=True, exist_ok=True)
    (tmp_path / case.test_root).mkdir(parents=True, exist_ok=True)
    aux_dir = tmp_path / Path(case.aux_project).parent
    aux_dir.mkdir(parents=True, exist_ok=True)
    (aux_dir / "BadTests.cs").write_text(
        "namespace Sub;\npublic sealed class Bad {}\n", encoding="utf-8"
    )
    layout_path = tmp_path / "spec/dotnet-package-layout.json"
    layout_path.parent.mkdir(parents=True, exist_ok=True)
    layout_path.write_text(
        f'{{"auxiliary_projects":[{{"kind":"{case.aux_kind}","path":"{case.aux_project}"}}]}}\n',
        encoding="utf-8",
    )
    component = QualityComponent("dotnet_educational", "compiled", Path("src/dotnet"), {}, _BUDGETS)
    csharp: dict[str, object] = {
        "activation": {"engine_id": "dotnet_educational"},
        "production_roots": [case.prod_root],
        "test_roots": [case.test_root],
    }

    # When: resolving test roots or running registered C# auditing on the nested layout.
    # Then: ancestor/descendant containment fails closed with RegistryError in both orders.
    if case.check_test_helper:
        with pytest.raises(RegistryError, match=case.match):
            registered_csharp_test_roots(tmp_path, csharp)
    with pytest.raises(RegistryError, match=case.match):
        audit_registered_csharp(
            tmp_path, {"csharp_dotnet": csharp}, (component,), ("dotnet_educational",)
        )
