"""Positive and firing controls for the existing Julia source-budget adapter."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
import rfc8785
from kamerton_quality import decision_commands
from kamerton_quality.checker_controls import checker_mutations
from kamerton_quality.coverage_execution import coverage_environment, coverage_environment_hosts
from kamerton_quality.csharp.audit import RegisteredCSharpAudit
from kamerton_quality.gate_registry import QualityComponent, RegistryError, SourceBudgets
from kamerton_quality.source_audit import source_audit_julia
from kamerton_quality.source_audit.source_audit_julia import (
    audit_julia_file,
    audit_registered_julia,
)
from kamerton_quality.source_audit.source_budget_controls import CEILINGS, budget_fixture
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipEntry,
    SourceOwnershipError,
    owner_for_path,
)
from kamerton_quality.test_contracts import julia_test_contract
from kamerton_quality.test_contracts.mutation_spec_test_contract import JULIA_TEST_CONTROL_SOURCE

_BUDGETS = SourceBudgets(450, 80, 300, 10)


def test_should_keep_code_positions_when_native_docs_imports_and_used_strings_differ(
    tmp_path: Path,
) -> None:
    # Given: Native documentation wraps real declarations, while used strings carry blank lines.
    path = tmp_path / "unevaluated.jl"
    path.write_text(
        'using Base64: base64encode,\n    base64decode\n"""type documentation"""\n'
        'struct Readable\n    """field documentation"""\n    value::Int\nend\n'
        '"""function documentation"""\nfunction observe(values)\n    # explanation\n'
        '    text = """used\n\n# payload\n    """\n    return text, values\nend\n'
        'include("must-not-execute.jl")\n'
    )
    positions: dict[Path, tuple[int, ...]] = {}
    # When: The existing native parser emits a separate code map without evaluating the file.
    spans, failures = source_audit_julia._parsed_spans((path,), code_lines=positions)
    # Then: Native doc/import boundaries exclude only prose; used strings and include calls count.
    assert failures == ()
    assert positions[path] == (4, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17)
    assert [(span.line_number, span.line_count) for span in spans[path]] == [(4, 4), (9, 8)]


@pytest.mark.parametrize(
    ("rule", "extra"),
    (
        pytest.param("SOURCE_MODULE_SIZE", 0, id="documented-file-at-ceiling"),
        pytest.param("SOURCE_MODULE_SIZE", 1, id="file-one-code-line-over"),
        pytest.param("SOURCE_CLASS_SIZE", 0, id="documented-type-at-ceiling"),
        pytest.param("SOURCE_CLASS_SIZE", 1, id="type-one-code-line-over"),
    ),
)
def test_should_count_only_code_when_julia_documentation_pads_a_ceiling(
    tmp_path: Path, rule: str, extra: int
) -> None:
    # Given: Code at its ceiling plus `extra`, each line padded by a comment and a blank line.
    padding = "    # explanation\n\n"
    if rule == "SOURCE_MODULE_SIZE":
        code = "".join(
            f"value_{index} = {index}\n{padding}" for index in range(_BUDGETS.source_lines + extra)
        )
    else:
        fields = _BUDGETS.class_lines - 2 + extra
        code = (
            '"""Type documentation."""\nstruct Padded\n'
            + "".join(f"    field_{index}::Int\n{padding}" for index in range(fields))
            + "end\n"
        )
    path = tmp_path / "padded.jl"
    path.write_text("using Base64: base64encode,\n    base64decode\n" + code, encoding="utf-8")
    # When: The native parser's code positions measure the unchanged ceilings.
    findings = audit_julia_file(path, _BUDGETS)
    # Then: Imports, documentation, comments and blank lines never count; one code line fires.
    assert [finding.rule_id for finding in findings] == ([rule] if extra else [])


@pytest.mark.parametrize(
    "record",
    (
        pytest.param("1\tcomplete\n", id="missing-code-map"),
        pytest.param("1\tcode\t2,1\n", id="unordered-code-map"),
        pytest.param("1\tcode\t1,1\n", id="duplicate-code-line"),
        pytest.param("1\tcode\t0\n", id="invalid-code-line"),
    ),
)
def test_should_refuse_missing_or_invalid_positions_when_parser_reports_a_code_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record: str,
) -> None:
    # Given: The parser result is deliberately malformed, not a substituted runtime observation.
    path = tmp_path / "source.jl"
    path.write_text("value_name = 1\n")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=Mock(stdout=record)))
    # When: The actual record reader validates the source's code-position evidence.
    # Then: A missing or malformed map cannot become a zero-size green result.
    with pytest.raises(RegistryError, match="invalid Julia source parser output"):
        source_audit_julia._parsed_spans((path,))


def test_should_use_selected_runtime_when_both_native_adapters_have_closed_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the actual selected host, a staged locator and the admitted depot projection.
    root = Path(__file__).resolve().parents[4]
    hosts = tuple(
        Path(coverage_environment_hosts.selected_test_executable(root, name))
        for name in ("julia", "git")
    )
    runner = {
        "PATH": ":".join(str(host.parent) for host in hosts),
        "KAMERTON_SOURCE_COMMIT": "a" * 40,
        "KAMERTON_SOURCE_TREE": "b" * 40,
    }
    depot = tmp_path / "depot"
    depot.mkdir()
    runner["JULIA_DEPOT_PATH"] = str(depot)
    coverage_environment.stage_test_git_executable(tmp_path, runner)
    host, child = coverage_environment.julia_native_child({"PATH": ""}, runner)
    parser = tmp_path / "src/julia/Kamerton/source_audit.jl"
    parser.parent.mkdir(parents=True)
    shutil.copyfile(source_audit_julia._PARSER, parser)
    monkeypatch.setattr(source_audit_julia, "_PARSER", parser)
    monkeypatch.setattr(
        julia_test_contract, "__file__", str(tmp_path / "tools/quality/src/pkg/sub/a.py")
    )
    for name, value in child.items():
        monkeypatch.setenv(name, value)
    path = tmp_path / "control.jl"
    path.write_text(JULIA_TEST_CONTROL_SOURCE, encoding="utf-8")
    # When: both real parse-only adapters execute with no host available through PATH.
    spans, failures = source_audit_julia._parsed_spans((path,))
    findings = julia_test_contract.julia_test_contract_findings((path,))
    observed = subprocess.run(
        [
            str(host),
            "--startup-file=no",
            "--project=@stdlib",
            "-e",
            'using Base64; print(join(DEPOT_PATH, ":")); print("\\n"); print(join(LOAD_PATH, ":"))',
        ],
        env=child,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    # Then: native completions and package loading use the selected depot, without opening PATH.
    assert set(spans) == {path} and not failures and not findings
    assert observed.stdout == str(depot.resolve()) + "\n@:@stdlib"
    assert child["PATH"] == ""


@pytest.mark.parametrize(
    ("mutation", "reason"),
    (
        ("field", "^staged test tools locator schema differs"),
        ("relative", "^staged test tools host is not a resolved executable"),
        ("missing", "^staged julia locator is absent"),
        ("non-executable", "^staged test tools host is not a resolved executable"),
        ("symlink", "^staged test tools host is not a resolved executable"),
    ),
    ids=("field", "relative", "missing", "non-executable", "symlink"),
)
def test_should_refuse_locator_when_selected_runtime_identity_is_invalid(
    tmp_path: Path, mutation: str, reason: str
) -> None:
    # Given: a locally staged executable locator with one malformed field or host.
    host = tmp_path / "julia"
    host.write_bytes(b"host")
    host.chmod(0o700)
    receipt = tmp_path / "build/coverage/tmp/test-tools.json"
    receipt.parent.mkdir(parents=True)
    tools = {
        "schema": "kamerton.coverage-test-tools/v1",
        "git_executable": str(host),
        "julia_executable": str(host),
    }
    if mutation == "field":
        tools["environment"] = "injected"
    elif mutation == "relative":
        tools["julia_executable"] = "julia"
    elif mutation == "missing":
        del tools["julia_executable"]
    elif mutation == "non-executable":
        host.chmod(0o600)
    else:
        link = tmp_path / "alias"
        link.symlink_to(host)
        tools["julia_executable"] = str(link)
    receipt.write_bytes(rfc8785.dumps(tools))
    # When: a closed adapter requests only the selected Julia host.
    # Then: malformed shape or identity cannot inject an alternate host/environment.
    with pytest.raises(RegistryError, match=reason) as refused:
        coverage_environment_hosts.staged_test_executable(tmp_path, "julia")
    assert "non-waivable" in str(refused.value)


def test_should_pass_when_julia_source_is_inside_each_selected_budget(tmp_path: Path) -> None:
    # Given: a type and short-form method inside the unchanged source budgets.
    path = tmp_path / "control.jl"
    path.write_text(checker_mutations._JULIA_SOURCE_CONTROL, encoding="utf-8")
    # When: the pinned native parser visits the source without evaluating it.
    findings = audit_julia_file(path, _BUDGETS)
    # Then: no budget finding is reported.
    assert findings == []


@pytest.mark.parametrize(
    "rule",
    tuple(CEILINGS),
    ids=("module", "function", "type", "complexity"),
)
def test_should_fire_existing_mutation_when_julia_budget_is_exceeded(
    tmp_path: Path, rule: str
) -> None:
    # Given: the existing cross-language source mutation and its Julia firing fixture.
    path = tmp_path / "mutation.jl"
    path.write_text(budget_fixture("julia", rule, _BUDGETS), encoding="utf-8")
    # When: the Julia adapter and existing mutation entry both execute.
    findings = audit_julia_file(path, _BUDGETS)
    observed = checker_mutations._source_mutation(rule, tmp_path, julia_active=True)
    # Then: the exact existing rule fires, including the Python/Rust companion controls.
    assert {finding.rule_id for finding in findings} == {rule}
    assert observed == rule


def test_should_ignore_fake_keywords_when_strings_comments_and_index_end_are_parsed(
    tmp_path: Path,
) -> None:
    # Given: Julia literals, nested comments and an index end that are not function terminators.
    path = tmp_path / "syntax.jl"
    path.write_text(
        "function observe(values)\n    #= function fake() #= end =# end =#\n"
        '    text = """if while function end"""\n'
        "    return values[end], text\nend\n",
        encoding="utf-8",
    )
    # When: physical spans stay five lines, but the four real code lines determine size.
    within = audit_julia_file(path, SourceBudgets(450, 4, 300, 10))
    exceeded = audit_julia_file(path, SourceBudgets(450, 3, 300, 10))
    # Then: only the real method can exceed the boundary; quoted keywords add no branches.
    assert within == []
    assert [finding.rule_id for finding in exceeded] == ["SOURCE_FUNCTION_SIZE"]


def test_should_distinguish_nested_functions_when_outer_complexity_is_measured(
    tmp_path: Path,
) -> None:
    # Given: a do-block owns a branch independently of its surrounding method.
    path = tmp_path / "nested.jl"
    path.write_text(
        "function observe(values)\n    map(values) do value\n"
        "        value > 0 ? value : -value\n    end\nend\n",
        encoding="utf-8",
    )
    # When: the branch budget admits the outer method but rejects the nested function.
    findings = audit_julia_file(path, SourceBudgets(450, 80, 300, 1))
    nested_function_line = 2
    # Then: the nested function is measured rather than hidden or charged to its parent.
    assert len(findings) == 1
    assert findings[0].rule_id == "SOURCE_COMPLEXITY"
    assert findings[0].line_number == nested_function_line


def test_should_not_execute_source_when_native_syntax_is_audited(tmp_path: Path) -> None:
    # Given: valid source whose top-level execution would fail.
    path = tmp_path / "unevaluated.jl"
    path.write_text('error("audited source must not execute")\nvalue = 1\n', encoding="utf-8")
    # When: the native parser inspects that source.
    findings = audit_julia_file(path, _BUDGETS)
    # Then: parsing succeeds without evaluating the failing expression.
    assert findings == []


def test_should_refuse_incomplete_syntax_when_julia_parser_rejects_source(tmp_path: Path) -> None:
    # Given: a function with no terminating end.
    path = tmp_path / "malformed.jl"
    path.write_text("function unfinished(value)\n    return value\n", encoding="utf-8")
    # When: the actual Julia parser encounters the malformed source.
    findings = audit_julia_file(path, _BUDGETS)
    # Then: syntax refusal is explicit, never a zero-budget pass.
    assert [finding.rule_id for finding in findings] == ["SOURCE_JULIA_SYNTAX"]


def test_should_preserve_other_languages_when_no_julia_component_is_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: only another language's component and an unavailable Julia parser.
    component = QualityComponent("other", "compiled", Path("src/rust"), {}, _BUDGETS)
    parser = Mock(side_effect=AssertionError("inactive Julia must not launch"))
    monkeypatch.setattr(source_audit_julia, "_parsed_spans", parser)
    # When: the ordinary dispatcher asks for Julia findings.
    audit = audit_registered_julia(Path(), (component,))
    # Then: installed non-Julia behavior does not acquire a Julia runtime dependency.
    assert audit.component_ids == () and audit.source_paths == () and audit.findings == ()
    parser.assert_not_called()


def test_should_retain_shared_source_once_when_two_julia_components_use_one_package(
    tmp_path: Path,
) -> None:
    # Given: two private candidate identities sharing the same Julia source and budgets.
    root = tmp_path / "src/julia/package"
    root.mkdir(parents=True)
    path = root / "source.jl"
    path.write_text(budget_fixture("julia", "SOURCE_MODULE_SIZE", _BUDGETS), encoding="utf-8")
    components = tuple(
        QualityComponent(name, "compiled", Path("src/julia/package"), {}, _BUDGETS)
        for name in ("candidate_trace", "candidate_eager")
    )
    # When: the registered adapter examines the common physical source inventory.
    audit = audit_registered_julia(tmp_path, components)
    # Then: both identities remain visible without duplicating the same source finding.
    assert audit.component_ids == ("candidate_trace", "candidate_eager")
    assert audit.source_paths == (path,)
    assert [finding.rule_id for finding in audit.findings] == ["SOURCE_MODULE_SIZE"]


def test_should_fail_closed_when_parser_omits_a_source_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a source path and an incomplete native-parser result.
    path = tmp_path / "source.jl"
    path.write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda _name: "julia")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=Mock(stdout="")))
    # When: the source adapter consumes the incomplete inventory.
    # Then: missing parser evidence is a registry failure, not an empty green report.
    with pytest.raises(RegistryError, match="omitted a requested source"):
        audit_julia_file(path, _BUDGETS)


def test_should_count_each_iteration_and_filter_when_comprehensions_are_audited(
    tmp_path: Path,
) -> None:
    # Given: a short-form method containing two loops and one predicate filter.
    path = tmp_path / "comprehension.jl"
    path.write_text(
        "observe(values) = [first + second for first in values, second in values if first > 0]\n",
        encoding="utf-8",
    )
    # When: the complexity budget is one below the actual four-path count.
    findings = audit_julia_file(path, SourceBudgets(450, 80, 300, 3))
    # Then: comprehension syntax cannot hide control-flow complexity from the existing rule.
    assert [finding.rule_id for finding in findings] == ["SOURCE_COMPLEXITY"]


def test_should_count_short_circuit_paths_when_julia_guard_syntax_is_audited(
    tmp_path: Path,
) -> None:
    # Given: a Julia guard with two independently short-circuiting boolean operators.
    path = tmp_path / "guards.jl"
    path.write_text(
        'observe(value) = value > 0 && value < 10 || error("range")\n', encoding="utf-8"
    )
    # When: the same operator-inclusive McCabe convention as the installed Rust adapter is used.
    admitted = audit_julia_file(path, SourceBudgets(450, 80, 300, 3))
    exceeded = audit_julia_file(path, SourceBudgets(450, 80, 300, 2))
    # Then: the base path and both guards count, but no literal text adds another path.
    assert admitted == []
    assert [finding.rule_id for finding in exceeded] == ["SOURCE_COMPLEXITY"]


def test_should_ignore_membership_calls_when_only_iteration_bindings_add_paths(
    tmp_path: Path,
) -> None:
    # Given: a membership predicate is data evaluation, not a loop binding.
    path = tmp_path / "membership.jl"
    path.write_text("observe(value) = value in (1, 2)\n", encoding="utf-8")
    # When: the native parser distinguishes an ordinary call from iteration syntax.
    findings = audit_julia_file(path, SourceBudgets(450, 80, 300, 1))
    # Then: the branch-free method owns only its base path.
    assert findings == []


def test_should_measure_local_method_independently_when_nested_branches_are_present(
    tmp_path: Path,
) -> None:
    # Given: a local method with two branches inside an otherwise branch-free outer method.
    path = tmp_path / "local_method.jl"
    path.write_text(
        "function observe(value)\n    function nested(value)\n"
        "        if value > 0\n            return value\n"
        "        elseif value == 0\n            return 0\n        end\n"
        "        return -value\n    end\n    return nested(value)\nend\n",
        encoding="utf-8",
    )
    # When: exact spans and own-body complexity are consumed from the native parser.
    spans, failures = source_audit_julia._parsed_spans((path,))
    # Then: outer span includes its source body, while only the local method owns its branches.
    assert failures == ()
    assert [(span.line_number, span.line_count, span.complexity) for span in spans[path]] == [
        (1, 11, 1),
        (2, 8, 3),
    ]


@pytest.mark.parametrize(
    ("directory", "oversized", "expected_rule"),
    (
        ("", False, None),
        ("", True, "SOURCE_MODULE_SIZE"),
        ("test", False, None),
        ("test", True, "SOURCE_MODULE_SIZE"),
        ("unclassified", False, "OWN105"),
        ("other/test", False, "OWN105"),
    ),
    ids=(
        "positive",
        "mutation",
        "declared_test",
        "oversized_test",
        "unknown_production",
        "unlisted_test",
    ),
)
def test_should_apply_julia_budgets_when_existing_source_dispatcher_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
    oversized: bool,
    expected_rule: str | None,
) -> None:
    # Given: an isolated candidate registration consumed by the existing source command.
    relative = Path("src/julia/package")
    root = tmp_path / relative
    root.mkdir(parents=True)
    source = root / directory / "source.jl"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        budget_fixture("julia", "SOURCE_MODULE_SIZE", _BUDGETS)
        if oversized
        else checker_mutations._JULIA_SOURCE_CONTROL,
        encoding="utf-8",
    )
    component = QualityComponent("candidate_trace", "compiled", relative, {}, _BUDGETS)
    monkeypatch.setattr(decision_commands, "validate_quality_registry", lambda *_: (component,))
    decision = {
        "denominator": {
            "python": {"production_roots": [], "test_roots": []},
            "julia": {"test_roots": [(relative / "test").as_posix()]},
        }
    }
    monkeypatch.setattr(decision_commands, "load_json_object", lambda *_: decision)
    approved = Mock(return_value=decision)
    monkeypatch.setattr(decision_commands, "load_coverage_decision", approved)
    monkeypatch.setattr(decision_commands, "load_engine_ids", lambda *_: ("candidate_trace",))
    monkeypatch.setattr(
        decision_commands,
        "audit_registered_csharp",
        lambda *_: RegisteredCSharpAudit("", (), (), ()),
    )
    owners: list[str] = []

    def tracked_owner(path: str, entries: tuple[SourceOwnershipEntry, ...]) -> str:
        owners.append(path)
        return owner_for_path(path, entries)

    monkeypatch.setattr(
        decision_commands,
        "load_source_ownership",
        lambda *_: (SourceOwnershipEntry((relative / "source.jl").as_posix(), "shared"),),
    )
    monkeypatch.setattr(decision_commands, "owner_for_path", tracked_owner)
    # When: the existing source-domain entry executes the actual Julia parser.
    if expected_rule:
        with pytest.raises(
            RegistryError if oversized else SourceOwnershipError, match=expected_rule
        ):
            decision_commands._run_source_domain(tmp_path)
    else:
        decision_commands._run_source_domain(tmp_path)
    # Then: only declared tests omit production ownership, never their complete source census.
    assert owners == (
        [] if oversized or directory == "test" else [source.relative_to(tmp_path).as_posix()]
    )
    assert source in source_audit_julia.julia_source_paths((root,))
    assert approved.call_count == (0 if oversized else 1)
    assert julia_test_contract.julia_test_paths((source,)) == (
        (source,) if "test" in source.parts else ()
    )


def test_should_use_julia_firing_fixture_when_existing_mutation_entry_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an isolated Julia candidate row, without installing protected registration files.
    component = QualityComponent("candidate_eager", "compiled", Path("src/julia"), {}, _BUDGETS)
    monkeypatch.setattr(checker_mutations, "load_quality_components", lambda *_: (component,))
    # When: the existing built-in source mutation entry executes all language companions.
    observed = checker_mutations.execute_builtin_mutation(tmp_path, "SOURCE_COMPLEXITY", tmp_path)
    # Then: the Julia fixture is present and the exact registered rule fires.
    assert (tmp_path / "julia_SOURCE_COMPLEXITY.jl").is_file()
    assert observed == "SOURCE_COMPLEXITY"
