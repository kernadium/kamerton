"""Extended C# method, interface, operator, and attribute header span detection tests."""

import json
from pathlib import Path

import pytest
from kamerton_quality.csharp.audit import (
    audit_csharp_file,
    audit_registered_csharp,
    csharp_source_spans,
    mask_csharp_non_code,
)
from kamerton_quality.csharp.method_headers import csharp_method_headers
from kamerton_quality.gate_registry import SourceBudgets, validate_quality_registry

_BUDGETS = SourceBudgets(450, 80, 300, 10)
_REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize(
    ("declaration", "expected_name"),
    (
        pytest.param(
            "    private static (int ExitCode, string Stdout) RunSession(int steps)",
            "RunSession",
            id="direct-named-tuple",
        ),
        pytest.param(
            "    private (int ExitCode, string Stdout) RunInstance(int steps)",
            "RunInstance",
            id="single-modifier-tuple",
        ),
        pytest.param(
            "    internal static async Task<(int ExitCode, JsonElement[] Frames)> "
            "RunLiveCyclicSession(int steps)",
            "RunLiveCyclicSession",
            id="task-wrapped-tuple",
        ),
        pytest.param(
            "    public ValueTask<IReadOnlyList<(string Key, (int First, bool Second) Pair)>> "
            "CollectNestedAsync(int count)",
            "CollectNestedAsync",
            id="nested-generic-and-tuple",
        ),
        pytest.param(
            "    internal static Dictionary<string, (int First, int Second)> MapPairs(int count)",
            "MapPairs",
            id="generic-with-tuple-second-arg",
        ),
        pytest.param(
            "    private static (int First, string Second)? TryCompute(int seed)",
            "TryCompute",
            id="nullable-tuple",
        ),
        pytest.param(
            "    private static (int First, string Second)[] CollectAll(int seed)",
            "CollectAll",
            id="array-of-tuples",
        ),
        pytest.param(
            "    private static (\n        int ExitCode,\n        string Stdout\n"
            "    ) RunMultilineTuple(int steps)",
            "RunMultilineTuple",
            id="multiline-direct-tuple",
        ),
        pytest.param(
            "    internal static async Task<(\n        int ExitCode,\n"
            "        JsonElement[] Frames\n    )> RunMultilineTaskTuple(int steps)",
            "RunMultilineTaskTuple",
            id="multiline-task-tuple",
        ),
        pytest.param(
            "    private static (TItem First, TItem Second) PairGeneric<TItem>(TItem seed) "
            "where TItem : struct",
            "PairGeneric",
            id="generic-method-with-where-clause",
        ),
        pytest.param(
            "    public ref readonly (int First, int Second) PeekPair(int index)",
            "PeekPair",
            id="ref-readonly-tuple",
        ),
        pytest.param(
            "    internal static global::System.Threading.Tasks.Task<(int ExitCode, string Output)>"
            " RunQualifiedAsync(int steps)",
            "RunQualifiedAsync",
            id="global-qualified-task-tuple",
        ),
        pytest.param(
            "        (int First, int Second) LocalPair(int seed)",
            "LocalPair",
            id="local-function-tuple",
        ),
        pytest.param(
            "    (int First, int Second) IFoo.Bar(int steps)",
            "Bar",
            id="explicit-interface-tuple",
        ),
        pytest.param(
            "    Task<(int ExitCode, string Output)> "
            "global::System.IRunner<string, (int, int)>.RunAsync<TItem>(TItem steps)",
            "RunAsync",
            id="explicit-generic-interface-task-tuple",
        ),
        pytest.param(
            "    [Pure] public (int First, int Second) ComputePure(int steps)",
            "ComputePure",
            id="same-line-attribute-tuple",
        ),
        pytest.param(
            "    [Pure] [Hot] internal static Task<(int Code, string Out)> "
            "RunInlinedAsync(int steps)",
            "RunInlinedAsync",
            id="multiple-same-line-attributes-task-tuple",
        ),
        pytest.param(
            "    [Pure] (int First, int Second) IFoo.Baz(int steps)",
            "Baz",
            id="same-line-attribute-explicit-interface-tuple",
        ),
        pytest.param(
            "    [Pure] public int ComputeScalar(int steps)",
            "ComputeScalar",
            id="same-line-attribute-scalar",
        ),
        pytest.param(
            "    IEnumerator IEnumerable.GetEnumerator(int steps)",
            "GetEnumerator",
            id="explicit-interface-scalar",
        ),
        pytest.param(
            "    static Dictionary<string, int> IMapper<\n"
            "        string,\n"
            "        int\n"
            "    >.MapValues(int steps)",
            "MapValues",
            id="explicit-multiline-generic-interface-multi-arg-return",
        ),
        pytest.param(
            "    public static bool operator ==(int left, int right)",
            "operator ==",
            id="binary-operator",
        ),
        pytest.param(
            "    public static int operator >>>(int left, int right)",
            "operator >>>",
            id="unsigned-right-shift-operator",
        ),
        pytest.param(
            "    public static implicit operator (int First, int Second)(int steps)",
            "implicit operator",
            id="implicit-conversion-tuple-operator",
        ),
        pytest.param(
            "    public static explicit operator int(int steps)",
            "explicit operator",
            id="explicit-conversion-operator",
        ),
        pytest.param(
            "    public static explicit operator checked int(int steps)",
            "explicit operator checked",
            id="explicit-checked-conversion-operator",
        ),
        pytest.param(
            "    private static ReadOnlyDictionary<string, IOperationContract> Build(int steps)",
            "Build",
            id="multi-arg-generic-return",
        ),
        pytest.param(
            "    private FreshMatrixWriter<TElement, TSemantics> "
            "Allocate<TElement, TSemantics>(int steps)",
            "Allocate",
            id="multi-arg-generic-return-on-generic-method",
        ),
    ),
)
def test_should_reject_oversized_body_when_method_returns_tuple(
    tmp_path: Path, declaration: str, expected_name: str
) -> None:
    # Given: An extended C# method, interface, operator, or attributed header exceeds 80 code lines.
    body_lines = "".join("        int accumulator = steps + 1;\n" for _ in range(79))
    source = (
        "public static class TupleHolder\n{\n"
        + declaration
        + "\n    {\n"
        + body_lines
        + "        return default;\n    }\n}\n"
    )
    path = tmp_path / "TupleHolder.cs"
    path.write_text(source, encoding="utf-8")
    # When: The C# source auditor parses spans and applies the registered function ceiling.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: Function size fires with the actual method name rather than escaping or mis-naming.
    assert [finding.rule_id for finding in findings] == ["SOURCE_FUNCTION_SIZE"]
    assert f"function {expected_name!r}" in findings[0].message


def test_should_enforce_exact_size_boundary_when_method_returns_task_tuple(tmp_path: Path) -> None:
    # Given: A Task-tuple method right at the 80-code-line budget vs one line over.
    header = (
        "public static class BoundaryHolder\n{\n"
        "    internal static async Task<(int ExitCode, string Output)> ExecuteAsync(int count)\n"
        "    {\n"
    )
    tail = "        return (count, string.Empty);\n    }\n}\n"
    at_limit = tmp_path / "AtLimit.cs"
    over_limit = tmp_path / "OverLimit.cs"
    # Header signature + '{' + return + '}' = 4 code lines; 76 statements -> 80, 77 -> 81.
    at_limit.write_text(header + "        count += 1;\n" * 76 + tail, encoding="utf-8")
    over_limit.write_text(header + "        count += 1;\n" * 77 + tail, encoding="utf-8")
    # When: Both files run through the production C# file auditor.
    at_limit_findings = audit_csharp_file(at_limit, _BUDGETS)
    over_limit_findings = audit_csharp_file(over_limit, _BUDGETS)
    # Then: Exactly 80 code lines passes and 81 code lines fires SOURCE_FUNCTION_SIZE.
    assert at_limit_findings == []
    assert [finding.rule_id for finding in over_limit_findings] == ["SOURCE_FUNCTION_SIZE"]
    assert "function 'ExecuteAsync' has 81 code lines" in over_limit_findings[0].message


def test_should_reject_high_complexity_when_method_returns_tuple(tmp_path: Path) -> None:
    # Given: A short tuple-returning method with 11 branches (complexity 12 > budget 10).
    branches = "".join(
        f"        if (value == {index}) return ({index}, true);\n" for index in range(11)
    )
    source = (
        "public static class BranchHolder\n{\n"
        "    internal static (int Code, bool Flag) Classify(int value)\n    {\n"
        + branches
        + "        return (0, false);\n    }\n}\n"
    )
    path = tmp_path / "BranchHolder.cs"
    path.write_text(source, encoding="utf-8")
    # When: The C# auditor checks complexity on the detected tuple-return method span.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: SOURCE_COMPLEXITY fires on Classify with the exact measured complexity.
    assert [finding.rule_id for finding in findings] == ["SOURCE_COMPLEXITY"]
    assert "function 'Classify' complexity is 12; budget is 10" in findings[0].message


def test_should_report_real_method_name_when_tuple_method_is_expression_bodied() -> None:
    # Given: An expression-bodied static method returning a named tuple.
    source = (
        "public static class PairFactory\n{\n"
        "    private static (int First, int Second) MakePair(int seed) => (seed, seed + 1);\n"
        "}\n"
    )
    # When: C# spans are extracted from the masked source.
    spans = csharp_source_spans(mask_csharp_non_code(source))
    # Then: MakePair is recorded under its actual identifier, never under the static modifier.
    assert [(span.kind, span.name) for span in spans] == [
        ("class", "PairFactory"),
        ("function", "MakePair"),
    ]


def test_should_ignore_casts_deconstructions_and_records_when_scanning_tuple_headers() -> None:
    # Given: C# syntax containing parentheses that are casts, deconstructions, or record headers.
    source = (
        "public record PairRecord(int First, int Second);\n"
        "public static class Caller\n{\n"
        "    public static void Invoke(int seed)\n    {\n"
        "        float castTight = (float)Compute(seed);\n"
        "        float castSpaced = (float) Compute(seed);\n"
        "        (int first, int second) = BuildPair(seed);\n"
        "        if (first > 0 && second > 0) Consume(castTight, castSpaced);\n"
        "        await RunAsync(seed);\n"
        "        if (seed < 0) throw InvalidSeed(seed);\n"
        "        return Finish(seed);\n"
        "    }\n"
        "}\n"
    )
    # When: C# source spans scan the masked source.
    spans = csharp_source_spans(mask_csharp_non_code(source))
    # Then: Only the real types and the Invoke method appear; no cast or deconstruction matches.
    assert [(span.kind, span.name) for span in spans] == [
        ("class", "PairRecord"),
        ("class", "Caller"),
        ("function", "Invoke"),
    ]


def test_should_ignore_tuple_fields_properties_and_delegates_when_scanning_spans() -> None:
    # Given: Non-method tuple declarations with modifiers that precede a tuple type.
    source = (
        "public class TupleMembers\n{\n"
        "    private readonly (string Name, string Version)[] extraToolchain = [];\n"
        "    private static (int First, int Second) StaticPair = (1, 2);\n"
        "    private protected static (int First, int Second) GuardedPair = (3, 4);\n"
        "    private static (int First, int Second) PairProperty { get { return (1, 2); } }\n"
        "    private delegate (int First, int Second) PairCallback(int seed);\n"
        "}\n"
    )
    # When: C# source spans scan the masked class declaration.
    spans = csharp_source_spans(mask_csharp_non_code(source))
    # Then: Only the enclosing class appears; no modifier or keyword becomes a fake function.
    assert [(span.kind, span.name) for span in spans] == [("class", "TupleMembers")]


def test_should_ignore_malformed_or_non_declaration_tuple_syntax_when_scanning_spans() -> None:
    # Given: Malformed header fragments rejected by header scanning and non-declaration/incomplete
    # syntax that must produce zero function spans even with the completeness fallback active.
    malformed_headers = (
        "(int First; int Second) Broken(int seed) {}\n",
        "Task<(int First; int Second)> Broken(int seed) {}\n",
        "Task<(int First, int Second])> Mismatched(int seed) {}\n",
        "Task<(int First, int Second) Unclosed",
        "Task<(int Single)> NotATuple(int seed) {}\n",
        "(alpha > beta, gamma < delta, epsilon) Fake(int seed) {}\n",
        "Foo<(alpha > beta, gamma < delta, epsilon)> Fake(int seed) {}\n",
        "(int First, int Second)[0] Indexed(int seed) {}\n",
        "global::123<(int First, int Second)> BadAlias(int seed) {}\n",
        "Outer..Inner<(int First, int Second)> BadMember(int seed) {}\n",
        "(int First, int Second) BadGeneric<T(int seed) {}\n",
        "[UnclosedAttr public (int First, int Second) Broken(int seed) {}\n",
        "(int First, int Second) global::123.Bar(int seed) {}\n",
        "(int First, int Second) IFoo..Bar(int seed) {}\n",
        "(int First, int Second) IFoo.return(int seed) {}\n",
        "(int First, int Second) IFoo<int>Tail(int seed) {}\n",
        "(int First, int Second) EndAtName",
        "(int First, int Second)[]",
        "Task<(int First, int Second)>",
        "public static implicit NotOperator (int First, int Second)(int seed) {}\n",
        "public static implicit operator 123(int seed) {}\n",
        "public static implicit operator int;\n",
        "public static bool operator ?(int left, int right) {}\n",
        "public static bool operator ==;\n",
        "public static ",
        "public",
    )
    non_declaration_spans = (
        "(int First, int Second) Assigned(int seed) = default;\n",
        "public Foo(int seed) : base(seed\n",
        "public (int First, int Second) WhereUnfinished<TItem>(TItem seed) where TItem : struct\n",
        "public (int First, int Second) TailEof(int seed)",
        "public void UnclosedParen(int seed",
        "[UnclosedAttr\n    (int seed) {}\n",
        "Call(delegate(int seed) {});\n",
        "return new Pair(seed) { Value = 1 };\n",
        "(int seed) {}\n",
        "case Pair(int count) { Length: 1 }:\n",
        "value switch { Pair(int count) { Length: 1 } => count, _ => 0 };\n",
        "value switch { Pair(int count) { Length: 1 } when count > 0 => count, _ => 0 };\n",
        "futuremod BrokenBody(int seed) {\n",
        "public static ",
    )
    # When: Malformed headers run through csharp_method_headers and non-declarations through spans.
    observed_headers = [
        csharp_method_headers(mask_csharp_non_code(item)) for item in malformed_headers
    ]
    observed_spans = [
        [
            span
            for span in csharp_source_spans(mask_csharp_non_code(item))
            if span.kind == "function"
        ]
        for item in non_declaration_spans
    ]
    # Then: Neither malformed headers nor non-declaration/incomplete fragments produce matches.
    assert all(not headers for headers in observed_headers)
    assert all(not spans for spans in observed_spans)


def test_should_measure_attributed_and_lambda_base_constructors_when_oversized(
    tmp_path: Path,
) -> None:
    # Given: An attributed constructor and a constructor whose : base(...) holds a lambda.
    body = "        int count = seed + 1;\n" * 79
    attributed = tmp_path / "AttributedCtor.cs"
    attributed.write_text(
        "public class AttributedCtor\n{\n"
        "    [Pure] public AttributedCtor(int seed)\n"
        f"    {{\n{body}    }}\n}}\n",
        encoding="utf-8",
    )
    static_attributed = tmp_path / "StaticAttributedCtor.cs"
    static_attributed.write_text(
        "public class StaticAttributedCtor\n{\n"
        "    [Pure] static StaticAttributedCtor()\n"
        f"    {{\n        int seed = 0;\n{body}    }}\n}}\n",
        encoding="utf-8",
    )
    plain_static = tmp_path / "PlainStaticCtor.cs"
    plain_static.write_text(
        "public class PlainStaticCtor\n{\n"
        "    static PlainStaticCtor()\n"
        f"    {{\n        int seed = 0;\n{body}    }}\n}}\n",
        encoding="utf-8",
    )
    lambda_base = tmp_path / "LambdaBaseCtor.cs"
    lambda_base.write_text(
        "public class LambdaBaseCtor : BaseType\n{\n"
        "    internal LambdaBaseCtor(int seed)\n"
        "        : base(index => index + seed)\n"
        f"    {{\n{body}    }}\n}}\n",
        encoding="utf-8",
    )
    # When: The C# auditor measures all four constructors against the 80-code-line ceiling.
    attr_findings = audit_csharp_file(attributed, _BUDGETS)
    static_findings = audit_csharp_file(static_attributed, _BUDGETS)
    plain_static_findings = audit_csharp_file(plain_static, _BUDGETS)
    base_findings = audit_csharp_file(lambda_base, _BUDGETS)
    # Then: Every oversized constructor fires SOURCE_FUNCTION_SIZE without truncation.
    assert [finding.rule_id for finding in attr_findings] == ["SOURCE_FUNCTION_SIZE"]
    assert "function 'AttributedCtor'" in attr_findings[0].message
    assert [finding.rule_id for finding in static_findings] == ["SOURCE_FUNCTION_SIZE"]
    assert "function 'StaticAttributedCtor'" in static_findings[0].message
    assert [finding.rule_id for finding in plain_static_findings] == ["SOURCE_FUNCTION_SIZE"]
    assert "function 'PlainStaticCtor'" in plain_static_findings[0].message
    assert [finding.rule_id for finding in base_findings] == ["SOURCE_FUNCTION_SIZE"]
    assert "function 'LambdaBaseCtor'" in base_findings[0].message


def test_should_measure_unknown_member_shapes_when_completeness_fallback_runs(
    tmp_path: Path,
) -> None:
    # Given: Block-bodied member shapes outside the explicit header grammar (destructor with an
    # attribute containing '=', an unrecognized modifier, and a non-identifier fallback prefix).
    body = "        int count = seed + 1;\n" * 79
    destructor = tmp_path / "DestructorHolder.cs"
    destructor.write_text(
        "public class DestructorHolder\n{\n"
        '    [Obsolete(Message = "x")]\n'
        "    ~DestructorHolder()\n"
        f"    {{\n        int seed = 0;\n{body}    }}\n}}\n",
        encoding="utf-8",
    )
    unknown_modifier = tmp_path / "UnknownModifierHolder.cs"
    unknown_modifier.write_text(
        "public class UnknownModifierHolder\n{\n"
        "    futuremod CustomReturn WeirdMethod(int seed)\n"
        f"    {{\n{body}    }}\n}}\n",
        encoding="utf-8",
    )
    symbolic_prefix = tmp_path / "SymbolicPrefixHolder.cs"
    symbolic_prefix.write_text(
        "public class SymbolicPrefixHolder\n{\n"
        "    futuremod ! (int seed)\n"
        f"    {{\n{body}    }}\n}}\n",
        encoding="utf-8",
    )
    # When: The C# auditor measures all three files against the 80-code-line ceiling.
    dtor_findings = audit_csharp_file(destructor, _BUDGETS)
    mod_findings = audit_csharp_file(unknown_modifier, _BUDGETS)
    sym_findings = audit_csharp_file(symbolic_prefix, _BUDGETS)
    # Then: None escapes measurement; every oversized block fires SOURCE_FUNCTION_SIZE.
    assert [finding.rule_id for finding in dtor_findings] == ["SOURCE_FUNCTION_SIZE"]
    assert "function '~DestructorHolder'" in dtor_findings[0].message
    assert [finding.rule_id for finding in mod_findings] == ["SOURCE_FUNCTION_SIZE"]
    assert "function 'WeirdMethod'" in mod_findings[0].message
    assert [finding.rule_id for finding in sym_findings] == ["SOURCE_FUNCTION_SIZE"]
    assert "function '<member>'" in sym_findings[0].message


def test_should_keep_registered_dotnet_tree_clean_when_tuple_methods_are_audited() -> None:
    # Given: The live repository quality registry and COV-001 C# denominator.
    decision = json.loads((_REPO_ROOT / "spec/decisions/COV-001.json").read_text(encoding="utf-8"))
    components = validate_quality_registry(_REPO_ROOT / "spec/quality-gates.json", _REPO_ROOT)
    engine_ids = tuple(component.component_id for component in components)
    # When: The registered C# audit runs across all live production and test files.
    result = audit_registered_csharp(_REPO_ROOT, decision["denominator"], components, engine_ids)
    # Then: Every registered C# file passes with zero findings.
    assert result.findings == ()
    assert result.production_paths
    assert result.test_paths
