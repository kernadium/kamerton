"""Known-list controls use synthetic provenance; no fixture is an actual architecture baseline."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.architecture_edges import architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_fixtures import (
    RUST_ROOT,
    write_known_good_fixture,
)
from kamerton_quality.architecture_edges.architecture_edges_model import (
    ArchitectureEdgeError,
    DependencyTarget,
    EdgeFinding,
)
from kamerton_quality.architecture_edges.architecture_edges_ratchet import (
    BASELINE_PATH,
    FindingIdentity,
    baseline_document,
    compare_baseline,
    finding_identity,
    load_baseline,
)

_REPOSITORY = Path(__file__).resolve().parents[4]
_DISTINCT_DEPENDENCY_COUNT = 2
_REPLACEMENT_DIFFERENCE_COUNT = 2


def _finding() -> EdgeFinding:
    return EdgeFinding(
        "ARCH_EDGE_FORBIDDEN",
        "src/rust/example.rs",
        1,
        "human diagnostic",
        "kernels",
        DependencyTarget("role", "crate::runner::Runner", "runner"),
    )


def _identity() -> FindingIdentity:
    return finding_identity("rust_educational", "rust", _finding())


def _document() -> dict[str, Any]:
    return cast(dict[str, Any], baseline_document([_identity()], "b" * 40))


def _write(path: Path, document: object) -> None:
    path.write_text(json.dumps(document), encoding="utf-8")


def test_should_preserve_identity_when_only_line_and_diagnostic_change() -> None:
    # Given: one typed finding with a changed presentation, not a changed dependency.
    original = _finding()
    moved = replace(original, line=99, message="reworded diagnostic")
    # When: both findings become the ratchet's typed keys.
    identities = [finding_identity("rust_educational", "rust", row) for row in (original, moved)]
    # Then: line and message do not grant or consume another allowance.
    assert identities == [_identity(), _identity()]
    assert compare_baseline([identities[1]], {_identity(): 1}) == ()


def test_should_retain_typed_occurrences_when_raw_diagnostics_deduplicate() -> None:
    # Given: two typed dependencies with the same pre-existing presentation fields.
    original = _finding()
    other = replace(original, target=DependencyTarget("role", "crate::engine::Engine", "engine"))
    # When: raw reporting keeps its old deduplication while the ratchet captures both identities.
    identities = [finding_identity("rust_educational", "rust", row) for row in (original, other)]
    # Then: exposing identity does not alter raw equality or lose a changed target
    # to deduplication.
    assert len({original, other}) == 1
    assert len(set(identities)) == _DISTINCT_DEPENDENCY_COUNT
    assert any("new/increased" in row for row in compare_baseline(identities, {_identity(): 1}))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("unit_id", "rust_burn", id="unit"),
        pytest.param("projection_id", "python", id="family"),
        pytest.param("rule_id", "ARCH_EDGE_ENGINE_IMPORT", id="rule"),
        pytest.param("path", "src/rust/other.rs", id="file"),
        pytest.param("source_role", "optim", id="source-owner"),
        pytest.param("target_kind", "engine", id="target-kind"),
        pytest.param("target_name", "crate::engine::Engine", id="target-name"),
        pytest.param("target_role", "engine", id="target-owner"),
    ],
)
def test_should_refuse_replacement_when_a_typed_identity_field_changes(
    field: str, value: str
) -> None:
    # Given: one known dependency and a replacement with unchanged occurrence count.
    known = _identity()
    replacement = replace(known, **{field: value})
    # When: the replacement is compared with the existing allowance.
    differences = compare_baseline([replacement], {known: 1})
    # Then: both the replacement and the now-stale old identity are named.
    assert len(differences) == _REPLACEMENT_DIFFERENCE_COUNT
    assert any("new/increased" in row for row in differences)
    assert any("stale" in row for row in differences)


@pytest.mark.parametrize(
    ("observed", "known", "category"),
    [
        pytest.param(1, 1, None, id="known-control"),
        pytest.param(2, 1, "new/increased", id="new-occurrence"),
        pytest.param(1, 2, "stale", id="partial-repair"),
        pytest.param(0, 1, "stale", id="complete-repair"),
        pytest.param(1, 0, "new/increased", id="new-identity"),
    ],
)
def test_should_require_exact_counts_when_occurrences_change(
    observed: int,
    known: int,
    category: str | None,
) -> None:
    # Given: scanner occurrences counted before final report deduplication.
    identity = _identity()
    allowances = {identity: known} if known else {}
    # When: live counts are compared without modifying the allowances.
    differences = compare_baseline([identity] * observed, allowances)
    # Then: both increases and decreases refuse, while the exact known count passes.
    assert allowances == ({identity: known} if known else {})
    if category is None:
        assert differences == ()
    else:
        assert len(differences) == 1
        assert category in differences[0]
        assert f"observed={observed}, known={known}" in differences[0]


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        pytest.param("header", "schema", "unknown", id="schema"),
        pytest.param("header", "source_commit", "a" * 40, id="unexpected-commit"),
        pytest.param("header", "source_tree", True, id="tree"),
        pytest.param("header", "extra", True, id="header-shape"),
        pytest.param("header", "findings", {}, id="row-list"),
        pytest.param("row", "extra", True, id="row-shape"),
        pytest.param("row", "count", True, id="bool-count"),
        pytest.param("row", "count", 1.0, id="float-count"),
        pytest.param("row", "count", 0, id="zero-count"),
        pytest.param("row", "count", -1, id="negative-count"),
        pytest.param("row", "projection_id", "cpp", id="report-only-allowance"),
        pytest.param("row", "rule_id", "UNKNOWN", id="rule"),
        pytest.param("row", "path", "/absolute.rs", id="absolute-path"),
        pytest.param("row", "path", "../escape.rs", id="escaping-path"),
        pytest.param("row", "path", "src/./example.rs", id="non-normalized-path"),
        pytest.param("row", "target_name", "", id="empty-target"),
        pytest.param("row", "source_role", 3, id="untyped-source"),
    ],
)
def test_should_refuse_allowances_when_the_baseline_is_incompatible(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
) -> None:
    # Given: one valid known list with a single malformed field.
    document = _document()
    selected = document if section == "header" else document["findings"][0]
    selected[field] = value
    path = tmp_path / "baseline.json"
    _write(path, document)
    # When: strict loading attempts to admit the allowance.
    # Then: no malformed entry is silently omitted or treated as an empty baseline.
    with pytest.raises(ArchitectureEdgeError, match="architecture baseline"):
        load_baseline(path)


@pytest.mark.parametrize(
    "serialized",
    [
        pytest.param(None, id="missing"),
        pytest.param('{"schema":1,"schema":2}', id="duplicate-key"),
        pytest.param('{"count":NaN}', id="non-finite"),
        pytest.param("{", id="invalid-json"),
    ],
)
def test_should_fail_closed_when_baseline_bytes_are_unavailable_or_ambiguous(
    tmp_path: Path,
    serialized: str | None,
) -> None:
    # Given: absent or invalid persisted bytes.
    path = tmp_path / "baseline.json"
    if serialized is not None:
        path.write_text(serialized, encoding="utf-8")
    # When: the existing strict JSON loader retrieves the known list.
    # Then: missing/ambiguous evidence fails, rather than activating raw or empty fallback.
    with pytest.raises(ArchitectureEdgeError, match="architecture baseline"):
        load_baseline(path)


def test_should_refuse_duplicate_allowances_when_identity_rows_repeat(tmp_path: Path) -> None:
    # Given: duplicate entries that would otherwise inflate a permitted count.
    document = _document()
    document["findings"].append(dict(document["findings"][0]))
    path = tmp_path / "baseline.json"
    _write(path, document)
    # When: the known list is read.
    # Then: duplicate rows are refused, not combined or overwritten.
    with pytest.raises(ArchitectureEdgeError, match="repeats a finding identity"):
        load_baseline(path)


@pytest.mark.parametrize(
    ("change", "passed", "diagnostic"),
    [
        pytest.param("move", True, "architecture ratchet passed", id="line-only"),
        pytest.param("add", False, "architecture new/increased", id="extra-occurrence"),
        pytest.param("remove", False, "architecture stale", id="repair-needs-shrink"),
    ],
)
def test_should_keep_complete_reporting_when_the_real_gate_compares_known_edges(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: str,
    passed: bool,
    diagnostic: str,
) -> None:
    # Given: a real existing fixture with one explicitly known illegal dependency.
    root = write_known_good_fixture(_REPOSITORY, tmp_path / "fixture")
    source = root / RUST_ROOT / "educational/src/kernels.rs"
    clean = source.read_text()
    edge = "use crate::runner::Runner;\n"
    source.write_text(edge + clean, encoding="utf-8")
    original = architecture_edges.check_architecture_edges(root)
    assert original.status == "failed"
    baseline = root / BASELINE_PATH
    _write(baseline, baseline_document(original.identities, "b" * 40))
    saved = baseline.read_bytes()
    assert architecture_edges.run_gate(root)
    source.write_text(
        {"move": "\n\n" + edge + clean, "add": edge * 2 + clean, "remove": clean}[change],
        encoding="utf-8",
    )
    # When: the full existing scanner runs through its aggregate gate wrapper.
    result = architecture_edges.run_gate(root)
    report = json.loads((root / "build/quality/architecture-edges.json").read_bytes())
    # Then: exact occurrence semantics apply and no gate-time baseline refresh occurs.
    captured = capsys.readouterr()
    assert result is passed
    assert diagnostic in captured.out + captured.err
    assert baseline.read_bytes() == saved
    assert report["status"] == ("passed" if change == "remove" else "failed")


def test_should_reject_changed_csharp_package_when_the_dependency_count_stays_equal(
    tmp_path: Path,
) -> None:
    # Given: one existing C# project with a known forbidden package declaration.
    root = write_known_good_fixture(_REPOSITORY, tmp_path / "fixture")
    project = root / "src/dotnet/Kamerton.Educational/Kamerton.Educational.csproj"
    clean = project.read_text()
    declaration = '<ItemGroup><PackageReference Include="Known.Package" /></ItemGroup></Project>'
    seeded = clean.replace("</Project>", declaration)
    project.write_text(seeded, encoding="utf-8")
    known = architecture_edges.check_architecture_edges(root).identities
    assert any(row.target_name == "Known.Package" for row in known)
    # When: another package replaces it without adding a reference occurrence.
    project.write_text(seeded.replace("Known.Package", "Changed.Package"), encoding="utf-8")
    current = architecture_edges.check_architecture_edges(root).identities
    differences = compare_baseline(current, Counter(known))
    # Then: actual scanner target identity rejects the new package and names the stale one.
    assert len(current) == len(known)
    assert any("new/increased" in row and "Changed.Package" in row for row in differences)
    assert any("stale" in row and "Known.Package" in row for row in differences)


def test_should_retain_cpp_raw_findings_when_only_the_report_only_projection_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a nonempty C++ audit and an explicitly empty non-C++ known list.
    finding = _finding()
    identity = finding_identity("cpp_hip", "cpp", finding)
    result = architecture_edges.ArchitectureEdgeResult(
        "failed",
        (finding,),
        (architecture_edges.UnitSummary("cpp_hip", "cpp", "cpp_hip", "fixture", 1, 1),),
        (),
        (identity,),
    )
    (tmp_path / "spec").mkdir()
    _write(tmp_path / BASELINE_PATH, baseline_document([identity], "b" * 40))
    monkeypatch.setattr(architecture_edges, "check_architecture_edges", lambda _root: result)
    # When: the wrapper enforces only the admitted non-C++ projections.
    passed = architecture_edges.run_gate(tmp_path)
    report = json.loads((tmp_path / "build/quality/architecture-edges.json").read_bytes())
    # Then: C++ failure stays fully visible, but contributes no blocking allowance.
    assert passed
    assert report["status"] == "failed"
    assert report["findings"][0]["rule_id"] == finding.rule_id
    assert load_baseline(tmp_path / BASELINE_PATH) == Counter()
