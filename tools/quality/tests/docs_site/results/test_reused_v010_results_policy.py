"""Reused-v0.1.0 results policy, refusals, and rendered banner controls for 0.1.1 and 0.1.2."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes
from kamerton_benchmark.publication.public_rows import validation as public_validation
from kamerton_benchmark.publication.public_rows.routes import (
    public_route_document,
    resolve_public_route,
)
from kamerton_benchmark.publication.public_rows.validation import (
    REUSED_V010_RESULTS_VERSIONS,
    V010_PUBLIC_COMMIT,
    V010_PUBLIC_TREE,
    V010_PUBLIC_VERSION,
    validate_public_result,
)
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.results import (
    ResultsPin,
    read_preview_results,
    reader,
    reused_v010_policy,
)
from kamerton_quality.docs_site.results import reproduction as results_repro
from kamerton_quality.docs_site.results.run_duration_summaries import (
    EngineElapsedDuration,
    RunDurationsSummary,
    format_run_durations_markdown,
    format_run_durations_method_html,
)

from tools.quality.tests.docs_site.build_test_support import create_docs_repository
from tools.quality.tests.docs_site.results_test_support import (
    N2_B1,
    N2_B16K,
    ROOT,
    base_document,
    forward_row,
    git,
    pin_checkout,
    put_result,
    put_run_durations,
    release_run_context,
    training_row,
)


def _pinned_row(
    *,
    kamerton_version: str = V010_PUBLIC_VERSION,
    revision: str | None = V010_PUBLIC_COMMIT,
    tree: str | None = V010_PUBLIC_TREE,
    profile_id: str = N2_B1,
    include_context: bool = True,
) -> JsonObject:
    row = base_document(kamerton_version=kamerton_version)
    row["profile_id"] = profile_id
    if include_context:
        context = release_run_context(revision or ("0" * 40), tree or ("0" * 40))
        if revision is None:
            context["source_revision"] = {"status": "not_recorded", "value": None}
        if tree is None:
            context["source_tree"] = {"status": "not_recorded", "value": None}
        row["run_context"] = context
    return row


def _enable_julia_routes(repo: Path) -> None:
    """Add the live Julia engine and its three routes to a synthetic docs repository."""
    for rel in (
        "spec/engines.json",
        "benchmarks/route-names.json",
        "benchmarks/tuning-choice-roots.json",
    ):
        key = "engines" if rel.endswith("engines.json") else "routes"
        live_rows = json.loads((ROOT / rel).read_bytes())[key]
        cur = json.loads((repo / rel).read_bytes())
        cur[key].extend(row for row in live_rows if row["engine_id"] == "julia")
        (repo / rel).write_text(json.dumps(cur), encoding="utf-8")
    shutil.copy2(ROOT / "spec/julia-package-layout.json", repo / "spec/julia-package-layout.json")
    live_def = json.loads((ROOT / "benchmarks/benchmark-definition.json").read_bytes())
    cur_def = json.loads((repo / "benchmarks/benchmark-definition.json").read_bytes())
    for entry in live_def["timing_plans"]:
        plan_doc = json.loads((ROOT / entry["path"]).read_bytes())
        if plan_doc.get("requested_execution", {}).get("engine_id") == "julia":
            cur_def["timing_plans"].append(entry)
            shutil.copy2(ROOT / entry["path"], repo / entry["path"])
    (repo / "benchmarks/benchmark-definition.json").write_text(
        json.dumps(cur_def), encoding="utf-8"
    )
    lineage_path = repo / "tools/docs-site/data/engine-lineage.json"
    live_lineage = json.loads((ROOT / "tools/docs-site/data/engine-lineage.json").read_bytes())
    cur_lineage = json.loads(lineage_path.read_bytes())
    cur_lineage["engines"]["julia"] = live_lineage["engines"]["julia"]
    lineage_path.write_text(json.dumps(cur_lineage), encoding="utf-8")


def _stage_reused_history(
    tmp_path: Path,
    *,
    release_version: str = "0.1.2",
    include_julia: bool = False,
) -> tuple[Path, tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str]]:
    """Create a real Git history: ancestor -> v0.1.0 -> same-tree-other -> release_version."""
    repo = create_docs_repository(tmp_path / f"v{release_version.replace('.', '')}-site-repo")
    if include_julia:
        _enable_julia_routes(repo)
    shutil.copy2(ROOT / "benchmarks/comparison-anchors.json", repo / "benchmarks")
    shutil.copytree(ROOT / "benchmarks/hardware", repo / "benchmarks/hardware", dirs_exist_ok=True)
    shutil.copytree(ROOT / "benchmarks/schemas", repo / "benchmarks/schemas", dirs_exist_ok=True)
    profiles = repo / "benchmarks/profiles"
    profiles.mkdir(exist_ok=True)
    for name in (
        "network-2-batch1.json",
        "network-2-batch16384.json",
        "training-network-2-batch16384-adamw32.json",
    ):
        shutil.copy2(ROOT / "benchmarks/profiles" / name, profiles / name)
    anchors = repo / "benchmarks/plans/comparison-anchors"
    anchors.mkdir(parents=True, exist_ok=True)
    for anchor_file in (ROOT / "benchmarks/plans/comparison-anchors").glob("*.json"):
        shutil.copy2(anchor_file, anchors / anchor_file.name)
    definition = json.loads((repo / "benchmarks/benchmark-definition.json").read_bytes())
    allowed_plans = {entry["path"] for entry in definition["timing_plans"]}
    for plan_file in (repo / "benchmarks/plans").glob("*-forward-session.json"):
        if plan_file.relative_to(repo).as_posix() not in allowed_plans:
            plan_file.unlink()
    code_scope = repo / "src/rust/educational"
    code_scope.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "src/rust/educational/README.md", code_scope)
    julia_scope = repo / "src/julia/Kamerton"
    julia_scope.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "src/julia/Kamerton/README.md", julia_scope)
    (repo / ".gitignore").write_text("/build/\n", encoding="utf-8")
    (repo / "VERSION").write_text("0.1.0\n", encoding="ascii")
    git(repo, "init", "--object-format=sha1", "-q")
    ancestor_rev = pin_checkout(repo).revision
    ancestor_tree = git(repo, "rev-parse", f"{ancestor_rev}^{{tree}}")

    (code_scope / "README.md").write_text("Rust Educational v0.1.0\n", encoding="utf-8")
    v010_rev = pin_checkout(repo).revision
    v010_tree = git(repo, "rev-parse", f"{v010_rev}^{{tree}}")

    same_tree_rev = pin_checkout(repo).revision
    same_tree_tree = git(repo, "rev-parse", f"{same_tree_rev}^{{tree}}")
    assert same_tree_rev != v010_rev and same_tree_tree == v010_tree

    (repo / "VERSION").write_text(f"{release_version}\n", encoding="ascii")
    release_rev = pin_checkout(repo).revision
    release_tree = git(repo, "rev-parse", f"{release_rev}^{{tree}}")
    return (
        repo,
        (ancestor_rev, ancestor_tree),
        (v010_rev, v010_tree),
        (same_tree_rev, same_tree_tree),
        (release_rev, release_tree),
    )


def _bind_v010_constants(monkeypatch: pytest.MonkeyPatch, rev: str, tree: str) -> None:
    for module in (public_validation, reader, results_repro, reused_v010_policy):
        if hasattr(module, "V010_PUBLIC_COMMIT"):
            monkeypatch.setattr(module, "V010_PUBLIC_COMMIT", rev)
        if hasattr(module, "V010_PUBLIC_TREE"):
            monkeypatch.setattr(module, "V010_PUBLIC_TREE", tree)


def _rust_edu_row(
    version: str, rev: str | None, tree: str | None, profile: str = N2_B1
) -> JsonObject:
    row = _pinned_row(kamerton_version=version, revision=rev, tree=tree, profile_id=profile)
    row["route"] = public_route_document(
        resolve_public_route(ROOT, "rust-educational-forward-session")
    )
    context = row.get("run_context")
    if isinstance(context, dict):
        context["runtime"] = {"status": "not_applicable", "id": None, "version": None, "mode": None}
    return row


def test_should_enforce_exact_live_v010_identity_and_preserve_export_when_root_reuses_v010() -> (
    None
):
    # Given: live ROOT (VERSION in REUSED_V010_RESULTS_VERSIONS == 0.1.2), an exact public
    # v0.1.0 row, a current export row, and mutated rows.
    current_version = (ROOT / "VERSION").read_text(encoding="ascii").strip()
    assert current_version == "0.1.2"
    assert current_version in REUSED_V010_RESULTS_VERSIONS
    exact_v010 = _pinned_row()
    current_row = _pinned_row(kamerton_version=current_version, revision="1" * 40, tree="2" * 40)
    wrong_commit = _pinned_row(revision="3" * 40)
    wrong_tree = _pinned_row(tree="4" * 40)
    missing_identity = _pinned_row(revision=None, tree=None)
    missing_context = _pinned_row(include_context=False)
    # When: validating under strict site reused-results mode vs ordinary default export mode.
    assert validate_public_result(exact_v010, root=ROOT, require_pinned_v010=True) == exact_v010
    assert validate_public_result(current_row, root=ROOT, require_pinned_v010=False) == current_row
    # Then: ordinary default validation rejects EVERY v0.1.0 row (including the exact pinned one)
    # while preserving current-version export validation; strict site mode admits only the
    # exact pinned v0.1.0 triple and rejects current-version and every mutated row.
    for rejected in (current_row, wrong_commit, wrong_tree, missing_identity, missing_context):
        with pytest.raises(BenchmarkError, match=r"admit only exact public v0\.1\.0") as caught:
            validate_public_result(rejected, root=ROOT, require_pinned_v010=True)
        assert caught.value.code == "BENCH_PUBLIC_RESULT_VERSION"
    for old_row in (exact_v010, wrong_commit, wrong_tree, missing_identity, missing_context):
        with pytest.raises(BenchmarkError, match="Kamerton version differs") as caught:
            validate_public_result(old_row, root=ROOT)
        assert caught.value.code == "BENCH_PUBLIC_RESULT_VERSION"


@pytest.mark.parametrize("release_version", ["0.1.1", "0.1.2"], ids=("v011", "v012"))
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ("absent-earlier-pin", r"require earlier_public_source_revision="),
            id="absent-earlier-pin",
        ),
        pytest.param(
            ("wrong-earlier-pin", r"require earlier_public_source_revision="),
            id="wrong-earlier-pin",
        ),
        pytest.param(
            ("another-valid-ancestor", r"require earlier_public_source_revision="),
            id="another-valid-ancestor",
        ),
        pytest.param(
            (
                "current-release-row",
                r"results commit contains an unsupported public result version",
            ),
            id="current-release-row",
        ),
        pytest.param(
            (
                "same-tree-other-commit",
                r"results commit contains an unsupported public result version",
            ),
            id="same-tree-other-commit",
        ),
        pytest.param(
            ("wrong-tree", r"results commit contains an unsupported public result version"),
            id="wrong-tree",
        ),
        pytest.param(
            ("missing-identity", r"results commit contains an unsupported public result version"),
            id="missing-identity",
        ),
        pytest.param(
            (
                "mixed-v010-and-release",
                r"results commit contains an unsupported public result version",
            ),
            id="mixed-v010-and-release",
        ),
    ],
)
def test_should_refuse_every_non_pinned_source_or_row_when_reused_release_reads_results(
    tmp_path: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    release_version: str,
    case: tuple[str, str],
) -> None:
    # Given: a real reused-v0.1.0 Git history with ancestor, pinned v0.1.0, same-tree, and release.
    refusal_case, expected_match = case
    repo, (ancestor_rev, _), (v010_rev, v010_tree), (same_tree_rev, _), (rel_rev, rel_tree) = (
        _stage_reused_history(tmp_path, release_version=release_version)
    )
    _bind_v010_constants(monkeypatch, v010_rev, v010_tree)
    valid_row = _rust_edu_row(V010_PUBLIC_VERSION, v010_rev, v010_tree)
    earlier_pin: str | None = v010_rev
    if refusal_case == "absent-earlier-pin":
        put_result(checkout, canonical_json_bytes(valid_row))
        earlier_pin = None
    elif refusal_case == "wrong-earlier-pin":
        put_result(checkout, canonical_json_bytes(valid_row))
        earlier_pin = same_tree_rev
    elif refusal_case == "another-valid-ancestor":
        put_result(checkout, canonical_json_bytes(valid_row))
        earlier_pin = ancestor_rev
    elif refusal_case == "current-release-row":
        put_result(
            checkout,
            canonical_json_bytes(_rust_edu_row(release_version, rel_rev, rel_tree)),
        )
    elif refusal_case == "same-tree-other-commit":
        put_result(
            checkout,
            canonical_json_bytes(_rust_edu_row(V010_PUBLIC_VERSION, same_tree_rev, v010_tree)),
        )
    elif refusal_case == "wrong-tree":
        put_result(
            checkout,
            canonical_json_bytes(_rust_edu_row(V010_PUBLIC_VERSION, v010_rev, rel_tree)),
        )
    elif refusal_case == "missing-identity":
        put_result(
            checkout,
            canonical_json_bytes(_rust_edu_row(V010_PUBLIC_VERSION, None, None)),
        )
    else:
        put_result(checkout, canonical_json_bytes(valid_row))
        put_result(
            checkout,
            canonical_json_bytes(_rust_edu_row(release_version, rel_rev, rel_tree, N2_B16K)),
        )
    pinned = pin_checkout(checkout)
    # When: read_preview_results evaluates the non-pinned source or row under 0.1.2.
    with pytest.raises(ValueError) as refusal:
        read_preview_results(
            repo,
            ResultsPin(
                checkout, pinned.revision, rel_rev, earlier_public_source_revision=earlier_pin
            ),
        )
    # Then: the exact reused-results policy refusal message is raised.
    assert re.search(expected_match, str(refusal.value)) is not None


def _v010_route_row(plan_id: str, profile: str, rev: str, tree: str) -> JsonObject:
    row = (
        training_row(plan_id, "6590000000", None)
        if profile == "network_2_batch16384_adamw32"
        else forward_row(plan_id, profile, "18600000", None)
    )
    row["kamerton_version"] = V010_PUBLIC_VERSION
    templates = {
        N2_B1: "preview_forward_network2_batch1_v1",
        N2_B16K: "preview_forward_network2_batch16384_v1",
        "network_2_batch16384_adamw32": "preview_training_network2_batch16384_adamw32_v1",
    }
    context = release_run_context(rev, tree)
    context["command"] = {"status": "recorded", "template_id": templates[profile]}
    context["runtime"] = {"status": "not_applicable", "id": None, "version": None, "mode": None}
    if plan_id == "julia-gpu-forward-session":
        context["known_defects"] = {
            "status": "reviewed",
            "ids": ["julia_reactant_gpu_xla_tuning_off_gfx1151"],
        }
    row["run_context"] = context
    return row


def _assert_strict_notice_controls(
    v010_rev: str,
    v010_tree: str,
    expected_results: str,
    expected_run_times: str,
) -> None:
    sample_durations = RunDurationsSummary(
        total_elapsed_ns=1_000_000_000,
        engine_durations=(
            EngineElapsedDuration("rust_educational", "Rust Educational", 1_000_000_000, 1),
        ),
        source_basis="test records",
    )
    assert expected_run_times in format_run_durations_markdown(
        sample_durations, measured_on_notice=expected_run_times
    )
    method_snippet = format_run_durations_method_html(
        sample_durations, measured_on_notice=expected_run_times
    )
    assert "These run times were measured on Kamerton v0.1.0" in method_snippet
    assert f"<code>{v010_rev}</code>" in method_snippet
    broken_source = results_repro.ReleasedCode(
        revision=v010_rev,
        tree=v010_tree,
        contains_scope=lambda _scope: True,
        read_file=lambda _path: None,
    )
    assert (
        reused_v010_policy.measured_on_version_notice(
            broken_source, (v010_rev,), strict_reused_v010_only=True
        )
        == expected_results
    )
    assert (
        reused_v010_policy.run_times_measured_on_version_notice(
            broken_source, (v010_rev,), strict_reused_v010_only=True
        )
        == expected_run_times
    )
    with pytest.raises(ValueError, match=r"requires the v0\.1\.0 measurement notice"):
        reused_v010_policy.measured_on_version_notice(
            None, (v010_rev,), strict_reused_v010_only=True
        )
    with pytest.raises(ValueError, match=r"requires the v0\.1\.0 measurement notice"):
        reused_v010_policy.run_times_measured_on_version_notice(
            None, (v010_rev,), strict_reused_v010_only=True
        )


@pytest.mark.parametrize("release_version", ["0.1.1", "0.1.2"], ids=("v011", "v012"))
def test_should_render_measured_on_v010_banner_and_v010_links_when_reused_site_builds(
    tmp_path: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    release_version: str,
) -> None:
    # Given: a real 0.1.1 or 0.1.2 docs repository and a results commit holding an exact v0.1.0 row
    # with pinned run-duration records bound to v0.1.0.
    repo, _, (v010_rev, v010_tree), (same_tree_rev, _), (rel_rev, _) = _stage_reused_history(
        tmp_path, release_version=release_version
    )
    _bind_v010_constants(monkeypatch, v010_rev, v010_tree)
    put_result(
        checkout, canonical_json_bytes(_rust_edu_row(V010_PUBLIC_VERSION, v010_rev, v010_tree))
    )
    put_run_durations(checkout, ("rust-educational",), source_commit=v010_rev)
    pinned = pin_checkout(checkout)
    pin = ResultsPin(checkout, pinned.revision, rel_rev, earlier_public_source_revision=v010_rev)
    # When: projecting results, rendering the full docs site, and checking direct policy notices.
    projected = read_preview_results(repo, pin)
    built = products(repo, pin)
    results_html = built["results.html"].decode("utf-8")
    method_html = built["method.html"].decode("utf-8")
    measuring_html = built["measuring-speed.html"].decode("utf-8")
    readme_md = projected.markdown(repository_front_page=True)
    expected_results = (
        f"These benchmark results were measured on Kamerton v0.1.0 (commit `{v010_rev}`)."
    )
    expected_run_times = f"These run times were measured on Kamerton v0.1.0 (commit `{v010_rev}`)."
    expected_run_times_html = (
        f"These run times were measured on Kamerton v0.1.0 (commit <code>{v010_rev}</code>)."
    )
    expected_link = f"https://github.com/kernadium/kamerton/tree/{v010_rev}/src/rust/educational"
    # Then: Results keeps the benchmark-results sentence while the two run-time tables carry
    # the run-times sentence, and strict mode never drops either notice on git read failure.
    assert projected.measured_on_version_notice == expected_results
    assert projected.run_times_measured_on_version_notice == expected_run_times
    assert projected.record()["measured_on_version_notice"] == expected_results
    assert expected_results in readme_md
    assert "These benchmark results were measured on Kamerton v0.1.0" in results_html
    assert "These run times were measured on Kamerton v0.1.0" not in results_html
    assert expected_run_times_html in method_html
    assert "These benchmark results were measured on Kamerton v0.1.0" not in method_html
    assert expected_run_times_html in measuring_html
    assert "These benchmark results were measured on Kamerton v0.1.0" not in measuring_html
    assert v010_rev in results_html and expected_link in results_html and expected_link in readme_md
    assert f"/tree/{rel_rev}/" not in results_html and f"/tree/{same_tree_rev}/" not in results_html
    _assert_strict_notice_controls(v010_rev, v010_tree, expected_results, expected_run_times)


def test_should_render_julia_reactant_cpu_note_range_and_install_text_when_reused_site_builds(
    tmp_path: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a v0.1.2 docs repository with all three Julia Reactant CPU rows plus Julia OpenBLAS,
    # Julia Reactant GPU, and Rust Educational rows measured on pinned v0.1.0.
    repo, _, (v010_rev, v010_tree), _, (rel_rev, _) = _stage_reused_history(
        tmp_path, release_version="0.1.2", include_julia=True
    )
    _bind_v010_constants(monkeypatch, v010_rev, v010_tree)
    train_profile = "network_2_batch16384_adamw32"
    rows = (
        _v010_route_row("julia-reactant-cpu-forward-session", N2_B1, v010_rev, v010_tree),
        _v010_route_row("julia-reactant-cpu-forward-session", N2_B16K, v010_rev, v010_tree),
        _v010_route_row("julia-reactant-cpu-forward-session", train_profile, v010_rev, v010_tree),
        _v010_route_row("julia-cpu-forward-session", N2_B1, v010_rev, v010_tree),
        _v010_route_row("julia-gpu-forward-session", N2_B1, v010_rev, v010_tree),
        _rust_edu_row(V010_PUBLIC_VERSION, v010_rev, v010_tree),
    )
    for row in rows:
        put_result(checkout, canonical_json_bytes(row))
    pinned = pin_checkout(checkout)
    pin = ResultsPin(checkout, pinned.revision, rel_rev, earlier_public_source_revision=v010_rev)
    # When: projecting results, building the full docs site, and probing row-note controls.
    projected = read_preview_results(repo, pin)
    built = products(repo, pin)
    readme_md = projected.markdown(repository_front_page=True)
    results_html = built["results.html"].decode("utf-8")
    measuring_html = built["measuring-speed.html"].decode("utf-8")
    install_html = built["install.html"].decode("utf-8")
    expected_julia_note = (
        "This row was measured with the ROCm build of Reactant's library. "
        "The engine's build rule asks for the CPU-only build, which Kamerton loads since v0.1.1, "
        "so a rerun with v0.1.1 or later uses a different build of that library than this "
        "measurement."
    )
    expected_range = (
        "The range is the spread within that one run. A rerun on another day can fall outside it."
    )
    expected_install = (
        "Its setup builds a small ROCm helper wheel, also on a CPU-only machine, "
        "and that build requires exactly CPython 3.14.10 with pip 26.3; "
        "the container definition files above show one way to install it."
    )
    # Then: the Julia note appears on all three Julia Reactant CPU rows only, the range note
    # follows the batch-1 reproduction text and appears on measuring-speed, and install renders.
    expected_julia_rows = 3
    assert readme_md.count(expected_julia_note) == expected_julia_rows
    assert results_html.count("This row was measured with the ROCm build of Reactant") == (
        expected_julia_rows
    )
    julia_cpu_lines = [line for line in readme_md.splitlines() if "julia-reactant-cpu" in line]
    assert len(julia_cpu_lines) == expected_julia_rows
    assert all(expected_julia_note in line for line in julia_cpu_lines)
    for other_route in ("`julia-cpu`", "`julia-gpu`", "`rust-educational`"):
        other_lines = [line for line in readme_md.splitlines() if other_route in line]
        assert other_lines and all(expected_julia_note not in line for line in other_lines)
    assert f"change the timed result. {expected_range}" in readme_md
    assert f"change the timed result. {expected_range}" in results_html
    assert expected_range in " ".join(measuring_html.split())
    assert expected_install in " ".join(install_html.split())
    assert (
        reused_v010_policy.reused_v010_row_note(
            engine_id="julia",
            backend_id="reactant_xla",
            target="CPU",
            status="preview",
            strict_reused_v010_only=False,
        )
        is None
    )
    assert (
        reused_v010_policy.reused_v010_row_note(
            engine_id="julia",
            backend_id="reactant_xla",
            target="CPU",
            status="did_not_run",
            strict_reused_v010_only=True,
        )
        is None
    )
