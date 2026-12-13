"""Fail-closed tests for the Q6 affected-routes frozen Git-tip diff tool."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_build import shared_tools
from kamerton_quality import cli
from kamerton_quality.development.affected_routes import (
    EXACT_REQUIREMENTS_FILES,
    AffectedRoutesError,
    RouteCatalog,
    classify_changed_path,
    compute_affected_routes,
    load_route_catalog,
    main,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_FIXED_DATE = "2026-12-08T15:00:00Z"
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "Kamerton Test",
    "GIT_AUTHOR_EMAIL": "test@kamerton.invalid",
    "GIT_COMMITTER_NAME": "Kamerton Test",
    "GIT_COMMITTER_EMAIL": "test@kamerton.invalid",
}


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        [shared_tools.git_executable(_REPOSITORY_ROOT), "-C", str(repo), *args],
        env=_GIT_ENV,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def _init_fixture_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    for rel in (
        "spec/engines.json",
        "benchmarks/route-names.json",
        "benchmarks/comparison-anchors.json",
        "benchmarks/plans/cpp-hip-forward-session.json",
        "benchmarks/plans/comparison-anchors/pytorch_cpu_bf16.json",
    ):
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_REPOSITORY_ROOT / rel, dest)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _commit_files(repo: Path, files: dict[str, str | None], message: str) -> str:
    for rel, content in files.items():
        target = repo / rel
        if content is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def live_catalog() -> RouteCatalog:
    head = _git(_REPOSITORY_ROOT, "rev-parse", "HEAD")
    return load_route_catalog(_REPOSITORY_ROOT, head)


@pytest.mark.parametrize(
    ("path", "expected_engine"),
    (
        pytest.param("src/cpp/hip/source/runner.cpp", "cpp_hip", id="cpp-hip"),
        pytest.param(
            "src/dotnet/Kamerton.Educational/Forward.cs",
            "dotnet_educational",
            id="dotnet-educational",
        ),
        pytest.param("src/julia/Kamerton/src/Kamerton.jl", "julia", id="julia"),
        pytest.param("src/mojo/kamerton_mojo/runner/main.mojo", "mojo", id="mojo"),
        pytest.param(
            "src/python/triton/src/kamerton_triton/kernels/rmsnorm.py",
            "python_triton",
            id="python-triton",
        ),
        pytest.param(
            "src/python/iree/src/kamerton_iree/runner/main.py",
            "python_iree",
            id="python-iree",
        ),
        pytest.param(
            "src/python/pytorch/src/kamerton_pytorch/runner/main.py",
            "python_pytorch",
            id="python-pytorch",
        ),
        pytest.param("src/rust/educational/src/lib.rs", "rust_educational", id="rust-educational"),
        pytest.param("src/rust/optimized/src/lib.rs", "rust_optimized", id="rust-optimized"),
    ),
)
def test_should_select_only_owning_engine_when_single_engine_file_changes(
    live_catalog: RouteCatalog, path: str, expected_engine: str
) -> None:
    # Given: the live route catalog and one changed file inside a single engine's source tree.
    # When: classify_changed_path classifies the file.
    impact = classify_changed_path(path, live_catalog)
    # Then: only that owning engine is marked direct and affected without global escalation.
    assert impact.scope == "engine"
    assert impact.direct_engines == (expected_engine,)
    assert impact.affected_engines == (expected_engine,)


@pytest.mark.parametrize(
    "jax_path",
    (
        pytest.param(
            "src/python/jax/src/kamerton_jax/runner/stablehlo_export.py", id="jax-exporter"
        ),
        pytest.param("requirements/python_jax-rocm-runtime.lock.txt", id="jax-lockfile"),
    ),
)
def test_should_expand_to_python_iree_when_python_jax_changes(
    live_catalog: RouteCatalog, jax_path: str
) -> None:
    # Given: a changed python_jax source or lockfile and the live IREE exporter bridge.
    bridge = (
        _REPOSITORY_ROOT
        / "src/python/iree/src/kamerton_iree/engine/jax_exported/exporter_bridge.py"
    ).read_text(encoding="utf-8")
    # When: classify_changed_path classifies the python_jax path.
    impact = classify_changed_path(jax_path, live_catalog)
    # Then: python_iree is included as a cross-engine consumer alongside python_jax.
    assert "kamerton_jax.runner.stablehlo_export" in bridge
    assert impact.scope == "engine"
    assert impact.direct_engines == ("python_jax",)
    assert impact.affected_engines == ("python_iree", "python_jax")
    assert any("python_iree" in reason for reason in impact.reasons)


@pytest.mark.parametrize(
    ("path", "expected_subset"),
    (
        pytest.param(
            "src/rust/ryu-js-ffi/src/lib.rs",
            {"rust_burn", "rust_cubecl", "rust_educational", "rust_optimized", "mojo"},
            id="rust-shim-lib",
        ),
        pytest.param(
            "src/rust/ryu-js-ffi/src/new_helper.rs",
            {"rust_burn", "rust_cubecl", "rust_educational", "rust_optimized", "mojo"},
            id="rust-shim-new-file",
        ),
        pytest.param(
            "src/rust/Cargo.lock",
            {"rust_burn", "rust_cubecl", "rust_educational", "rust_optimized", "mojo"},
            id="rust-cargo-lock",
        ),
        pytest.param(
            "src/rust/educational/Cargo.toml",
            {"rust_burn", "rust_cubecl", "rust_educational", "rust_optimized", "mojo"},
            id="rust-workspace-member-manifest",
        ),
        pytest.param(
            "src/cpp/configuration/cmake/rocm_toolchain.cmake",
            {"cpp_hip", "cpp_kokkos", "julia"},
            id="cpp-rocm-toolchain-julia-reader",
        ),
        pytest.param(
            "src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",
            {
                "dotnet_educational",
                "dotnet_optimized",
                "cpp_hip",
                "cpp_kokkos",
                "julia",
                "mojo",
                "rust_burn",
                "rust_cubecl",
                "rust_educational",
                "rust_optimized",
            },
            id="dotnet-q8-cross-family-fixture",
        ),
    ),
)
def test_should_expand_cross_family_consumers_when_shared_target_changes(
    live_catalog: RouteCatalog, path: str, expected_subset: set[str]
) -> None:
    # Given: a changed path with declared cross-family consumers (workspace manifest, Julia, Q8).
    # When: classify_changed_path classifies the file.
    impact = classify_changed_path(path, live_catalog)
    # Then: every cross-family consumer is included in affected_engines.
    assert set(impact.affected_engines) == expected_subset


@pytest.mark.parametrize(
    ("path", "expected_scope", "expected_engines"),
    (
        pytest.param(
            "src/python/shared/src/kamerton_python_shared/dtypes.py",
            "family:python",
            ("python_iree", "python_jax", "python_pytorch", "python_triton"),
            id="python-shared",
        ),
        pytest.param(
            "src/dotnet/Kamerton.RunnerSupport/Support.cs",
            "family:dotnet",
            ("dotnet_educational", "dotnet_optimized"),
            id="dotnet-shared",
        ),
        pytest.param(
            "src/rust/contracts/src/lib.rs",
            "family:rust",
            ("rust_burn", "rust_cubecl", "rust_educational", "rust_optimized"),
            id="rust-shared-non-mojo",
        ),
        pytest.param(
            "spec/cpp-package-layout.json",
            "family:cpp",
            ("cpp_hip", "cpp_kokkos"),
            id="cpp-layout",
        ),
        pytest.param(
            "tools/quality/src/kamerton_build/adapters/dotnet.py",
            "family:dotnet",
            ("dotnet_educational", "dotnet_optimized"),
            id="family-wide-rule-dotnet",
        ),
    ),
)
def test_should_escalate_to_family_when_family_shared_file_changes(
    live_catalog: RouteCatalog, path: str, expected_scope: str, expected_engines: tuple[str, ...]
) -> None:
    # Given: a family-shared source, layout manifest, or family-scoped tool adapter file.
    # When: classify_changed_path classifies the file.
    impact = classify_changed_path(path, live_catalog)
    # Then: every engine in that family is selected without escalating to unrelated families.
    assert impact.scope == expected_scope
    assert impact.affected_engines == expected_engines


@pytest.mark.parametrize(
    "isolated_path",
    (
        pytest.param("tools/docs-site/content/include/numerics.md", id="docs-numerics"),
        pytest.param("tools/docs-site/content/findings.md", id="docs-findings"),
        pytest.param("tools/quality/tests/docs_site/test_build.py", id="docs-tests"),
        pytest.param("tools/benchmark-tui/src/kamerton_benchmark_tui/app.py", id="benchmark-tui"),
    ),
)
def test_should_select_no_engines_when_isolated_docs_or_tui_changes(
    live_catalog: RouteCatalog, isolated_path: str
) -> None:
    # Given: a pure docs-site or benchmark-tui path with no engine consumers.
    # When: classify_changed_path classifies the file.
    impact = classify_changed_path(isolated_path, live_catalog)
    # Then: the file is isolated and triggers zero engines or routes.
    assert impact.scope == "non_engine_isolated"
    assert impact.affected_engines == ()


@pytest.mark.parametrize(
    "global_path",
    (
        pytest.param("spec/decisions/NUMERICS-001.json", id="decision-file"),
        pytest.param("spec/cpp-package-layout.json.unregistered", id="unregistered-layout-suffix"),
        pytest.param(
            "requirements/python_jax-rocm-runtime.lock.txt.unregistered",
            id="unregistered-requirements-suffix",
        ),
        pytest.param(
            "canonical-reference/src/kamerton_canonical/runner/reference_answer.py",
            id="canonical-reference",
        ),
        pytest.param("pylock.toml", id="pylock"),
        pytest.param("requirements/quality.lock.txt", id="quality-lock"),
        pytest.param("benchmarks/benchmark-definition.json", id="benchmark-definition"),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/node_tools.py",
            id="cross-read-docs-node-tools",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/development/affected_routes.py",
            id="affected-routes-itself",
        ),
        pytest.param("unclassified/new_top_level_file.txt", id="unknown-path"),
    ),
)
def test_should_fail_closed_to_all_engines_when_global_or_unknown_path_changes(
    live_catalog: RouteCatalog, global_path: str
) -> None:
    # Given: a global governance, lockfile, unregistered layout suffix, cross-read, or unknown path.
    # When: classify_changed_path classifies the file.
    impact = classify_changed_path(global_path, live_catalog)
    # Then: it fails closed and escalates to every registered engine and comparison anchor.
    assert impact.scope == "global_or_unknown"
    assert impact.affected_engines == live_catalog.all_engines
    assert len(impact.affected_engines) == len(live_catalog.engines) + len(
        live_catalog.anchor_engines
    )


def test_should_select_all_rust_and_mojo_routes_when_workspace_manifest_changes(
    tmp_path: Path,
) -> None:
    # Given: a frozen Git repository with one edit to src/rust/educational/Cargo.toml and a
    # separate commit editing only src/rust/educational/src/lib.rs.
    repo, base = _init_fixture_repo(tmp_path)
    manifest_tip = _commit_files(
        repo, {"src/rust/educational/Cargo.toml": '[package]\nname = "ed"\n'}, "rust manifest"
    )
    source_tip = _commit_files(
        repo, {"src/rust/educational/src/lib.rs": "pub fn f() {}\n"}, "rust educational source"
    )
    # When: compute_affected_routes diffs each frozen pair.
    manifest_report = compute_affected_routes(repo, base, manifest_tip, recorded_at=_FIXED_DATE)
    source_report = compute_affected_routes(repo, manifest_tip, source_tip, recorded_at=_FIXED_DATE)
    # Then: workspace member Cargo.toml hits all 4 Rust engines + Mojo (7 routes), while the
    # ordinary source file hits only rust_educational (1 route).
    assert not manifest_report.escalated_to_all
    assert {route.route_key() for route in manifest_report.affected_routes} == {
        "mojo:cpu_scalar:CPU",
        "mojo:gpu_max:GPU",
        "rust_burn:burn_flex:CPU/eager",
        "rust_burn:burn_rocm:GPU",
        "rust_cubecl:cubecl_hip:GPU",
        "rust_educational:cpu_scalar:CPU",
        "rust_optimized:cpu_native:CPU",
    }
    assert not source_report.escalated_to_all
    assert {route.route_key() for route in source_report.affected_routes} == {
        "rust_educational:cpu_scalar:CPU"
    }


@pytest.mark.parametrize(
    ("replacement", "expected_fragment"),
    (
        pytest.param("{not valid json", "unreadable benchmark plan at head", id="malformed-json"),
        pytest.param(
            '{"requested_execution":{"engine_id":"future_unregistered"}}',
            "unrecognized or missing engine_id",
            id="unrecognized-engine",
        ),
    ),
)
def test_should_escalate_to_all_when_plan_becomes_malformed_or_unknown(
    live_catalog: RouteCatalog, tmp_path: Path, replacement: str, expected_fragment: str
) -> None:
    # Given: a valid HIP plan at base replaced by malformed JSON or an unknown engine_id at head.
    repo, base = _init_fixture_repo(tmp_path)
    broken_tip = _commit_files(
        repo, {"benchmarks/plans/cpp-hip-forward-session.json": replacement}, "break plan"
    )
    # When: compute_affected_routes diffs base..broken_tip.
    report = compute_affected_routes(repo, base, broken_tip, recorded_at=_FIXED_DATE)
    # Then: it refuses to narrow to base's cpp_hip and fails closed to all engines and routes.
    assert report.escalated_to_all
    assert report.escalation_triggers == ("benchmarks/plans/cpp-hip-forward-session.json",)
    assert report.affected_engines == live_catalog.all_engines
    assert report.affected_routes == live_catalog.routes
    assert expected_fragment in report.file_impacts[0].reasons[0]


def test_should_diff_only_frozen_git_tips_when_working_tree_is_dirty(
    tmp_path: Path,
) -> None:
    # Given: frozen commits for JAX and plan deletion/update, plus a dirty uncommitted pylock.toml.
    repo, base = _init_fixture_repo(tmp_path)
    jax_tip = _commit_files(
        repo,
        {"src/python/jax/src/kamerton_jax/runner/stablehlo_export.py": "# changed\n"},
        "jax change",
    )
    anchor_text = (repo / "benchmarks/plans/comparison-anchors/pytorch_cpu_bf16.json").read_text(
        "utf-8"
    )
    plans_tip = _commit_files(
        repo,
        {
            "benchmarks/plans/cpp-hip-forward-session.json": None,
            "benchmarks/plans/comparison-anchors/pytorch_cpu_bf16.json": anchor_text + "\n",
        },
        "delete hip plan and touch anchor plan",
    )
    (repo / "pylock.toml").write_text("# dirty working tree must not affect frozen diff\n", "utf-8")

    # When: compute_affected_routes diffs frozen commit pairs.
    empty_report = compute_affected_routes(repo, base, base)
    jax_report = compute_affected_routes(repo, base, jax_tip, recorded_at=_FIXED_DATE)
    plans_report = compute_affected_routes(repo, jax_tip, plans_tip, recorded_at=_FIXED_DATE)

    # Then: frozen diffs ignore dirty working-tree files and preserve valid deleted-plan sides.
    assert _ISO_UTC_RE.fullmatch(empty_report.date)
    assert empty_report.affected_engines == () and not empty_report.escalated_to_all
    assert not jax_report.escalated_to_all
    assert jax_report.affected_engines == ("python_iree", "python_jax")
    assert {route.route_key() for route in jax_report.affected_routes} == {
        "python_jax:cpu_jax:CPU/compiled",
        "python_jax:gpu_jax:GPU/compiled",
        "python_iree:llvm_cpu:CPU/compiled",
        "python_iree:rocm_hip:GPU/compiled",
    }
    assert not plans_report.escalated_to_all
    assert plans_report.affected_engines == ("cpp_hip", "python_pytorch")


def test_should_record_tips_date_and_reasons_when_cli_emits_json_and_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a frozen Git repository with one scoped JAX commit and one global decision commit.
    repo, base = _init_fixture_repo(tmp_path)
    jax_tip = _commit_files(
        repo,
        {"src/python/jax/src/kamerton_jax/runner/stablehlo_export.py": "# changed\n"},
        "jax change",
    )
    global_tip = _commit_files(
        repo, {"spec/decisions/NUMERICS-001.json": '{"decision_id":"NUMERICS-001"}\n'}, "global"
    )
    base_args = ["--repository-root", str(repo), "--date", _FIXED_DATE]

    # When: both CLI entrypoints render JSON, scoped text, escalated text, and invalid-ref errors.
    cli_json_rc = cli.main(
        ["affected-routes", *base_args, "--base", base, "--head", jax_tip, "--json"]
    )
    json_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    scoped_text_rc = main([*base_args, "--base", base, "--head", jax_tip])
    scoped_text = capsys.readouterr().out
    global_text_rc = main([*base_args, "--base", jax_tip, "--head", global_tip])
    global_text = capsys.readouterr().out
    bad_ref_rc = main(["--repository-root", str(repo), "--base", "does-not-exist", "--head", base])

    # Then: both JSON and default text include full tips, UTC date, and per-file reasons.
    assert cli_json_rc == 0 and json_payload["date"] == _FIXED_DATE
    assert json_payload["base_commit"] == base and json_payload["head_commit"] == jax_tip
    assert json_payload["affected_engines"] == ["python_iree", "python_jax"]
    assert json_payload["file_impacts"][0]["reasons"]
    assert scoped_text_rc == 0 and f"date: {_FIXED_DATE}" in scoped_text
    assert f"base_commit: {base}" in scoped_text and f"head_commit: {jax_tip}" in scoped_text
    assert "file_reasons (1):" in scoped_text and "stablehlo_export" in scoped_text
    assert global_text_rc == 0 and "escalated_to_all: true" in global_text
    assert "spec/decisions/NUMERICS-001.json" in global_text
    assert bad_ref_rc == 1
    with pytest.raises(AffectedRoutesError):
        compute_affected_routes(repo, " ", base)


def test_should_map_every_registered_runtime_lock_when_requirements_are_checked(
    live_catalog: RouteCatalog,
) -> None:
    # Given: live spec/quality-gates.json runtime_lock entries and the Triton/PyTorch runtime lock.
    gates = json.loads((_REPOSITORY_ROOT / "spec/quality-gates.json").read_text("utf-8"))
    locks = {
        comp["development"]["runtime_lock"]
        for comp in gates["components"]
        if isinstance(comp.get("development"), dict) and comp["development"].get("runtime_lock")
    }
    # When: classifying requirements/python_triton-rocm-runtime.lock.txt.
    triton_impact = classify_changed_path(
        "requirements/python_triton-rocm-runtime.lock.txt", live_catalog
    )
    # Then: every registered runtime_lock is mapped by exact name and Triton's lock hits PyTorch.
    assert locks <= set(EXACT_REQUIREMENTS_FILES)
    assert triton_impact.scope == "engine"
    assert triton_impact.affected_engines == ("python_pytorch", "python_triton")


@pytest.mark.parametrize(
    ("case", "expected_code"),
    (
        pytest.param("missing-engine", "absent from spec/engines.json", id="missing-hip-engine"),
        pytest.param("duplicate-route", "BENCH_PREVIEW_ROUTE_NAME", id="duplicate-burn-cpu-route"),
        pytest.param("empty-anchors", "BENCH_SCHEMA_FIELDS", id="empty-comparison-anchors"),
    ),
)
def test_should_refuse_catalog_when_frozen_catalog_blobs_are_inconsistent_or_malformed(
    tmp_path: Path, case: str, expected_code: str
) -> None:
    # Given: a frozen commit with a missing engine, duplicate route row, or empty anchors JSON.
    repo, base = _init_fixture_repo(tmp_path)
    if case == "missing-engine":
        doc = json.loads((repo / "spec/engines.json").read_text("utf-8"))
        doc["engines"] = [row for row in doc["engines"] if row["engine_id"] != "cpp_hip"]
        change: dict[str, str | None] = {"spec/engines.json": json.dumps(doc) + "\n"}
    elif case == "duplicate-route":
        doc = json.loads((repo / "benchmarks/route-names.json").read_text("utf-8"))
        burn_cpu = next(row for row in doc["routes"] if row["backend_id"] == "burn_flex")
        doc["routes"] = [
            burn_cpu if row["backend_id"] == "burn_rocm" else row for row in doc["routes"]
        ]
        change = {"benchmarks/route-names.json": json.dumps(doc) + "\n"}
    else:
        change = {"benchmarks/comparison-anchors.json": "{}\n"}
    broken_tip = _commit_files(repo, change, f"break catalog: {case}")
    # When: compute_affected_routes and the CLI diff base..broken_tip.
    # Then: both refuse fail-closed rather than issuing an incomplete rerun list.
    with pytest.raises(AffectedRoutesError, match=re.escape(expected_code)):
        compute_affected_routes(repo, base, broken_tip, recorded_at=_FIXED_DATE)
    rc = main(
        [
            "--repository-root",
            str(repo),
            "--base",
            base,
            "--head",
            broken_tip,
            "--date",
            _FIXED_DATE,
        ]
    )
    assert rc == 1


@pytest.mark.parametrize(
    "bad_date",
    (
        pytest.param("not-a-date", id="arbitrary-string"),
        pytest.param("2026-02-30T00:00:00Z", id="impossible-calendar-date"),
        pytest.param("2026-12-08", id="date-without-time"),
        pytest.param("2026-12-08T15:00:00+02:00", id="non-z-offset"),
    ),
)
def test_should_reject_invalid_utc_date_when_override_is_malformed(
    tmp_path: Path, bad_date: str
) -> None:
    # Given: a valid frozen Git repository and a malformed --date override.
    repo, base = _init_fixture_repo(tmp_path)
    # When: compute_affected_routes and the CLI receive the malformed timestamp.
    # Then: both fail closed with AffectedRoutesError / exit code 1.
    with pytest.raises(AffectedRoutesError, match="UTC"):
        compute_affected_routes(repo, base, base, recorded_at=bad_date)
    rc = main(["--repository-root", str(repo), "--base", base, "--head", base, "--date", bad_date])
    assert rc == 1
