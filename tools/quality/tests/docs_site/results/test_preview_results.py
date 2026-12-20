"""Temporary Git examples exercise the preview results importer; none are measurements."""

from __future__ import annotations

import json
import shutil
import zlib
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    canonical_json_bytes,
    require_object,
)
from kamerton_benchmark.publication.public_rows.export import (
    TrainingResultRequest,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.routes import public_result_routes
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.render import render_markdown
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results

from tools.quality.tests.docs_site.conftest import checkout
from tools.quality.tests.docs_site.results_test_support import (
    ROOT,
    put_run_durations,
)
from tools.quality.tests.docs_site.results_test_support import (
    base_document as _document,
)
from tools.quality.tests.docs_site.results_test_support import (
    fill_did_not_run_rows as _fill_did_not_run_rows,
)
from tools.quality.tests.docs_site.results_test_support import (
    git as _git,
)
from tools.quality.tests.docs_site.results_test_support import (
    pin_checkout as _pin,
)
from tools.quality.tests.docs_site.results_test_support import (
    put_result as _put,
)
from tools.quality.tests.docs_site.results_test_support import (
    release_run_context as _release_run_context,
)
from tools.quality.tests.native_toolchains.fixture_host_support import stage_fixture_git

__all__ = [
    "ROOT",
    "_document",
    "_fill_did_not_run_rows",
    "_git",
    "_pin",
    "_put",
    "_release_run_context",
    "checkout",
]


def commit_synthetic_forward_result(checkout: Path) -> ResultsPin:
    """Install one synthetic data file so the real docs pipeline can test the projection."""
    _git(checkout, "init", "--object-format=sha1", "-q")
    document = _document()
    document["route"] = {
        "engine_id": "rust_educational",
        "backend_id": "cpu_scalar",
        "provider_id": "project_owned_scalar",
        "plan_id": "rust-educational-forward-session",
        "name": "Rust educational",
        "ranked": True,
        "target": "CPU",
        "number_type": "bf16",
    }
    _put(checkout, canonical_json_bytes(document))
    return _pin(checkout)


def test_should_render_exact_pinned_git_bytes_and_roster_order_when_worktree_changes(
    checkout: Path, v010_root: Path
) -> None:
    # Given: a pinned commit with preview, did_not_run, and ran_unusable rows plus edits.
    measured = _put(checkout, canonical_json_bytes(_document()))
    missing = _document()
    missing["profile_id"] = "diagnostic_network_2_batch16384_existing_2a_streams"
    missing["outcome"] = "did_not_run"
    missing["measurements"] = {"reason_code": "out_of_memory"}
    missing["output_check"] = forward_output_check(
        outcome="not_checked", reason_code="did_not_run", tolerance_status=None
    )
    _put(checkout, canonical_json_bytes(missing))
    unusable = _document()
    unusable["profile_id"] = "network_2_batch16384_adamw32"
    unusable["operation"] = "ordinary_train_session_completed_work_v1"
    unusable["outcome"] = "ran_unusable"
    unusable["measurements"] = {"reason_code": "measurement_unavailable"}
    unusable["output_check"] = training_output_check()
    _put(checkout, canonical_json_bytes(unusable))
    first = _pin(checkout)
    measured.write_bytes(b"uncommitted private data")
    second = _pin(checkout)
    _git(checkout, "replace", first.revision, second.revision)
    # When: both the docs page and repository front page project the pinned commit.
    projected = read_preview_results(v010_root, first)
    readme = projected.markdown(repository_front_page=True)
    html, _ = render_markdown(projected.markdown())
    # Then: both preserve canonical roster order, ignore replacement refs, and refuse corrupt pins.
    expected_plan_order = [route.plan_id for route in public_result_routes(ROOT)]
    seen_plan_order = list(dict.fromkeys(row.identity.plan_id for row in projected.rows))
    assert seen_plan_order == expected_plan_order
    assert projected.rows[0].engine == "Kamerton's .NET educational engine"
    assert projected.rows[-1].engine == "PyTorch (eager) (unranked comparison)"
    expected = "Preview: 122.5 ns per forward pass · 8 runs, spread 1.0%"
    assert expected in html and expected in readme
    assert "Did not run: out of memory" in html and "Did not run: out of memory" in readme
    assert (
        "Ran without a usable measurement" in html and "Ran without a usable measurement" in readme
    )
    assert "Partial results: some planned points lack a result file." in html
    assert "No result file" in html and "No result file yet" not in html
    assert first.revision in html and first.revision not in readme
    assert f"{first.revision}/results/{measured.name}" in html
    assert f"](results/{measured.name}?raw=1)" in readme
    record = projected.record()
    assert record["results_commit"] == first.revision and record["roster_complete"] is False
    with pytest.raises(ValueError, match="complete preview results"):
        read_preview_results(v010_root, first, requirement="complete")
    with pytest.raises(ValueError, match="exact content-addressed"):
        read_preview_results(v010_root, second)


def test_should_reject_corrupt_git_object_when_loose_blob_payload_is_altered(
    checkout: Path, v010_root: Path
) -> None:
    # Given: a pinned commit whose loose Git blob file has been rewritten with wrong bytes.
    path = _put(checkout, canonical_json_bytes(_document()))
    pin = _pin(checkout)
    identity = _git(checkout, "rev-parse", f"{pin.revision}:results/{path.name}")
    loose = checkout / ".git/objects" / identity[:2] / identity[2:]
    body = b"wrong contents"
    loose.chmod(loose.stat().st_mode | 0o200)
    loose.write_bytes(zlib.compress(f"blob {len(body)}\0".encode("ascii") + body))
    # When: the preview results importer reads the pinned commit.
    # Then: the object hash check refuses the altered Git blob.
    with pytest.raises(ValueError, match="exact Git object bytes"):
        read_preview_results(v010_root, pin)


def test_should_fail_closed_on_explicit_bad_checkout_or_revision_when_reading_results(
    checkout: Path,
) -> None:
    # Given: an empty pinned commit, a missing folder, a subdirectory, and an absent commit ID.
    empty = _pin(checkout)
    subdirectory = checkout / "nested"
    subdirectory.mkdir()
    # When: preview results are read for none, empty, unavailable, non-toplevel, and absent pins.
    record = read_preview_results(ROOT, empty).record()
    # Then: none/empty return empty states, while every explicit bad input fails closed.
    assert read_preview_results(ROOT, None).record()["results_commit"] is None
    assert record["results"] == [] and record["results_commit"] == empty.revision
    unavailable = ResultsPin(checkout / "unavailable", empty.revision)
    with pytest.raises(ValueError, match="results checkout is unavailable"):
        read_preview_results(ROOT, unavailable)
    with pytest.raises(ValueError, match="results checkout is unavailable"):
        read_preview_results(ROOT, ResultsPin(subdirectory, empty.revision))
    with pytest.raises(ValueError, match="results revision is unavailable"):
        read_preview_results(ROOT, ResultsPin(checkout, "0" * 40))
    with pytest.raises(ValueError, match="full lowercase"):
        ResultsPin(checkout, "HEAD")
    with pytest.raises(ValueError, match="results checkout is unavailable"):
        products(ROOT, unavailable, results_requirement="complete")


def _single_ranked_route_root(checkout: Path) -> Path:
    root = checkout.parent / (checkout.name + "-settings")
    profiles = root / "benchmarks/profiles"
    profiles.mkdir(parents=True)
    _git(root, "init", "--object-format=sha1", "-q")
    stage_fixture_git(root)
    (root / "VERSION").write_text("0.1.0\n", encoding="ascii")
    (root / "spec").mkdir()
    shutil.copy2(ROOT / "spec/engines.json", root / "spec/engines.json")
    shutil.copy2(ROOT / "spec/python-package-layout.json", root / "spec/python-package-layout.json")
    for name in (
        "network-2-batch1.json",
        "network-2-batch16384.json",
        "training-network-2-batch16384-adamw32.json",
    ):
        shutil.copy2(ROOT / "benchmarks/profiles" / name, profiles / name)
    plans = root / "benchmarks/plans"
    anchors = plans / "comparison-anchors"
    anchors.mkdir(parents=True)
    shutil.copy2(ROOT / "benchmarks/plans/cpp-hip-forward-session.json", plans)
    for anchor_file in (ROOT / "benchmarks/plans/comparison-anchors").glob("*.json"):
        shutil.copy2(anchor_file, anchors / anchor_file.name)
    benchmarks = root / "benchmarks"
    shutil.copy2(ROOT / "benchmarks/forward-session-settings.json", benchmarks)
    names = json.loads((ROOT / "benchmarks/route-names.json").read_bytes())
    names["routes"] = [item for item in names["routes"] if item["engine_id"] == "cpp_hip"]
    (benchmarks / "route-names.json").write_text(json.dumps(names), encoding="utf-8")
    shutil.copy2(ROOT / "benchmarks/comparison-anchors.json", benchmarks)
    definition = json.loads((ROOT / "benchmarks/benchmark-definition.json").read_bytes())
    definition["timing_plans"] = [
        item
        for item in definition["timing_plans"]
        if item["path"]
        in {
            "benchmarks/plans/cpp-hip-forward-session.json",
            "benchmarks/forward-session-settings.json",
        }
    ]
    (benchmarks / "benchmark-definition.json").write_text(json.dumps(definition), encoding="utf-8")
    return root


def test_should_include_failed_points_and_fail_if_anchor_plan_missing_when_complete(
    checkout: Path,
) -> None:
    # Given: a complete minimal roster where every planned route and point reports did_not_run.
    root = _single_ranked_route_root(checkout)
    _fill_did_not_run_rows(root, checkout)
    pin = _pin(checkout)
    # When: preview results are read with complete and release requirements.
    results = read_preview_results(root, pin, requirement="complete")
    # Then: complete passes without scores, release refuses, and a missing anchor plan fails.
    assert results.complete and len(results.rows) == len(public_result_routes(root)) * 3
    assert {row.status for row in results.rows} == {"did_not_run"}
    assert all("ns/" not in row.display for row in results.rows)
    with pytest.raises(ValueError, match="lack reviewed release reproduction metadata"):
        read_preview_results(root, pin, requirement="release")
    (root / "benchmarks/plans/comparison-anchors/pytorch_rocm_bf16.json").unlink()
    with pytest.raises(BenchmarkError, match="missing comparison anchor plan file"):
        read_preview_results(root, pin, requirement="complete")


def test_should_keep_publication_ineligible_and_show_plain_runtime_when_release_complete(
    checkout: Path,
) -> None:
    # Given: a complete minimal roster with reviewed release reproduction metadata.
    root = _single_ranked_route_root(checkout)
    code_scope = root / "src/cpp/hip"
    code_scope.mkdir(parents=True)
    shutil.copy2(ROOT / "src/cpp/hip/README.md", code_scope)
    source = _pin(root)
    source_tree = _git(root, "rev-parse", f"{source.revision}^{{tree}}")
    measured = _document()
    measured["run_context"] = _release_run_context(source.revision, source_tree)
    measured_path = _put(checkout, canonical_json_bytes(measured))
    _fill_did_not_run_rows(
        root,
        checkout,
        skip=frozenset(
            {("cpp-hip-forward-session", "diagnostic_network_2_batch1_existing_2a_streams")}
        ),
    )
    put_run_durations(checkout, ("cpp-hip",), source_commit=source.revision)
    data = _pin(checkout)
    full_pin = ResultsPin(checkout, data.revision, source.revision)
    # When: preview results are read with and without the independent source pin or source_tree.
    projected = read_preview_results(root, full_pin, requirement="release")
    record = projected.record()
    markdown = projected.markdown()
    measured_path.unlink()
    require_object(measured["run_context"], "run context")["source_tree"] = {
        "status": "not_recorded",
        "value": None,
    }
    _put(checkout, canonical_json_bytes(measured))
    without_tree = _pin(checkout)
    # Then: metadata completeness requires source_tree, grants no authority, and shows plain names.
    assert record["release_metadata_complete"] is True
    assert record["publication_eligible"] is False
    assert f"Git tree `{source_tree}`" in markdown
    assert "C++ HIP 1.2.3 (native)" in markdown and "cpp_hip 1.2.3" not in markdown
    with pytest.raises(ValueError, match="lack reviewed release reproduction metadata"):
        read_preview_results(root, data, requirement="release")
    with pytest.raises(ValueError, match="lack reviewed release reproduction metadata"):
        read_preview_results(
            root,
            ResultsPin(checkout, without_tree.revision, source.revision),
            requirement="release",
        )


def test_should_project_unranked_pytorch_training_rows_with_exact_label_when_cpu_and_rocm_exist(
    checkout: Path,
) -> None:
    # Given: a Git-backed roster with both PyTorch CPU and ROCm unranked comparison anchor plans.
    root = _single_ranked_route_root(checkout)
    _pin(root)
    # When: training rows are exported and projected through the preview results reader.
    with pytest.raises(BenchmarkError, match="active roster"):
        public_training_result_row(
            TrainingResultRequest(
                root, None, "pytorch_cpu_bf16-forward-session", "network_2_batch16384_adamw32"
            )
        )
    for target_id, device in (("cpu", "CPU"), ("rocm", "GPU")):
        row = _document()
        row["route"] = {
            "engine_id": "python_pytorch",
            "backend_id": "pytorch",
            "provider_id": "torch",
            "target": device,
            "number_type": "bf16",
            "plan_id": f"pytorch_{target_id}_bf16",
            "name": "PyTorch",
            "ranked": False,
        }
        row["profile_id"] = "network_2_batch16384_adamw32"
        row["operation"] = "ordinary_train_session_completed_work_v1"
        row["training_label"] = "trained weights, not complete optimizer state"
        unavailable = public_training_result_row(
            TrainingResultRequest(
                root, None, f"pytorch_{target_id}_bf16", "network_2_batch16384_adamw32"
            )
        )
        assert unavailable["outcome"] == "did_not_run" and unavailable["measurements"] == {
            "reason_code": "no_run"
        }
        assert (unavailable["route"], unavailable["training_label"]) == (
            row["route"],
            row["training_label"],
        )
        measurements = require_object(row["measurements"], "measurements")
        measurements["unit"] = "ns/training-step"
        row["output_check"] = training_output_check(
            repeatability={"status": "matched", "scope": "trained_weights_only", "repeat_count": 8}
        )
        row["run_context"] = {
            "format_version": 1,
            "command": {
                "status": "recorded",
                "template_id": "preview_training_network2_batch16384_adamw32_v1",
            },
            "source_revision": {"status": "not_recorded", "value": None},
            "source_tree": {"status": "not_recorded", "value": None},
            "machine": {"status": "not_recorded", "class": None, "power_mode": None},
            "runtime": {
                "status": "recorded",
                "id": "python_pytorch",
                "version": "2.3.4",
                "mode": "eager",
            },
            "known_defects": {"status": "not_reviewed", "ids": []},
        }
        _put(checkout, canonical_json_bytes(row))
    results = read_preview_results(root, _pin(checkout))
    # Then: both CPU and GPU rows render unranked with the exact weights-only label and eager mode.
    measured = [row for row in results.rows if row.status == "preview"]
    assert {row.device for row in measured} == {"CPU", "GPU"}
    assert {row.identity.provider_id for row in measured} == {"torch"}
    assert all(row.unranked_comparison for row in measured)
    for page in (results.markdown(), results.markdown(repository_front_page=True)):
        assert page.count("trained weights, not complete optimizer state") == len(measured)
        assert page.count("PyTorch 2.3.4 (eager)") == len(measured)
        assert "Kamerton's PyTorch" not in page


@pytest.mark.parametrize(
    "variation",
    [
        pytest.param("private", id="private-field"),
        pytest.param("noncanonical", id="noncanonical-json"),
        pytest.param("duplicate", id="duplicate-point"),
        pytest.param("symlink", id="symlink-entry"),
        pytest.param("unplanned", id="unplanned-point"),
    ],
)
def test_should_refuse_invalid_pinned_commit_when_docs_builder_reads_results(
    checkout: Path, v010_root: Path, variation: str
) -> None:
    # Given: a pinned results commit containing one forbidden variation.
    document = _document()
    path = _put(checkout, canonical_json_bytes(document))
    if variation == "private":
        require_object(document["route"], "route")["hostname"] = "hidden-private-name"
        _put(checkout, canonical_json_bytes(document))
        error = "unexpected or missing public result field"
    elif variation == "noncanonical":
        _put(checkout, canonical_json_bytes(document) + b"\n")
        error = "public benchmark result is not canonical JSON"
    elif variation == "duplicate":
        require_object(document["measurements"], "measurements")["median"] = "144"
        _put(checkout, canonical_json_bytes(document))
        error = "repeats or adds an unplanned"
    elif variation == "symlink":
        path.with_name("0" * 64 + ".json").symlink_to(path.name)
        error = "noncanonical file or a nonregular"
    else:
        document["profile_id"] = "diagnostic_network_1_batch1_existing_2a_streams"
        _put(checkout, canonical_json_bytes(document))
        error = "not for one of the three"
    # When: the docs site builder reads the invalid pinned results commit.
    # Then: the builder refuses with the exact variation message and leaks no private strings.
    with pytest.raises(ValueError, match=error) as caught:
        products(v010_root, _pin(checkout))
    assert "hidden-private-name" not in str(caught.value)


def test_should_render_failed_checks_without_numbers_and_julia_gpu_defect_when_projected(
    checkout: Path, v010_root: Path
) -> None:
    # Given: a failed-checks ran_unusable row and a Julia GPU row with its reviewed XLA defect.
    failed = _document()
    failed["outcome"] = "ran_unusable"
    failed["measurements"] = {"reason_code": "failed_precision"}
    failed["output_check"] = forward_output_check(
        outcome="not_checked", reason_code="no_reference_check_recorded", tolerance_status=None
    )
    _put(checkout, canonical_json_bytes(failed))
    julia = _document()
    julia["route"] = {
        "engine_id": "julia",
        "backend_id": "reactant_xla",
        "provider_id": "reactant_project_owned_optimizer",
        "plan_id": "julia-gpu-forward-session",
        "name": "Julia Reactant",
        "ranked": True,
        "target": "GPU",
        "number_type": "bf16",
    }
    julia["run_context"] = {
        "format_version": 1,
        "command": {"status": "recorded", "template_id": "preview_forward_network2_batch1_v1"},
        "source_revision": {"status": "not_recorded", "value": None},
        "source_tree": {"status": "not_recorded", "value": None},
        "machine": {"status": "recorded", "class": "workstation", "power_mode": "balanced"},
        "runtime": {"status": "not_applicable", "id": None, "version": None, "mode": None},
        "known_defects": {
            "status": "reviewed",
            "ids": ["julia_reactant_gpu_xla_tuning_off_gfx1151"],
        },
    }
    _put(checkout, canonical_json_bytes(julia))
    # When: preview results render to Markdown and repository front-page text.
    projected = read_preview_results(v010_root, _pin(checkout))
    # Then: failed-checks renders cleanly without numbers and Julia GPU discloses its XLA defect.
    failed_row = next(row for row in projected.rows if row.status == "ran_unusable")
    assert failed_row.display == "Ran without a usable measurement: precision check failed"
    assert "ns/" not in failed_row.display
    for page in (projected.markdown(), projected.markdown(repository_front_page=True)):
        assert "Ran without a usable measurement: precision check failed" in page
        assert "Known defects: Julia Reactant runs XLA with tuning switched off on gfx1151" in page
        assert "No known defects reported" not in page
