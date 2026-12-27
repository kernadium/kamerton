"""Verify Question 23 v0.1.0 stored-result notes bind strictly to the published v0.1.0 run."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes
from kamerton_benchmark.publication.public_rows.validation import V010_PUBLIC_VERSION
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.results import (
    REVIEWED_ROUTE_TIME_NOTES,
    V010_PUBLIC_RESULTS_REVISION,
    ResultsPin,
    read_preview_results,
)
from kamerton_quality.docs_site.results import (
    limitations as results_limitations,
)

from tools.quality.tests.docs_site.results.test_reused_v010_results_policy import (
    _bind_v010_constants,
    _stage_reused_history,
)
from tools.quality.tests.docs_site.results_test_support import (
    N2_B1,
    N2_TRAIN,
    forward_row,
    git,
    pin_checkout,
    put_result,
    release_run_context,
    training_row,
)

# Independent approved literals so production text drift fails the test.
_EXPECTED_RESULTS_REVISION = "918e034a7a7c40befac2e5d6c80dd5c86dcf8087"
_EXPECTED_JAX_TUNING_NOTE = (
    "In this run all 315 saved compiler choices matched the first candidate. We cannot tell "
    "whether tuning found the fastest kernels. The benchmark used the host clock to time the "
    "kernels that ran."
)
_EXPECTED_PYTORCH_AUTOCAST_NOTE = (
    "For BF16 prediction, this run used autocast. It converted the FP32 weight matrices to "
    "BF16 on every call (50 matrices for network 2), even at batch size 1. These conversions "
    "can be done once at load time instead. We have not measured the effect on these times."
)
_EXPECTED_PYTORCH_WITH_AUTOCAST = (
    "PyTorch ran in eager mode without torch.compile, with this benchmark's BF16 and thread "
    "settings. ROCm TunableOp was off; AdamW used its default, non-fused implementation. "
    f"{_EXPECTED_PYTORCH_AUTOCAST_NOTE} "
    "The harness sets KMP_AFFINITY=disabled on the PyTorch CPU and ROCm routes so the ROCm OpenMP "
    "runtime leaves the main thread's assigned CPU mask unchanged. Each result records its own "
    "thread environment. In a focused CPU linear-layer probe on this processor, oneDNN used "
    "native AVX-512 BF16 instructions. Some of our CPU routes widen operands and multiply in "
    "FP32; we did not trace every route or shape."
)
_EXPECTED_PYTORCH_BASE = (
    "PyTorch ran in eager mode without torch.compile, with this benchmark's BF16 and thread "
    "settings. ROCm TunableOp was off; AdamW used its default, non-fused implementation. The "
    "harness sets KMP_AFFINITY=disabled on the PyTorch CPU and ROCm routes so the ROCm OpenMP "
    "runtime leaves the main thread's assigned CPU mask unchanged. Each result records its own "
    "thread environment. In a focused CPU linear-layer probe on this processor, oneDNN used "
    "native AVX-512 BF16 instructions. Some of our CPU routes widen operands and multiply in "
    "FP32; we did not trace every route or shape."
)


def _plain_html(page: bytes) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", page.decode("utf-8"))).split())


def _measured_row(
    plan_id: str,
    profile_id: str,
    version: str,
    rev: str,
    tree: str,
) -> JsonObject:
    row = (
        training_row(plan_id, "6590000000", None)
        if profile_id == N2_TRAIN
        else forward_row(plan_id, profile_id, "18600000", None)
    )
    row["kamerton_version"] = version
    context = release_run_context(rev, tree)
    template_id = (
        "preview_training_network2_batch16384_adamw32_v1"
        if profile_id == N2_TRAIN
        else "preview_forward_network2_batch1_v1"
    )
    context["command"] = {"status": "recorded", "template_id": template_id}
    if plan_id.startswith("pytorch_") and profile_id == N2_TRAIN:
        row["training_label"] = "trained weights, not complete optimizer state"
        row["output_check"] = {
            "difference_share_lower_bound": False,
            "distinct_example_count": None,
            "largest_difference_share_of_median": None,
            "limit_share_of_median": None,
            "outcome": "not_checked",
            "reason_code": "training_not_compared_with_reference",
            "repeatability": {
                "repeat_count": 3,
                "scope": "trained_weights_only",
                "status": "matched",
            },
            "scope": "training_not_compared_with_reference",
            "tolerance_reason": None,
            "tolerance_status": None,
        }
    if plan_id.startswith("pytorch_"):
        context["runtime"] = {
            "status": "recorded",
            "id": "python_pytorch",
            "version": "2.11.0",
            "mode": "eager",
        }
    else:
        context["runtime"] = {"status": "not_applicable", "id": None, "version": None, "mode": None}
    row["run_context"] = context
    return row


def _new_results_checkout(path: Path) -> Path:
    path.mkdir()
    git(path, "init", "-q")
    return path


def test_should_render_v010_pytorch_and_jax_notes_when_published_v010_profiles_match(
    tmp_path: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a v0.1.2 site pinned to both v0.1.0 source and the published v0.1.0 results revision
    # with measured JAX GPU training (N2_TRAIN) and PyTorch BF16 batch-1 prediction (N2_B1) rows.
    assert V010_PUBLIC_RESULTS_REVISION == _EXPECTED_RESULTS_REVISION
    repo, _, (v010_rev, v010_tree), _, (rel_rev, _) = _stage_reused_history(
        tmp_path, release_version="0.1.2"
    )
    _bind_v010_constants(monkeypatch, v010_rev, v010_tree)
    put_result(
        checkout,
        canonical_json_bytes(
            _measured_row(
                "python-jax-gpu-forward-session", N2_TRAIN, V010_PUBLIC_VERSION, v010_rev, v010_tree
            )
        ),
    )
    put_result(
        checkout,
        canonical_json_bytes(
            _measured_row("pytorch_rocm_bf16", N2_B1, V010_PUBLIC_VERSION, v010_rev, v010_tree)
        ),
    )
    pinned = pin_checkout(checkout)
    monkeypatch.setattr(results_limitations, "V010_PUBLIC_RESULTS_REVISION", pinned.revision)
    pin = ResultsPin(checkout, pinned.revision, rel_rev, earlier_public_source_revision=v010_rev)

    # When: projecting results and rendering the full docs site.
    projected = read_preview_results(repo, pin)
    built = products(repo, pin)
    readme_md = projected.markdown(repository_front_page=True)
    results_plain = _plain_html(built["results.html"])
    limitations_plain = _plain_html(built["limitations.html"])

    # Then: JAX GPU carries the exact v0.1.0 tuning note with code_owner='unknown', and PyTorch
    # carries the exact autocast sentence directly after the AdamW sentence on all surfaces.
    assert "python-jax-gpu" not in REVIEWED_ROUTE_TIME_NOTES
    jax_entries = [
        entry for entry in projected.slow_engine_limitations if entry.route_id == "python-jax-gpu"
    ]
    assert len(jax_entries) == 1
    assert jax_entries[0].where_time_goes == _EXPECTED_JAX_TUNING_NOTE
    assert jax_entries[0].code_owner == "unknown"
    assert projected.pytorch_limitations_paragraph == _EXPECTED_PYTORCH_WITH_AUTOCAST
    for rendered in (readme_md, results_plain, limitations_plain):
        assert _EXPECTED_JAX_TUNING_NOTE in rendered
        assert _EXPECTED_PYTORCH_WITH_AUTOCAST in rendered
    assert f"| {_EXPECTED_JAX_TUNING_NOTE} | unknown |" in readme_md


def test_should_omit_v010_notes_when_results_revision_differs_on_same_v010_source(
    tmp_path: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a v0.1.2 site pinned to the SAME v0.1.0 source commit with measured JAX GPU N2_TRAIN
    # and PyTorch BF16 N2_B1 rows, but from a DIFFERENT results revision than the published one.
    repo, _, (v010_rev, v010_tree), _, (rel_rev, _) = _stage_reused_history(
        tmp_path, release_version="0.1.2"
    )
    _bind_v010_constants(monkeypatch, v010_rev, v010_tree)
    put_result(
        checkout,
        canonical_json_bytes(
            _measured_row(
                "python-jax-gpu-forward-session", N2_TRAIN, V010_PUBLIC_VERSION, v010_rev, v010_tree
            )
        ),
    )
    put_result(
        checkout,
        canonical_json_bytes(
            _measured_row("pytorch_cpu_bf16", N2_B1, V010_PUBLIC_VERSION, v010_rev, v010_tree)
        ),
    )
    pinned = pin_checkout(checkout)
    assert pinned.revision != V010_PUBLIC_RESULTS_REVISION
    pin = ResultsPin(checkout, pinned.revision, rel_rev, earlier_public_source_revision=v010_rev)

    # When: projecting results and rendering the docs site for this non-published results commit.
    projected = read_preview_results(repo, pin)
    built = products(repo, pin)

    # Then: neither v0.1.0-published-run note appears anywhere despite matching source commit.
    assert projected.pytorch_limitations_paragraph == _EXPECTED_PYTORCH_BASE
    jax_entries = [
        entry for entry in projected.slow_engine_limitations if entry.route_id == "python-jax-gpu"
    ]
    assert len(jax_entries) == 1
    assert jax_entries[0].where_time_goes is None
    assert jax_entries[0].code_owner == "unknown"
    for rendered in (
        projected.markdown(repository_front_page=True),
        _plain_html(built["results.html"]),
        _plain_html(built["limitations.html"]),
    ):
        assert _EXPECTED_JAX_TUNING_NOTE not in rendered
        assert _EXPECTED_PYTORCH_AUTOCAST_NOTE not in rendered
        assert _EXPECTED_PYTORCH_BASE in rendered


def test_should_omit_v010_notes_when_only_other_profiles_or_fresh_results_are_measured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: (1) a matching v0.1.0 source and results revision that measures ONLY wrong points
    # (JAX GPU batch-1 forward without training, PyTorch training without batch-1 forward), and
    # (2) a fresh 0.2.0 checkout with measured JAX GPU N2_TRAIN and PyTorch BF16 N2_B1 rows.
    wrong_repo, _, (v010_rev, v010_tree), _, (rel_rev, _) = _stage_reused_history(
        tmp_path / "wrong-points", release_version="0.1.2"
    )
    _bind_v010_constants(monkeypatch, v010_rev, v010_tree)
    wrong_checkout = _new_results_checkout(tmp_path / "wrong-points-results")
    put_result(
        wrong_checkout,
        canonical_json_bytes(
            _measured_row(
                "python-jax-gpu-forward-session", N2_B1, V010_PUBLIC_VERSION, v010_rev, v010_tree
            )
        ),
    )
    put_result(
        wrong_checkout,
        canonical_json_bytes(
            _measured_row("pytorch_rocm_bf16", N2_TRAIN, V010_PUBLIC_VERSION, v010_rev, v010_tree)
        ),
    )
    wrong_pinned = pin_checkout(wrong_checkout)
    monkeypatch.setattr(results_limitations, "V010_PUBLIC_RESULTS_REVISION", wrong_pinned.revision)

    # When: projecting the wrong-point-only pinned v0.1.0 view and a fresh 0.2.0 run.
    wrong_projected = read_preview_results(
        wrong_repo,
        ResultsPin(
            wrong_checkout,
            wrong_pinned.revision,
            rel_rev,
            earlier_public_source_revision=v010_rev,
        ),
    )
    fresh_repo, _, (f_v010_rev, f_v010_tree), _, (fresh_rev, fresh_tree) = _stage_reused_history(
        tmp_path / "fresh", release_version="0.2.0"
    )
    _bind_v010_constants(monkeypatch, f_v010_rev, f_v010_tree)
    fresh_checkout = _new_results_checkout(tmp_path / "fresh-results")
    put_result(
        fresh_checkout,
        canonical_json_bytes(
            _measured_row(
                "python-jax-gpu-forward-session", N2_TRAIN, "0.2.0", fresh_rev, fresh_tree
            )
        ),
    )
    put_result(
        fresh_checkout,
        canonical_json_bytes(
            _measured_row("pytorch_rocm_bf16", N2_B1, "0.2.0", fresh_rev, fresh_tree)
        ),
    )
    fresh_pinned = pin_checkout(fresh_checkout)
    # Match the results revision so dropping strict_reused_v010 alone fails this check.
    monkeypatch.setattr(results_limitations, "V010_PUBLIC_RESULTS_REVISION", fresh_pinned.revision)
    fresh_projected = read_preview_results(
        fresh_repo, ResultsPin(fresh_checkout, fresh_pinned.revision, fresh_rev)
    )

    # Then: neither the wrong-point-only v0.1.0 pin nor the fresh 0.2.0 run emits either note.
    for projected in (wrong_projected, fresh_projected):
        assert projected.pytorch_limitations_paragraph == _EXPECTED_PYTORCH_BASE
        jax_entries = [
            entry
            for entry in projected.slow_engine_limitations
            if entry.route_id == "python-jax-gpu"
        ]
        assert len(jax_entries) == 1
        assert jax_entries[0].where_time_goes is None
        assert jax_entries[0].code_owner == "unknown"
        rendered_md = projected.markdown(repository_front_page=True)
        assert _EXPECTED_JAX_TUNING_NOTE not in rendered_md
        assert _EXPECTED_PYTORCH_AUTOCAST_NOTE not in rendered_md
        assert _EXPECTED_PYTORCH_BASE in rendered_md
