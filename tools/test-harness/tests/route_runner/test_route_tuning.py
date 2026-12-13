"""GPU-free unit tests for route_runner tuning-store inspection and isolated plan execution."""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.route_runner import tuning as route_tuning
from kamerton_benchmark.route_runner.tuning import WorkloadFillScope, tuning_store_populated
from kamerton_benchmark.route_runner.tuning_markers import record_filled_workload
from kamerton_benchmark.storage.store import FileStore

_REPO_ROOT = Path(__file__).resolve().parents[4]
_TEST_SCOPE = WorkloadFillScope("route-test", "w" * 64)
_REAL_JAX_CONTEXT: JsonObject = {
    "device": "gfx1151",
    "target": "rocm",
    "driver": "71626385",
    "loaded_gpu_libraries": ["libamdhip64.so.7"],
    "packages": {"jax": "0.12.0"},
    "python": "3.14.10",
    "xla_flags": "",
    "locks": {"python_jax": "a" * 64},
}


def _write_jax_namespace(
    store: Path, namespace: str, *, context: JsonObject | None = None, write_fusion: bool = False
) -> Path:
    ns_dir = store / "jax-autotune" / namespace
    ns_dir.mkdir(parents=True, exist_ok=True)
    if context is not None:
        (ns_dir / "context.json").write_text(json.dumps(context, sort_keys=True), encoding="utf-8")
    fusion_dir = ns_dir / "xla_gpu_per_fusion_autotune_cache_dir"
    fusion_dir.mkdir(exist_ok=True)
    if write_fusion:
        (fusion_dir / "fusion.pb").write_bytes(b"cached")
    return ns_dir


def test_should_detect_real_jax_reactant_and_triton_tuning_stores_when_checking_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: cold, populated, and partial JAX, Reactant, and Triton tuning-store directories.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    cold = tmp_path / "cold"
    assert tuning_store_populated(cold, ("jax-autotune",), xla=True, scope=_TEST_SCOPE) is False
    assert (
        tuning_store_populated(cold, ("triton-tile-choices",), xla=False, scope=_TEST_SCOPE)
        is False
    )

    reactant_level0 = tmp_path / "reactant-level0"
    r0_dir = reactant_level0 / "reactant-autotune" / "device-contexts" / "ctx-a"
    r0_dir.mkdir(parents=True)
    (r0_dir / "context.json").write_text(json.dumps({"autotune_level": "0"}), encoding="utf-8")

    reactant_level4 = tmp_path / "reactant-level4"
    r4_dir = reactant_level4 / "reactant-autotune" / "device-contexts" / "ctx-a"
    (r4_dir / "xla_gpu_per_fusion_autotune_cache_dir").mkdir(parents=True)
    (r4_dir / "context.json").write_text(json.dumps({"autotune_level": "4"}), encoding="utf-8")
    (r4_dir / "xla_gpu_per_fusion_autotune_cache_dir" / "fusion.pb").write_bytes(b"cached")
    record_filled_workload(reactant_level4, ("reactant-autotune",), xla=True, scope=_TEST_SCOPE)

    mixed_siblings = tmp_path / "mixed-siblings"
    for name, level in (("ctx-a", "0"), ("ctx-b", "4")):
        folder = mixed_siblings / "reactant-autotune" / "device-contexts" / name
        folder.mkdir(parents=True)
        (folder / "context.json").write_text(
            json.dumps({"autotune_level": level}), encoding="utf-8"
        )

    jax_populated = tmp_path / "jax-populated"
    _write_jax_namespace(jax_populated, "a" * 64, context=_REAL_JAX_CONTEXT, write_fusion=True)
    record_filled_workload(jax_populated, ("jax-autotune",), xla=True, scope=_TEST_SCOPE)

    jax_cold_context = tmp_path / "jax-cold-context"
    _write_jax_namespace(jax_cold_context, "b" * 64, context=_REAL_JAX_CONTEXT, write_fusion=False)

    triton_store = tmp_path / "triton-store"
    triton_root = triton_store / "triton-tile-choices"
    triton_root.mkdir(parents=True)

    # When: checking whether each store is populated for XLA or non-XLA routes.
    reactant0_ok = tuning_store_populated(
        reactant_level0, ("reactant-autotune",), xla=True, scope=_TEST_SCOPE
    )
    reactant4_ok = tuning_store_populated(
        reactant_level4, ("reactant-autotune",), xla=True, scope=_TEST_SCOPE
    )
    mixed_ok = tuning_store_populated(
        mixed_siblings, ("reactant-autotune",), xla=True, scope=_TEST_SCOPE
    )
    jax_ok = tuning_store_populated(jax_populated, ("jax-autotune",), xla=True, scope=_TEST_SCOPE)
    jax_cold_ok = tuning_store_populated(
        jax_cold_context, ("jax-autotune",), xla=True, scope=_TEST_SCOPE
    )
    triton_empty_ok = tuning_store_populated(
        triton_store, ("triton-tile-choices",), xla=False, scope=_TEST_SCOPE
    )
    (triton_root / "machine.json").write_bytes(b'{"choices":{}}')
    record_filled_workload(triton_store, ("triton-tile-choices",), xla=False, scope=_TEST_SCOPE)
    triton_populated_ok = tuning_store_populated(
        triton_store, ("triton-tile-choices",), xla=False, scope=_TEST_SCOPE
    )

    # Then: real populated JAX/Reactant/Triton pass; cold JAX context and empty Triton fail.
    assert reactant0_ok is True
    assert reactant4_ok is True
    assert mixed_ok is False
    assert jax_ok is True
    assert jax_cold_ok is False
    assert triton_empty_ok is False
    assert triton_populated_ok is True


@pytest.mark.parametrize(
    ("root_name", "relative_file"),
    [
        pytest.param(
            "jax-autotune",
            "ns-a/xla_gpu_per_fusion_autotune_cache_dir",
            id="jax-regular-file-named-cache-dir",
        ),
        pytest.param(
            "reactant-autotune",
            "device-contexts/ctx-a/xla_gpu_per_fusion_autotune_cache_dir",
            id="reactant-regular-file-named-cache-dir",
        ),
    ],
)
def test_should_return_false_when_choice_directory_name_is_a_regular_file(
    tmp_path: Path, root_name: str, relative_file: str
) -> None:
    # Given: a regular file literally named xla_gpu_per_fusion_autotune_cache_dir, not a folder.
    store = tmp_path / "regular-file-store"
    target = store / root_name / relative_file
    target.parent.mkdir(parents=True)
    target.write_bytes(b"not-a-directory")

    # When: checking whether the XLA tuning store is populated.
    populated = tuning_store_populated(store, (root_name,), xla=True, scope=_TEST_SCOPE)

    # Then: a regular file bearing the cache directory name never counts as populated choices.
    assert populated is False


@pytest.mark.parametrize(
    ("payload", "expected_message"),
    [
        pytest.param("{corrupt", "malformed XLA tuning context", id="corrupt-json"),
        pytest.param("[]", "malformed XLA tuning context", id="non-object"),
        pytest.param("{}", "lacks autotune_level", id="missing-key"),
        pytest.param('{"autotune_level": false}', "invalid autotune_level", id="bool-false"),
        pytest.param('{"autotune_level": "abc"}', "invalid autotune_level", id="non-numeric"),
        pytest.param('{"autotune_level": -1}', "invalid autotune_level", id="negative"),
    ],
)
def test_should_fail_closed_when_reactant_tuning_context_is_malformed_with_valid_sibling(
    tmp_path: Path, payload: str, expected_message: str
) -> None:
    # Given: a valid Reactant level-0 sibling alongside a malformed sibling context.json.
    store = tmp_path / "reactant-bad"
    good_dir = store / "reactant-autotune" / "device-contexts" / "ctx-a"
    bad_dir = store / "reactant-autotune" / "device-contexts" / "ctx-b"
    good_dir.mkdir(parents=True)
    bad_dir.mkdir(parents=True)
    (good_dir / "context.json").write_text('{"autotune_level": "0"}', encoding="utf-8")
    (bad_dir / "context.json").write_text(payload, encoding="utf-8")

    # When: checking whether the Reactant tuning store is populated.
    with pytest.raises(BenchmarkError, match=expected_message) as failure:
        tuning_store_populated(store, ("reactant-autotune",), xla=True, scope=_TEST_SCOPE)

    # Then: sibling corruption fails closed with BENCH_TUNING_CHOICES_ENTRY instead of passing.
    assert failure.value.code == "BENCH_TUNING_CHOICES_ENTRY"


@pytest.mark.parametrize(
    ("payload", "expected_message"),
    [
        pytest.param("{corrupt", "malformed XLA tuning context", id="jax-corrupt-json"),
        pytest.param("[]", "malformed XLA tuning context", id="jax-non-object"),
        pytest.param('{"device": "gfx1151"}', "lacks string xla_flags", id="jax-missing-xla-flags"),
        pytest.param('{"xla_flags": 4}', "lacks string xla_flags", id="jax-non-string-xla-flags"),
    ],
)
def test_should_fail_closed_when_jax_tuning_context_is_malformed(
    tmp_path: Path, payload: str, expected_message: str
) -> None:
    # Given: a JAX tuning namespace with fusion choices and a corrupt or invalid context.json.
    store = tmp_path / "jax-bad"
    ns_dir = _write_jax_namespace(store, "c" * 64, context=None, write_fusion=True)
    (ns_dir / "context.json").write_text(payload, encoding="utf-8")

    # When: checking whether the JAX tuning store is populated.
    with pytest.raises(BenchmarkError, match=expected_message) as failure:
        tuning_store_populated(store, ("jax-autotune",), xla=True, scope=_TEST_SCOPE)

    # Then: invalid JAX context metadata fails closed with BENCH_TUNING_CHOICES_ENTRY.
    assert failure.value.code == "BENCH_TUNING_CHOICES_ENTRY"


@pytest.mark.parametrize(
    ("root_name", "relative_path", "payload", "expected_message"),
    [
        pytest.param(
            "jax-autotune",
            "context.json",
            '{"xla_flags": ""}',
            "misplaced JAX tuning context context.json",
            id="jax-root-level-context",
        ),
        pytest.param(
            "jax-autotune",
            "ns-a/nested/context.json",
            '{"xla_flags": ""}',
            "misplaced JAX tuning context ns-a/nested/context.json",
            id="jax-nested-context",
        ),
        pytest.param(
            "reactant-autotune",
            "context.json",
            '{"autotune_level": "0"}',
            "misplaced Reactant tuning context context.json",
            id="reactant-root-level-context",
        ),
        pytest.param(
            "reactant-autotune",
            "case-a/context.json",
            '{"autotune_level": "0"}',
            "misplaced Reactant tuning context case-a/context.json",
            id="reactant-missing-device-contexts-prefix",
        ),
        pytest.param(
            "other-xla-autotune",
            "ns-a/context.json",
            '{"xla_flags": ""}',
            "unsupported XLA tuning root 'other-xla-autotune'",
            id="unsupported-xla-root",
        ),
    ],
)
def test_should_fail_closed_when_xla_tuning_context_is_misplaced_or_root_unsupported(
    tmp_path: Path,
    root_name: str,
    relative_path: str,
    payload: str,
    expected_message: str,
) -> None:
    # Given: a stray context.json at an unexpected depth or an unknown XLA tuning root.
    store = tmp_path / "misplaced-store"
    target = store / root_name / relative_path
    target.parent.mkdir(parents=True)
    target.write_text(payload, encoding="utf-8")

    # When: checking whether the XLA tuning store is populated.
    with pytest.raises(BenchmarkError, match=expected_message) as failure:
        tuning_store_populated(store, (root_name,), xla=True, scope=_TEST_SCOPE)

    # Then: misplaced context files and unsupported XLA roots fail closed with entry errors.
    assert failure.value.code == "BENCH_TUNING_CHOICES_ENTRY"


def test_should_queue_lock_and_invoke_run_job_when_executing_plan_in_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a minimal loaded BenchmarkPlan and an isolated FileStore with stubbed run_job.
    lock_file = tmp_path / "machine.lock"
    store_root = tmp_path / "route-store"
    store_root.mkdir()
    fake_plan = BenchmarkPlan(
        plan_id="dotnet-educational-forward-session",
        run_mode="development",
        report_kind="benchmark",
        decision_digests={"MEAS-001": "a" * 64, "SCEN-001": "b" * 64},
        cells=(
            BenchmarkCell(
                cell_id="dotnet-educational-forward-session",
                engine_id="dotnet_educational",
                backend_id="cpu_scalar",
                profile_id="smoke",
                operation="forward",
                phase_id="ordinary_forward_session_completed_work_v1",
                requested_execution={"engine_id": "dotnet_educational"},
                estimated_memory_bytes=1024,
                iteration_batch_size=1,
                timeout_seconds=60,
            ),
        ),
        source_path="build/benchmark/plans/fake/plan.json",
        source_byte_count=128,
        source_sha256="c" * 64,
        measurement_parameters={"lock_identity": str(lock_file)},
    )
    captured: list[tuple[str, bool]] = []

    def fake_run_job(
        _root: Path,
        _store: FileStore,
        job: JsonObject,
        _attempt_id: str,
        *,
        retry_abandoned: bool,
        acquired_lock: JsonObject | None = None,
        busy_retries: bool = False,
    ) -> JsonObject:
        del retry_abandoned, busy_retries
        captured.append((str(job["job_id"]), acquired_lock is not None))
        return {"status": "succeeded", "result_bundles": ["results/job/cell/bundle"]}

    monkeypatch.setattr(route_tuning, "load_plan", lambda _root, _path: fake_plan)
    monkeypatch.setattr(route_tuning, "run_job", fake_run_job)

    # When: executing the plan inside the isolated FileStore.
    with closing(FileStore(store_root)) as store:
        result = route_tuning.execute_plan_in_store(
            _REPO_ROOT, store, Path("build/benchmark/plans/fake/plan.json"), retry_when_busy=False
        )
        jobs = store.jobs()

    # Then: the plan was queued, executed under the machine lock, and returned its result bundle.
    assert result["result_bundles"] == ["results/job/cell/bundle"]
    assert len(jobs) == 1
    assert captured == [(str(jobs[0]["job_id"]), True)]


def test_should_not_report_already_populated_when_cached_context_differs_from_current_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a populated JAX namespace for different XLA_FLAGS and a Reactant context for another
    # kernel release.
    jax_store = tmp_path / "jax-other-flags"
    _write_jax_namespace(
        jax_store,
        "d" * 64,
        context={**_REAL_JAX_CONTEXT, "xla_flags": "--xla_gpu_autotune_level=4"},
        write_fusion=True,
    )
    reactant_store = tmp_path / "reactant-other-kernel"
    r_dir = reactant_store / "reactant-autotune" / "device-contexts" / "ctx-other"
    r_dir.mkdir(parents=True)
    (r_dir / "context.json").write_text(
        json.dumps({"autotune_level": "0", "kernel_release": "0.0.0-foreign"}),
        encoding="utf-8",
    )
    monkeypatch.delenv("XLA_FLAGS", raising=False)

    # When: checking population under default XLA_FLAGS and under matching host context.
    jax_mismatch = tuning_store_populated(jax_store, ("jax-autotune",), xla=True, scope=_TEST_SCOPE)
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=4")
    record_filled_workload(jax_store, ("jax-autotune",), xla=True, scope=_TEST_SCOPE)
    jax_match = tuning_store_populated(jax_store, ("jax-autotune",), xla=True, scope=_TEST_SCOPE)
    reactant_mismatch = tuning_store_populated(
        reactant_store, ("reactant-autotune",), xla=True, scope=_TEST_SCOPE
    )
    (r_dir / "context.json").write_text(
        json.dumps({"autotune_level": "0", "kernel_release": os.uname().release}),
        encoding="utf-8",
    )
    reactant_match = tuning_store_populated(
        reactant_store, ("reactant-autotune",), xla=True, scope=_TEST_SCOPE
    )

    # Then: foreign contexts return False so auto fill runs, while matching contexts return True.
    assert jax_mismatch is False
    assert jax_match is True
    assert reactant_mismatch is False
    assert reactant_match is True
