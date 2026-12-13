"""Controls for --known-defects-reviewed opt-in and strict 40-char SHA-1 --results-commit."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark import cli as bench_cli
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.export_helpers import (
    ExportHardware,
    export_hardware_probe_evidence,
)
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.state import require_source_binding
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, load_json, require_object
from kamerton_benchmark.storage.store import FileStore
from kamerton_quality.docs_site.results.hardware_binding import load_results_hardware_context

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    make_campaign_hooks,
)
from benchmark_campaign.e2e_bundle_support import (
    commit_results_checkout,
    install_e2e_bundle_verifier,
    make_exportable_stage_hooks,
    make_verified_cpu_probe_hooks,
)

_POINTS_PER_ROUTE = 3


def test_should_record_known_defects_status_when_reviewed_flag_is_toggled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a verified CPU probe fixture and CLI parser for the mojo-cpu route.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    _commit, tree = require_source_binding(repo_root)
    export_default = tmp_path / "export-default-defects"
    export_reviewed = tmp_path / "export-reviewed-defects"

    # When: CLI flags are parsed and the campaign exports with and without review opt-in.
    parser = bench_cli._create_parser()
    parsed_default = parser.parse_args(["run-benchmark", "--lock", str(tmp_path / "common.lock")])
    assert parsed_default.known_defects_reviewed is False
    parsed_reviewed = parser.parse_args(
        ["run-benchmark", "--lock", str(tmp_path / "common.lock"), "--known-defects-reviewed"]
    )
    assert parsed_reviewed.known_defects_reviewed is True

    with closing(FileStore(repo_root / "build/state-defects-test")) as store:
        fwd_hooks, train_hooks = make_exportable_stage_hooks(repo_root, store, (head, tree), power)
        hooks = CampaignHooks(
            probe_hooks=probe_hooks, forward_hooks=fwd_hooks, training_hooks=train_hooks
        )
        run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("mojo-cpu",),
                output_directory=export_default,
                sys_root=sys_root,
            ),
            hooks=hooks,
        )
        default_rows = [
            load_json(path, path.name, canonical=True)
            for path in sorted((export_default / "results").glob("*.json"))
        ]
        assert len(default_rows) == _POINTS_PER_ROUTE
        for row in default_rows:
            run_ctx = require_object(row["run_context"], "run_context")
            assert run_ctx["known_defects"] == {"status": "not_reviewed", "ids": []}

        run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("mojo-cpu",),
                output_directory=export_reviewed,
                known_defects_reviewed=True,
                sys_root=sys_root,
            ),
            hooks=hooks,
        )
        reviewed_rows = [
            load_json(path, path.name, canonical=True)
            for path in sorted((export_reviewed / "results").glob("*.json"))
        ]
        # Then: reviewed exports attach required route defect IDs after default stays not_reviewed.
        assert len(reviewed_rows) == _POINTS_PER_ROUTE
        for row in reviewed_rows:
            run_ctx = require_object(row["run_context"], "run_context")
            assert run_ctx["known_defects"] == {
                "status": "reviewed",
                "ids": ["mojo_cpu_unpacked_8byte_slots"],
            }


def test_should_refuse_before_running_work_when_results_commit_or_defect_is_invalid(
    tmp_path: Path,
) -> None:
    # Given: a fixture repository with hooks that fail if any probe or forward workload executes.
    probe_calls: list[tuple[Acquisition, Path | None]] = []
    fwd_calls: list[str] = []

    def _recording_fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
        fwd_calls.append(route.route_id)
        raise AssertionError("workload must not run when CLI options are invalid")

    bad_repo, _bad_head, bad_sys, bad_blas = create_campaign_fixture_repo(tmp_path / "preflight")
    bad_hooks = make_campaign_hooks(bad_repo, bad_blas, probe_calls, forward_exec=_recording_fwd)
    with closing(FileStore(bad_repo / "build/state-preflight-refusal")) as store:
        # When: the campaign is invoked with malformed results commits or unreviewed known defects.
        for bad_commit in ("a" * 64, "A" * 40, "a" * 39):
            with pytest.raises(BenchmarkError) as exc_commit:
                run_benchmark_campaign(
                    bad_repo,
                    store,
                    CampaignOptions(
                        lock_path=tmp_path / "common.lock",
                        routes=("dotnet-optimized",),
                        results_commit=bad_commit,
                        sys_root=bad_sys,
                    ),
                    hooks=bad_hooks,
                )
            assert exc_commit.value.code == "BENCH_ARGUMENTS"
        with pytest.raises(BenchmarkError) as exc_defect:
            run_benchmark_campaign(
                bad_repo,
                store,
                CampaignOptions(
                    lock_path=tmp_path / "common.lock",
                    routes=("dotnet-optimized",),
                    known_defects=("mojo_cpu_unpacked_8byte_slots",),
                    sys_root=bad_sys,
                ),
                hooks=bad_hooks,
            )
        assert exc_defect.value.code == "BENCH_ARGUMENTS"
    # Then: every invalid option fails with BENCH_ARGUMENTS before any probe or workload runs.
    assert probe_calls == [] and fwd_calls == []


def test_should_emit_reader_verified_probe_evidence_when_results_commit_is_valid_sha1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a verified CPU probe fixture and an initial committed results checkout.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    _commit, tree = require_source_binding(repo_root)
    device_spec = repo_root / "benchmarks/hardware/devices/strix-halo.json"
    export_dir = tmp_path / "export-valid-sha1"
    with closing(FileStore(repo_root / "build/state-valid-sha1")) as store_ok:
        fwd_hooks, train_hooks = make_exportable_stage_hooks(
            repo_root, store_ok, (head, tree), power
        )
        hooks_ok = CampaignHooks(
            probe_hooks=probe_hooks, forward_hooks=fwd_hooks, training_hooks=train_hooks
        )
        run_benchmark_campaign(
            repo_root,
            store_ok,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("dotnet-optimized",),
                hardware_device=device_spec,
                output_directory=export_dir,
                sys_root=sys_root,
            ),
            hooks=hooks_ok,
        )
        results_commit = commit_results_checkout(export_dir)
        # When: the campaign re-runs with the committed 40-char SHA-1 results_commit.
        second = run_benchmark_campaign(
            repo_root,
            store_ok,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("dotnet-optimized",),
                hardware_device=device_spec,
                output_directory=export_dir,
                results_commit=results_commit,
                sys_root=sys_root,
            ),
            hooks=hooks_ok,
        )
        exports = require_object(second["exports"], "exports")
        evidence_path = Path(str(exports["hardware_probe_evidence_path"]))
        # Then: reader-verified probe evidence is emitted and non-40-char commits are refused.
        assert evidence_path.is_file()
        hw_ctx = load_results_hardware_context(
            repo_root,
            expected_revision=results_commit,
            hardware_device_id="strix-halo",
            hardware_limits_path=evidence_path,
        )
        assert hw_ctx.device_id == "strix-halo" and hw_ctx.target_cache_bytes is not None
        hw = ExportHardware(
            device_path=Path(str(exports["hardware_device_path"])),
            limits_path=Path(str(exports["hardware_limits_path"])),
        )
        with pytest.raises(BenchmarkError) as exc_direct:
            export_hardware_probe_evidence(repo_root, tmp_path / "direct-bad", hw, "b" * 64)
        assert exc_direct.value.code == "BENCH_ARGUMENTS"
