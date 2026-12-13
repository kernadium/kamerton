"""Controls for Clause 4b skip receipt crash-boundary recovery and conflict refusal."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from hardware_limits.hardware_limits_e2e_support import STRIX_CPU
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.forward_stage import ForwardStageHooks
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.state import require_source_binding
from kamerton_benchmark.benchmark_campaign.training_plans import TRAIN_POINT_ID
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.hardware_limits.campaign_probes import CampaignProbeHooks
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_object,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing.route_stops import (
    ROUTE_STOP_DIRECTORY,
    route_run_filename,
)

from benchmark_campaign.campaign_test_support import (
    TEST_MACHINE_IDENTITY,
    make_training_entry,
    make_training_plan_prep,
)
from benchmark_campaign.e2e_bundle_support import (
    FWD_B1_PROFILE,
    FWD_B16K_PROFILE,
    ExportableBundleSpec,
    entry_for_staged_forward,
    install_e2e_bundle_verifier,
    make_verified_cpu_probe_hooks,
    stage_exportable_bundle,
)


def _make_clause_4b_skip_hooks(
    repo_root: Path,
    store: FileStore,
    binding: tuple[str, str],
    power_and_probes: tuple[JsonObject, CampaignProbeHooks],
    train_calls: list[str],
) -> CampaignHooks:
    head, tree = binding
    power, probe_hooks = power_and_probes
    fwd_seq = [0]

    def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
        fwd_seq[0] += 1
        profile = FWD_B1_PROFILE if fwd_seq[0] == 1 else FWD_B16K_PROFILE
        median = 1_000_000 if fwd_seq[0] == 1 else 25_000_000_000
        rel = f"bundles/fwd-{route.route_id}-{fwd_seq[0]}-a{attempt}"
        stage_exportable_bundle(
            repo_root,
            store,
            ExportableBundleSpec(
                route, rel, profile, "forward", head, tree, median_ns=median, power_policy=power
            ),
        )
        return entry_for_staged_forward(route, store, rel, median_ns=median)

    prep = make_training_plan_prep(
        forward_pass_threshold_seconds=10,
        source_commit=head,
        machine_identity={**TEST_MACHINE_IDENTITY, "cpu_model_names": [STRIX_CPU]},
        use_public_plan_id=True,
    )

    def _unexpected_train(route: CampaignRoute, _plan: Path, _att: int) -> JsonObject:
        train_calls.append(route.route_id)
        return make_training_entry(route.route_id, store)

    return CampaignHooks(
        probe_hooks=probe_hooks,
        forward_hooks=ForwardStageHooks(execute_attempt=_fwd),
        training_hooks=TrainingStageHooks(prepare_plans=prep, execute_plan=_unexpected_train),
    )


def _assert_exported_clause_4b_row(export_dir: Path) -> None:
    rows = [
        load_json(path, path.name, canonical=True)
        for path in sorted((export_dir / "results").glob("*.json"))
    ]
    train_row = next(row for row in rows if row.get("profile_id") == TRAIN_POINT_ID)
    meas = require_object(train_row["measurements"], "measurements")
    assert train_row["outcome"] == "did_not_run"
    assert meas["reason_code"] == "not_attempted_at_this_size"


def test_should_export_clause_4b_skip_row_when_resuming_after_stop_persistence_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a slow batch-16384 route interrupted during training route-stop persistence.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    _commit, tree = require_source_binding(repo_root)
    export_dir = tmp_path / "export-recovered-skip"
    train_calls: list[str] = []

    with closing(FileStore(repo_root / "build/state-recovered-skip")) as store:
        hooks = _make_clause_4b_skip_hooks(
            repo_root, store, (head, tree), (power, probe_hooks), train_calls
        )
        opts = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized",),
            output_directory=export_dir,
            sys_root=sys_root,
        )
        with (
            patch(
                "kamerton_benchmark.benchmark_campaign.training_stage.persist_training_route_stops",
                side_effect=KeyboardInterrupt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)

        # When: resuming the campaign without the persistence interrupt.
        resumed = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: zero training attempts run and the public Clause 4b did_not_run row exports.
        assert resumed["executed_attempts"] == 0 and train_calls == []
        _assert_exported_clause_4b_row(export_dir)


def test_should_replay_or_refuse_tampered_skip_receipt_when_stopped_before_route_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a Clause 4b skip run interrupted between skip receipt and route marker writes.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    _commit, tree = require_source_binding(repo_root)
    real_publish = FileStore.publish_once_json
    route_marker_name = route_run_filename("dotnet-optimized")

    def _interrupt_after_skip_receipt(
        self: FileStore, path: Path, document: JsonValue, *, document_kind: str = ""
    ) -> None:
        if path.name == route_marker_name:
            raise KeyboardInterrupt
        real_publish(self, path, document, document_kind=document_kind)

    # Case 1: Skip receipt written, interrupted right before route marker -> clean resume & export.
    export_ok = tmp_path / "export-between-skip-and-marker"
    train_ok: list[str] = []
    with closing(FileStore(repo_root / "build/state-between-skip-and-marker")) as store_ok:
        hooks_ok = _make_clause_4b_skip_hooks(
            repo_root, store_ok, (head, tree), (power, probe_hooks), train_ok
        )
        opts_ok = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized",),
            output_directory=export_ok,
            sys_root=sys_root,
        )
        with (
            patch.object(
                FileStore,
                "publish_once_json",
                autospec=True,
                side_effect=_interrupt_after_skip_receipt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            run_benchmark_campaign(repo_root, store_ok, opts_ok, hooks=hooks_ok)

        stops_root = store_ok.root / ROUTE_STOP_DIRECTORY
        skip_receipts = sorted(stops_root.rglob("forward-skip-*.json"))
        marker_files = sorted(stops_root.rglob(route_marker_name))
        assert len(skip_receipts) == 1 and marker_files == []

        # When: resuming cleanly and then resuming after mutating one byte of the skip receipt.
        resumed = run_benchmark_campaign(repo_root, store_ok, opts_ok, hooks=hooks_ok)
        # Then: intact receipts finish and export while tampered receipts fail closed.
        assert resumed["executed_attempts"] == 0 and train_ok == []
        assert len(sorted(stops_root.rglob(route_marker_name))) == 1
        _assert_exported_clause_4b_row(export_ok)

    # Case 2: Mutate 1 byte of pre-existing skip receipt -> resume fails closed without overwrite.
    export_bad = tmp_path / "export-mutated-skip-receipt"
    train_bad: list[str] = []
    with closing(FileStore(repo_root / "build/state-mutated-skip-receipt")) as store_bad:
        hooks_bad = _make_clause_4b_skip_hooks(
            repo_root, store_bad, (head, tree), (power, probe_hooks), train_bad
        )
        opts_bad = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized",),
            output_directory=export_bad,
            sys_root=sys_root,
        )
        with (
            patch.object(
                FileStore,
                "publish_once_json",
                autospec=True,
                side_effect=_interrupt_after_skip_receipt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            run_benchmark_campaign(repo_root, store_bad, opts_bad, hooks=hooks_bad)

        skip_receipt = next((store_bad.root / ROUTE_STOP_DIRECTORY).rglob("forward-skip-*.json"))
        mutated = skip_receipt.read_bytes() + b" "
        skip_receipt.write_bytes(mutated)
        with pytest.raises(BenchmarkError) as exc_bad:
            run_benchmark_campaign(repo_root, store_bad, opts_bad, hooks=hooks_bad)
        assert exc_bad.value.code == "BENCH_FILE_CREATE"
        assert skip_receipt.read_bytes() == mutated
        assert not (export_bad / "results").exists() or not list(
            (export_bad / "results").glob("*.json")
        )
