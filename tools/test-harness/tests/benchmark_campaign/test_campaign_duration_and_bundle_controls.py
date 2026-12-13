"""Controls for recoverable run-duration supersession and fail-closed named bundle export."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.export_helpers import resolve_point_bundle
from kamerton_benchmark.benchmark_campaign.export_stage import _retire_superseded_run_durations
from kamerton_benchmark.benchmark_campaign.forward_stage import ForwardStageHooks
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.state import STAGE_FORWARD_B1, require_source_binding
from kamerton_benchmark.benchmark_campaign.training_plans import TRAIN_POINT_ID
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.publication.cli import create_file_once
from kamerton_benchmark.publication.public_rows import export as public_export_mod
from kamerton_benchmark.publication.run_duration_export import (
    export_run_duration_summaries,
    sanitize_run_duration_summary,
)
from kamerton_benchmark.results.verify import verify_result_bundle as real_verify
from kamerton_benchmark.storage.store import FileStore
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results

from benchmark_campaign.campaign_test_support import (
    make_forward_entry,
    make_training_plan_prep,
    stage_bundle_report,
)
from benchmark_campaign.e2e_bundle_support import (
    FWD_B1_PROFILE,
    FWD_B16K_PROFILE,
    ExportableBundleSpec,
    commit_results_checkout,
    entry_for_staged_forward,
    install_e2e_bundle_verifier,
    make_exportable_stage_hooks,
    make_verified_cpu_probe_hooks,
    stage_exportable_bundle,
)

_STAGE_DURATION_FILE_COUNT = 3
_INTERRUPTED_DURATION_FILE_COUNT = 6
_TWO_ROUTE_MEASURED_ROW_COUNT = 6
_ABRUPT_EXIT_CODE = 79


def _unsupported_train_entry(route: CampaignRoute, _plan: Path, _att: int) -> JsonObject:
    return {
        "point_id": TRAIN_POINT_ID,
        "plan_id": f"{route.route_id}-{TRAIN_POINT_ID}",
        "status": "failed",
        "outcome": None,
        "reason": "unsupported",
        "result_bundle": None,
        "error_code": "BENCH_ENGINE_UNSUPPORTED",
        "wall_duration_ns": 1,
    }


def test_should_recover_single_duration_set_when_export_interrupted_before_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a verified campaign fixture with an initial export and an interrupted two-route export.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    _commit, tree = require_source_binding(repo_root)
    state_root = repo_root / "build/state-interrupted-durations"
    export_dir = tmp_path / "external-export-durations"
    run_durations_dir = export_dir / "run-durations"

    with closing(FileStore(state_root)) as store:
        fwd_hooks, train_hooks = make_exportable_stage_hooks(repo_root, store, (head, tree), power)
        hooks = CampaignHooks(
            probe_hooks=probe_hooks, forward_hooks=fwd_hooks, training_hooks=train_hooks
        )
        opts_one = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized",),
            output_directory=export_dir,
            machine_class="laptop",
            power_mode="performance",
            sys_root=sys_root,
        )
        run_benchmark_campaign(repo_root, store, opts_one, hooks=hooks)
        first_files = sorted(path.name for path in run_durations_dir.glob("*.json"))
        assert len(first_files) == _STAGE_DURATION_FILE_COUNT

        opts_two = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized", "rust-burn-cpu"),
            output_directory=export_dir,
            machine_class="laptop",
            power_mode="performance",
            sys_root=sys_root,
        )
        # Interrupt immediately AFTER writing new duration receipts and BEFORE retiring old ones.
        with (
            patch(
                "kamerton_benchmark.benchmark_campaign.export_stage."
                "_retire_superseded_run_durations",
                side_effect=KeyboardInterrupt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            run_benchmark_campaign(repo_root, store, opts_two, hooks=hooks)
        assert len(list(run_durations_dir.glob("*.json"))) == _INTERRUPTED_DURATION_FILE_COUNT

        # When: the campaign resumes after the interruption and retires superseded receipts.
        resumed = run_benchmark_campaign(repo_root, store, opts_two, hooks=hooks)
        exports = require_object(resumed["exports"], "exports")
        # Then: the new duration set is reused, old receipts are retired, and the reader passes.
        assert exports["exported_run_durations"] == 0
        assert exports["reused_run_durations"] == _STAGE_DURATION_FILE_COUNT
        final_files = sorted(path.name for path in run_durations_dir.glob("*.json"))
        assert len(final_files) == _STAGE_DURATION_FILE_COUNT
        assert set(final_files).isdisjoint(set(first_files))

    results_commit = commit_results_checkout(export_dir)
    preview = read_preview_results(
        repo_root,
        ResultsPin(checkout=export_dir, revision=results_commit, public_source_revision=head),
    )
    measured = [row for row in preview.rows if row.median_ns is not None]
    assert len(measured) == _TWO_ROUTE_MEASURED_ROW_COUNT


def test_should_verify_digest_and_keep_tampered_files_when_retiring_superseded_durations(
    tmp_path: Path,
) -> None:
    # Given: a run-durations directory with owned, active, unrelated, tampered, and symlink files.
    durations_dir = tmp_path / "run-durations"
    durations_dir.mkdir()
    owned_bytes = b'{"kind":"run_routes","wall_duration_ns":1}\n'
    active_bytes = b'{"kind":"run_routes","wall_duration_ns":2}\n'
    unrelated_bytes = b'{"kind":"run_routes","wall_duration_ns":3}\n'
    owned_old = f"{sha256_bytes(owned_bytes)}.json"
    active_file = f"{sha256_bytes(active_bytes)}.json"
    unrelated_file = f"{sha256_bytes(unrelated_bytes)}.json"
    tampered_name = f"{'e' * 64}.json"
    tampered_bytes = b'{"replaced":true}\n'
    symlink_name = f"{'d' * 64}.json"
    outside = tmp_path / "outside.json"
    outside.write_text("{}\n", encoding="utf-8")
    (durations_dir / owned_old).write_bytes(owned_bytes)
    (durations_dir / active_file).write_bytes(active_bytes)
    (durations_dir / unrelated_file).write_bytes(unrelated_bytes)
    (durations_dir / tampered_name).write_bytes(tampered_bytes)

    # When: _retire_superseded_run_durations inspects owned, tampered, and symlink candidates.
    remaining = _retire_superseded_run_durations(
        durations_dir, {active_file}, [owned_old, active_file, "../outside.json", "plain.json"]
    )
    # Then: verified superseded files are retired while tampered and symlink entries fail closed.
    assert remaining == []
    assert not (durations_dir / owned_old).exists()
    assert (durations_dir / active_file).read_bytes() == active_bytes
    assert (durations_dir / unrelated_file).read_bytes() == unrelated_bytes
    assert outside.is_file()

    # Replaced/damaged bytes whose SHA-256 differs from filename digest stay untouched and error.
    with pytest.raises(BenchmarkError) as exc_tampered:
        _retire_superseded_run_durations(durations_dir, {active_file}, [tampered_name])
    assert exc_tampered.value.code == "BENCH_RUN_DURATIONS"
    assert (durations_dir / tampered_name).read_bytes() == tampered_bytes

    (durations_dir / symlink_name).symlink_to(outside)
    with pytest.raises(BenchmarkError) as exc_info:
        _retire_superseded_run_durations(durations_dir, {active_file}, [symlink_name])
    assert exc_info.value.code == "BENCH_RUN_DURATIONS"
    assert outside.is_file()


def test_should_leave_no_partial_or_overwritten_files_when_artifact_writes_fail_or_conflict(
    tmp_path: Path,
) -> None:
    # Given: a canonical route summary and output directories for atomic write fault tests.
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    out_dir = tmp_path / "external-durations"
    out_dir.mkdir()
    summary_doc: JsonObject = {
        "kind": "run_routes",
        "run_id": "forward_b1-test",
        "dry_run": False,
        "wall_duration_ns": 1000,
        "routes": [
            {"route_id": "dotnet-optimized", "status": "succeeded", "wall_duration_ns": 500}
        ],
    }
    summary_path = tmp_path / "routes-summary.json"
    summary_path.write_bytes(canonical_json_bytes(summary_doc) + b"\n")
    expected_bytes = canonical_json_bytes(sanitize_run_duration_summary(summary_doc))
    expected_name = f"{sha256_bytes(expected_bytes)}.json"

    # When: duration export and create_file_once hit mid-write stops, retries, and conflicts.
    with (
        patch(
            "kamerton_benchmark.checksum_files.os.write",
            side_effect=KeyboardInterrupt,
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        export_run_duration_summaries(repo_root, [summary_path], out_dir)
    # Then: mid-write stops leave no files, retries write complete bytes, and conflicts stay intact.
    assert list(out_dir.iterdir()) == []

    # Next invocation publishes cleanly with complete bytes.
    export_run_duration_summaries(repo_root, [summary_path], out_dir)
    assert (out_dir / expected_name).read_bytes() == expected_bytes

    # Pre-existing conflicting file at <sha256>.json fails closed and stays untouched.
    conflict_dir = tmp_path / "external-durations-conflict"
    conflict_dir.mkdir()
    conflict_bytes = b'{"external_conflict":true}\n'
    (conflict_dir / expected_name).write_bytes(conflict_bytes)
    with pytest.raises(BenchmarkError) as exc_conflict:
        export_run_duration_summaries(repo_root, [summary_path], conflict_dir)
    assert exc_conflict.value.code == "BENCH_RUN_DURATIONS"
    assert (conflict_dir / expected_name).read_bytes() == conflict_bytes

    # Same atomic no-overwrite guarantee for create_file_once and hardware-probe-evidence.json.
    row_target = tmp_path / "public-row.json"
    with (
        patch("kamerton_benchmark.checksum_files.os.write", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        create_file_once(row_target, b'{"ok":true}')
    assert not row_target.exists()
    create_file_once(row_target, b'{"ok":true}')
    assert row_target.read_bytes() == b'{"ok":true}'
    with pytest.raises(BenchmarkError) as exc_row_conflict:
        create_file_once(row_target, b'{"other":true}')
    assert exc_row_conflict.value.code == "BENCH_FILE_CREATE"
    assert row_target.read_bytes() == b'{"ok":true}'


def test_should_leave_single_readable_link_when_child_exits_abruptly_after_rename(
    tmp_path: Path,
) -> None:
    # Given: a canonical summary file and child code that calls os._exit right after rename.
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    out_dir = tmp_path / "external-abrupt-exit"
    out_dir.mkdir()
    summary_doc: JsonObject = {
        "kind": "run_routes",
        "run_id": "forward_b1-abrupt-exit",
        "dry_run": False,
        "wall_duration_ns": 1000,
        "routes": [
            {"route_id": "dotnet-optimized", "status": "succeeded", "wall_duration_ns": 500}
        ],
    }
    summary_path = tmp_path / "routes-summary.json"
    summary_path.write_bytes(canonical_json_bytes(summary_doc) + b"\n")
    expected_bytes = canonical_json_bytes(sanitize_run_duration_summary(summary_doc))
    expected_name = f"{sha256_bytes(expected_bytes)}.json"
    child_code = "\n".join(
        (
            "import os, sys",
            "from pathlib import Path",
            "from kamerton_benchmark import checksum_files as cf",
            "from kamerton_benchmark.publication.run_duration_export import (",
            "    export_run_duration_summaries,",
            ")",
            "real_rename = cf._rename_noreplace_at",
            "def _exit_after(fd, src, dst):",
            "    ok = real_rename(fd, src, dst)",
            "    if ok:",
            "        os._exit(79)",
            "    return ok",
            "cf._rename_noreplace_at = _exit_after",
            "export_run_duration_summaries(",
            "    Path(sys.argv[1]), [Path(sys.argv[2])], Path(sys.argv[3])",
            ")",
        )
    )
    # When: the child executes export_run_duration_summaries and exits abruptly after rename.
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(repo_root), str(summary_path), str(out_dir)],
        check=False,
        capture_output=True,
        text=True,
    )
    # Then: a single readable destination link remains and subsequent export reuses it cleanly.
    assert proc.returncode == _ABRUPT_EXIT_CODE, proc.stderr
    final_path = out_dir / expected_name
    assert list(out_dir.iterdir()) == [final_path]
    assert os.lstat(final_path).st_nlink == 1
    assert read_regular_file(final_path) == expected_bytes
    export_run_duration_summaries(repo_root, [summary_path], out_dir)
    assert read_regular_file(final_path) == expected_bytes


def test_should_fail_closed_when_named_failed_bundle_is_missing_or_damaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a campaign fixture with a missing named bundle and a damaged manifestless bundle.
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    _commit, tree = require_source_binding(repo_root)
    export_damaged = tmp_path / "export-damaged-bundle"

    with closing(FileStore(repo_root / "build/state-bundle-unit")) as store_unit:
        resolved = store_unit.root.resolve(strict=True)
        with pytest.raises(BenchmarkError, match="named result bundle is missing"):
            resolve_point_bundle(
                repo_root,
                resolved,
                "dotnet-optimized",
                STAGE_FORWARD_B1,
                {"status": "failed", "result_bundle": "bundles/does-not-exist"},
            )
        damaged_rel = "bundles/failed-no-manifest"
        stage_bundle_report(store_unit, damaged_rel)
        assert (
            resolve_point_bundle(
                repo_root,
                resolved,
                "dotnet-optimized",
                STAGE_FORWARD_B1,
                {"status": "failed", "result_bundle": damaged_rel},
            )
            == resolved / damaged_rel
        )

    # Allow b1-ok through the synthetic verifier while the real verify_result_bundle checks b16k.
    install_e2e_bundle_verifier(monkeypatch)
    monkeypatch.setattr(
        public_export_mod,
        "verify_result_bundle",
        lambda bundle: {} if bundle.name == "b1-ok" else real_verify(bundle),
    )
    with closing(FileStore(repo_root / "build/state-damaged-export")) as store_dmg:
        seq_dmg = [0]

        def _fwd_dmg(route: CampaignRoute, _attempt: int) -> JsonObject:
            seq_dmg[0] += 1
            if seq_dmg[0] == 1:
                rel_ok = "bundles/b1-ok"
                stage_exportable_bundle(
                    repo_root,
                    store_dmg,
                    ExportableBundleSpec(
                        route, rel_ok, FWD_B1_PROFILE, "forward", head, tree, power_policy=power
                    ),
                )
                return entry_for_staged_forward(route, store_dmg, rel_ok)
            rel_bad = "bundles/b16k-failed-no-manifest"
            stage_bundle_report(store_dmg, rel_bad)
            return make_forward_entry(
                route,
                store_dmg,
                status="failed",
                details={"result_bundle": rel_bad, "error_code": "BENCH_ENGINE_FAILED"},
            )

        # When: campaign export verifies the damaged named failed bundle with the real verifier.
        with pytest.raises(BenchmarkError) as exc_dmg:
            run_benchmark_campaign(
                repo_root,
                store_dmg,
                CampaignOptions(
                    lock_path=tmp_path / "common.lock",
                    routes=("dotnet-optimized",),
                    output_directory=export_damaged,
                    sys_root=sys_root,
                ),
                hooks=CampaignHooks(
                    probe_hooks=probe_hooks,
                    forward_hooks=ForwardStageHooks(execute_attempt=_fwd_dmg),
                    training_hooks=TrainingStageHooks(
                        prepare_plans=make_training_plan_prep(),
                        execute_plan=_unsupported_train_entry,
                    ),
                ),
            )
        # Then: missing bundles fail resolution and damaged bundles fail manifest verification.
        assert exc_dmg.value.code != "BENCH_PUBLICATION_INELIGIBLE"
        assert "manifest" in str(exc_dmg.value).casefold()


def test_should_export_did_not_run_when_failed_entry_has_no_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a campaign fixture whose b16k forward entry fails unsupported with result_bundle=None.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    _commit, tree = require_source_binding(repo_root)
    export_none = tmp_path / "export-bundleless"

    with closing(FileStore(repo_root / "build/state-bundleless-export")) as store_none:
        seq_none = [0]

        def _fwd_none(route: CampaignRoute, _attempt: int) -> JsonObject:
            seq_none[0] += 1
            if seq_none[0] == 1:
                rel_ok = "bundles/b1-ok"
                stage_exportable_bundle(
                    repo_root,
                    store_none,
                    ExportableBundleSpec(
                        route, rel_ok, FWD_B1_PROFILE, "forward", head, tree, power_policy=power
                    ),
                )
                return entry_for_staged_forward(route, store_none, rel_ok)
            return make_forward_entry(
                route,
                store_none,
                status="failed",
                details={"result_bundle": None, "error_code": "BENCH_ENGINE_UNSUPPORTED"},
            )

        # When: the campaign executes and exports public result rows.
        run_benchmark_campaign(
            repo_root,
            store_none,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("dotnet-optimized",),
                output_directory=export_none,
                sys_root=sys_root,
            ),
            hooks=CampaignHooks(
                probe_hooks=probe_hooks,
                forward_hooks=ForwardStageHooks(execute_attempt=_fwd_none),
                training_hooks=TrainingStageHooks(
                    prepare_plans=make_training_plan_prep(),
                    execute_plan=_unsupported_train_entry,
                ),
            ),
        )
        # Then: the genuinely bundleless failed entry exports as did_not_run with unsupported code.
        rows = [
            load_json(path, path.name, canonical=True)
            for path in sorted((export_none / "results").glob("*.json"))
        ]
        b16k_row = next(row for row in rows if row.get("profile_id") == FWD_B16K_PROFILE)
        meas = require_object(b16k_row["measurements"], "measurements")
        assert b16k_row["outcome"] == "did_not_run" and meas["reason_code"] == "unsupported"
