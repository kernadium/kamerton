"""Docs-site external device_id and verified probe cache binding refusal and acceptance tests."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import Literal, cast

import pytest
from kamerton_benchmark.hardware_limits.hardware_device_specs import (
    theoretical_compute_for_device,
)
from kamerton_benchmark.hardware_limits.task_limits import SELECTION_SCHEMA, DeviceLimits, TaskWork
from kamerton_benchmark.hardware_limits.theoretical_limits import (
    CACHE_CEILING_REASON,
    WORK_BASIS_LOWER_BOUND,
    CeilingPayloadOptions,
    TheoreticalSpec,
    assemble_ceiling_payload,
    available_theoretical,
    evaluate_forward_ceiling,
    load_theoretical_device,
    not_measured_reference,
    not_measured_theoretical,
)
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, require_object
from kamerton_benchmark.publication.public_rows.work import registered_point_work
from kamerton_quality.docs_site.__main__ import main as docs_site_main
from kamerton_quality.docs_site.results import (
    RESULTS_PROBE_EVIDENCE_SCHEMA,
    ResultsPin,
    read_preview_results,
)
from kamerton_quality.docs_site.results import hardware_binding as results_hw_binding

from tools.quality.tests.docs_site.results_test_support import (
    BF16_FORMAT,
    DIGEST_A,
    DIGEST_B,
    N2_B1,
    ROOT,
    forward_ceiling,
    forward_row,
    gpu_limits,
    pin_checkout,
    put_result,
    strix_device,
    write_probe_evidence,
)

_H100_PATH = Path("benchmarks/hardware/devices/h100-sxm.json")
_FORGED_CACHE_BYTES = 200_000_000


def _strip_utilization(entry: JsonObject) -> JsonObject:
    return {key: value for key, value in entry.items() if key != "utilization_share"}


@pytest.mark.parametrize(
    "attack",
    [
        pytest.param("null-device-id", id="attack-a-null-device-id"),
        pytest.param("wrong-device-id", id="attack-a-swapped-device-id"),
        pytest.param("not-measured-forged-cache", id="attack-b1-not-measured-forged-cache"),
        pytest.param("compute-forged-cache", id="attack-b2-compute-forged-cache"),
    ],
)
def test_should_refuse_row_supplied_device_and_cache_forgeries_when_docs_reader_validates(
    checkout: Path,
    v010_root: Path,
    attack: Literal[
        "null-device-id",
        "wrong-device-id",
        "not-measured-forged-cache",
        "compute-forged-cache",
    ],
) -> None:
    # Given: a pinned results commit containing a missing device_id or forged cache_bytes
    # designed to drop an available theoretical limit and its engine_exceeds_theoretical flag.
    h100 = load_theoretical_device(ROOT, _H100_PATH)
    work = cast(TaskWork, registered_point_work(ROOT, N2_B1, "forward", "bf16"))
    obs = Decimal("10000")
    pin_device: str | None = None
    if attack == "null-device-id":
        forged_ref = evaluate_forward_ceiling(work, "GPU", device=None, observed_ns=obs)
    elif attack == "wrong-device-id":
        forged_ref = evaluate_forward_ceiling(work, "GPU", device=h100, observed_ns=obs)
    elif attack == "not-measured-forged-cache":
        pin_device = h100.device_id
        forged_ref = assemble_ceiling_payload(
            not_measured_theoretical(CACHE_CEILING_REASON),
            not_measured_reference(
                "no verified probe selection for this device", cache_bytes=_FORGED_CACHE_BYTES
            ),
            CeilingPayloadOptions(
                device_id=h100.device_id,
                observed_ns=obs,
                matrix_operations=work.operations,
                work_basis=WORK_BASIS_LOWER_BOUND,
            ),
        )
    else:
        pin_device = h100.device_id
        comp = theoretical_compute_for_device(h100, "GPU", "bf16")
        assert comp is not None
        genuine = evaluate_forward_ceiling(
            work,
            "GPU",
            limits=gpu_limits(ops_per_sec=1.0e11, bytes_per_sec=2.0e12, cache_bytes=1),
            device=h100,
            observed_ns=obs,
        )
        assert require_object(genuine["audit"], "genuine")["engine_exceeds_theoretical"] is True
        forged_meas = deepcopy(
            _strip_utilization(require_object(genuine["measured_reference"], "measured"))
        )
        forged_meas["cache_bytes"] = _FORGED_CACHE_BYTES
        forged_ref = assemble_ceiling_payload(
            available_theoretical(
                "compute",
                Decimal(work.operations) / Decimal(comp.rate_per_second),
                comp,
                TheoreticalSpec(device_id=h100.device_id, operand_format="bf16"),
            ),
            forged_meas,
            CeilingPayloadOptions(
                device_id=h100.device_id,
                observed_ns=obs,
                matrix_operations=work.operations,
                work_basis=WORK_BASIS_LOWER_BOUND,
            ),
        )
        assert require_object(forged_ref["audit"], "forged")["engine_exceeds_theoretical"] is False

    put_result(
        checkout,
        canonical_json_bytes(forward_row("cpp-hip-forward-session", N2_B1, str(obs), forged_ref)),
    )
    base_pin = pin_checkout(checkout)
    pin = ResultsPin(checkout, base_pin.revision, hardware_device_id=pin_device)

    # When: the docs-site results reader validates the pinned results commit.
    # Then: every null/swapped device_id and forged cache_bytes attack fails closed.
    with pytest.raises(ValueError, match="invalid public result file"):
        read_preview_results(v010_root, pin)


@pytest.mark.parametrize(
    "altered_cache",
    [
        pytest.param(2 * 1024 * 1024, id="smaller-still-below-moved"),
        pytest.param(8 * 1024 * 1024, id="larger-still-below-moved"),
    ],
)
def test_should_refuse_single_nonresident_row_when_probe_evidence_missing_or_cache_altered(
    checkout: Path, v010_root: Path, tmp_path: Path, altered_cache: int
) -> None:
    # Given: a single forward memory-bound nonresident row (4 MiB < moved_bytes) and a tampered
    # lone row whose cache_bytes is altered to another positive size still below moved_bytes.
    device = strix_device()
    work = cast(TaskWork, registered_point_work(ROOT, N2_B1, "forward", "bf16"))
    probe_cache = 4 * 1024 * 1024
    assert altered_cache < work.moved_bytes and probe_cache < work.moved_bytes
    genuine_ref = forward_ceiling(
        N2_B1, "GPU", "1950000", limits=gpu_limits(cache_bytes=probe_cache), device=device
    )
    genuine_file = put_result(
        checkout,
        canonical_json_bytes(forward_row("cpp-hip-forward-session", N2_B1, "1950000", genuine_ref)),
    )
    genuine_pin = pin_checkout(checkout)
    evidence = write_probe_evidence(
        tmp_path / "hw-nonresident.json", commit=genuine_pin.revision, gpu_cache=probe_cache
    )
    # When: reading without probe evidence versus with matching evidence versus altered cache_bytes.
    with pytest.raises(ValueError, match="invalid public result file"):
        read_preview_results(v010_root, genuine_pin)
    matched = read_preview_results(
        v010_root, ResultsPin(checkout, genuine_pin.revision, hardware_limits_path=evidence)
    )
    assert any(row.status == "preview" for row in matched.rows)
    genuine_file.unlink()
    tampered_ref = deepcopy(genuine_ref)
    require_object(tampered_ref["measured_reference"], "measured")["cache_bytes"] = altered_cache
    put_result(
        checkout,
        canonical_json_bytes(
            forward_row("cpp-hip-forward-session", N2_B1, "1950000", tampered_ref)
        ),
    )
    tampered_pin = pin_checkout(checkout)
    tampered_evidence = write_probe_evidence(
        tmp_path / "hw-tampered.json", commit=tampered_pin.revision, gpu_cache=probe_cache
    )
    # Then: changing cache_bytes while staying below moved_bytes fails closed with or without proof.
    with pytest.raises(ValueError, match="invalid public result file"):
        read_preview_results(v010_root, tampered_pin)
    with pytest.raises(ValueError, match="invalid public result file"):
        read_preview_results(
            v010_root,
            ResultsPin(checkout, tampered_pin.revision, hardware_limits_path=tampered_evidence),
        )


def test_should_accept_genuine_cache_resident_row_when_probe_evidence_matches(
    checkout: Path, v010_root: Path, tmp_path: Path
) -> None:
    # Given: a genuine cache-resident forward row (moved_bytes <= cache_bytes, cache bandwidth).
    device = strix_device()
    work = cast(TaskWork, registered_point_work(ROOT, N2_B1, "forward", "bf16"))
    resident_cache = work.moved_bytes * 2
    rung = MeasuredRung(
        context_sha256=DIGEST_A,
        provider="rocblas",
        report_sha256=DIGEST_B,
        matrix_format=BF16_FORMAT,
        matrix_shape=(4096, 4096, 4096),
        operations_per_second=3.0e13,
        memory_bytes_per_second=8.0e11,
        memory_working_set_bytes=work.moved_bytes,
        device="AMD Radeon Graphics",
        power_profile="performance",
        cache_bytes=resident_cache,
        power_policy_sha256="c" * 64,
    )
    resident_ref = forward_ceiling(
        N2_B1, "GPU", "250000", limits={"GPU": DeviceLimits("GPU", (rung,))}, device=device
    )
    assert (
        require_object(resident_ref["measured_reference"], "measured")["bound_by"]
        == "cache bandwidth"
    )
    put_result(
        checkout,
        canonical_json_bytes(forward_row("cpp-hip-forward-session", N2_B1, "250000", resident_ref)),
    )
    base_pin = pin_checkout(checkout)
    matched_evidence = write_probe_evidence(
        tmp_path / "hw-resident-ok.json", commit=base_pin.revision, gpu_cache=resident_cache
    )
    smaller_evidence = write_probe_evidence(
        tmp_path / "hw-resident-bad.json", commit=base_pin.revision, gpu_cache=4 * 1024 * 1024
    )
    # When: reading with matching probe evidence versus absent or mismatched probe evidence.
    projected = read_preview_results(
        v010_root, ResultsPin(checkout, base_pin.revision, hardware_limits_path=matched_evidence)
    )
    # Then: genuine cache-resident measurement passes only with matching external probe evidence.
    assert "of measured reference (cache bandwidth)" in projected.markdown()
    with pytest.raises(ValueError, match="invalid public result file"):
        read_preview_results(v010_root, base_pin)
    with pytest.raises(ValueError, match="invalid public result file"):
        read_preview_results(
            v010_root,
            ResultsPin(checkout, base_pin.revision, hardware_limits_path=smaller_evidence),
        )


def _export_probe_evidence_cli(
    checkout: Path,
    revision: str,
    selection_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> str:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kamerton_quality.docs_site",
            "hardware-probe-evidence",
            "--repository-root",
            str(ROOT),
            "--results-root",
            str(checkout),
            "--results-revision",
            revision,
            "--results-hardware-limits",
            str(selection_path),
        ],
    )
    capsys.readouterr()
    docs_site_main()
    return capsys.readouterr().out


def _assert_invalid_probe_evidence_files_refused(
    v010_root: Path, checkout: Path, revision: str, exported_path: Path, tmp_path: Path
) -> None:
    wrong_commit = write_probe_evidence(tmp_path / "wrong-commit.json", commit="0" * 40)
    with pytest.raises(ValueError, match="results_commit differs"):
        read_preview_results(
            v010_root, ResultsPin(checkout, revision, hardware_limits_path=wrong_commit)
        )
    wrong_device = write_probe_evidence(
        tmp_path / "wrong-device.json", commit=revision, device_id="h100-sxm"
    )
    with pytest.raises(ValueError, match="device_id differs"):
        read_preview_results(
            v010_root, ResultsPin(checkout, revision, hardware_limits_path=wrong_device)
        )
    bad_schema = tmp_path / "bad-schema.json"
    bad_schema.write_text(json.dumps({"schema": "unknown/v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported results hardware limits schema"):
        read_preview_results(
            v010_root, ResultsPin(checkout, revision, hardware_limits_path=bad_schema)
        )
    link = tmp_path / "limits-link.json"
    link.symlink_to(exported_path)
    with pytest.raises(ValueError, match="must be a regular file"):
        read_preview_results(v010_root, ResultsPin(checkout, revision, hardware_limits_path=link))


def test_should_bind_selection_and_refuse_invalid_files_when_probe_evidence_loaded(
    checkout: Path,
    v010_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a GPU row with cache_bytes=4 MiB and a local hardware-limit selection file.
    device = strix_device()
    ref = forward_ceiling(
        N2_B1, "GPU", "1950000", limits=gpu_limits(cache_bytes=4 * 1024 * 1024), device=device
    )
    put_result(
        checkout,
        canonical_json_bytes(forward_row("cpp-hip-forward-session", N2_B1, "1950000", ref)),
    )
    base_pin = pin_checkout(checkout)
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps({"schema": SELECTION_SCHEMA, "devices": {}}), "utf-8")

    # When: reading with local selection, exporting portable probe evidence via CLI, and testing
    # mismatched cache, wrong commit/device/schema, symlink, and invalid device ID refusals.
    monkeypatch.setattr(
        results_hw_binding,
        "load_device_limits",
        lambda *_args: gpu_limits(cache_bytes=4 * 1024 * 1024),
    )
    matched = read_preview_results(
        v010_root,
        ResultsPin(
            checkout,
            base_pin.revision,
            hardware_device_id="strix-halo",
            hardware_limits_path=selection_path,
        ),
    )
    exported_text = _export_probe_evidence_cli(
        checkout, base_pin.revision, selection_path, monkeypatch, capsys
    )
    exported_path = tmp_path / "exported-probe-evidence.json"
    exported_path.write_text(exported_text, encoding="utf-8")
    exported_doc = json.loads(exported_text)
    assert exported_doc["schema"] == RESULTS_PROBE_EVIDENCE_SCHEMA
    assert exported_doc["results_commit"] == base_pin.revision
    assert exported_doc["device_id"] == "strix-halo"
    assert exported_doc["targets"]["GPU"]["cache_bytes"] == 4 * 1024 * 1024
    reloaded = read_preview_results(
        v010_root, ResultsPin(checkout, base_pin.revision, hardware_limits_path=exported_path)
    )
    assert any(row.status == "preview" for row in matched.rows)
    assert any(row.status == "preview" for row in reloaded.rows)

    # Then: mismatched cache, invalid probe-evidence files, and bad device IDs fail closed.
    monkeypatch.setattr(
        results_hw_binding,
        "load_device_limits",
        lambda *_args: gpu_limits(cache_bytes=8 * 1024 * 1024),
    )
    with pytest.raises(ValueError, match="invalid public result file"):
        read_preview_results(
            v010_root, ResultsPin(checkout, base_pin.revision, hardware_limits_path=selection_path)
        )
    _assert_invalid_probe_evidence_files_refused(
        v010_root, checkout, base_pin.revision, exported_path, tmp_path
    )
    with pytest.raises(ValueError, match="results hardware device is invalid"):
        read_preview_results(
            v010_root, ResultsPin(checkout, base_pin.revision, hardware_device_id="unknown-device")
        )
    with pytest.raises(ValueError, match="lowercase kebab identifier"):
        ResultsPin(checkout, base_pin.revision, hardware_device_id="BAD_ID")
