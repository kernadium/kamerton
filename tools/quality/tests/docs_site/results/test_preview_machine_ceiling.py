"""Tests for Machine references column, footnotes, compute TFLOPS, and tamper refusal."""

from __future__ import annotations

import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference.asset_refusal import UNTRACED_BATCH_REASON
from kamerton_benchmark.hardware_limits.task_limits import DeviceLimits
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.jsonio import canonical_json_bytes, require_object
from kamerton_benchmark.preview.preview_limits import LIMIT_RULE
from kamerton_quality.docs_site.render import render_markdown
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results
from kamerton_quality.docs_site.results.ceiling_formatting import MACHINE_REFERENCES_NOTE
from kamerton_quality.docs_site.results.formatting import (
    TRAINING_CONFORMANCE_NOTE,
    format_percent,
)

from tools.quality.tests.docs_site.results_test_support import (
    DIGEST_A as _DIGEST_A,
)
from tools.quality.tests.docs_site.results_test_support import (
    DIGEST_B as _DIGEST_B,
)
from tools.quality.tests.docs_site.results_test_support import (
    FP32_FORMAT as _FP32_FORMAT,
)
from tools.quality.tests.docs_site.results_test_support import (
    N2_B1 as _N2_B1,
)
from tools.quality.tests.docs_site.results_test_support import (
    N2_B16K as _N2_B16K,
)
from tools.quality.tests.docs_site.results_test_support import (
    forward_ceiling as _forward_ceiling,
)
from tools.quality.tests.docs_site.results_test_support import (
    forward_row as _forward_row,
)
from tools.quality.tests.docs_site.results_test_support import (
    gpu_limits as _gpu_limits,
)
from tools.quality.tests.docs_site.results_test_support import (
    pin_checkout as _pin,
)
from tools.quality.tests.docs_site.results_test_support import (
    put_result as _put,
)
from tools.quality.tests.docs_site.results_test_support import (
    strix_device as _strix_device,
)
from tools.quality.tests.docs_site.results_test_support import (
    training_ceiling as _training_ceiling,
)
from tools.quality.tests.docs_site.results_test_support import (
    training_row as _training_row,
)
from tools.quality.tests.docs_site.results_test_support import (
    write_probe_evidence as _write_probe_evidence,
)


def _cpu_fp32_only_limits(bytes_per_sec: float = 180e9) -> dict[str, DeviceLimits]:
    rung = MeasuredRung(
        context_sha256=_DIGEST_A,
        provider="openblas",
        report_sha256=_DIGEST_B,
        matrix_format=_FP32_FORMAT,
        matrix_shape=(2048, 2048, 2048),
        operations_per_second=2e12,
        memory_bytes_per_second=bytes_per_sec,
        memory_working_set_bytes=256 * 1024 * 1024,
        device="AMD Ryzen AI Max+ PRO 395",
        power_profile="performance",
        cache_bytes=64 * 1024 * 1024,
        cpu_model_name="AMD Ryzen AI Max+ PRO 395",
        power_policy_sha256="1" * 64,
    )
    return {"CPU": DeviceLimits(device="CPU", rungs=(rung,))}


def test_should_preserve_both_sides_of_hundred_percent_boundary_when_formatting_utilization(
    checkout: Path, v010_root: Path, tmp_path: Path
) -> None:
    # Given: utilization ratios immediately below and above 100%, plus a real validated row whose
    # theoretical and measured shares both sit at 0.9996 (590,360 ns on 256 GB/s bandwidth).
    device = _strix_device()
    near_full_ref = _forward_ceiling(
        _N2_B1, "GPU", "590360", limits=_gpu_limits(bytes_per_sec=256e9), device=device
    )
    _put(
        checkout,
        canonical_json_bytes(
            _forward_row("cpp-hip-forward-session", _N2_B1, "590360", near_full_ref)
        ),
    )
    # When: formatting directly and projecting the row end-to-end through read_preview_results.
    below = format_percent(Decimal("0.9996"), threshold=Decimal("1"))
    above = format_percent(Decimal("1.0004"), threshold=Decimal("1"))
    base_pin = _pin(checkout)
    evidence = _write_probe_evidence(tmp_path / "hw-boundary.json", commit=base_pin.revision)
    projected = read_preview_results(
        v010_root, ResultsPin(checkout, base_pin.revision, hardware_limits_path=evidence)
    )
    markdown = projected.markdown()
    # Then: neither side rounds onto 100.0%, and both ceiling_formatting call sites render 99.96%.
    assert below == "99.96%"
    assert above == "100.04%"
    assert LIMIT_RULE.removeprefix("- ") == MACHINE_REFERENCES_NOTE
    assert (
        "99.96% of theoretical (memory bandwidth); 99.96% of measured reference (memory bandwidth)"
        in markdown
    )
    assert "100.0% of" not in markdown and "100% of" not in markdown


def test_should_render_machine_references_and_archive_citations_when_projected(
    checkout: Path, v010_root: Path, tmp_path: Path
) -> None:
    # Given: production-built batch-1 and batch-16,384 GPU references from strix-halo.json, plus
    # CPU rows with no machine_reference at batch 1 and at compute-point batch 16,384.
    device = _strix_device()
    limits = _gpu_limits()
    b1_ref = _forward_ceiling(_N2_B1, "GPU", "1950000", limits=limits, device=device)
    b16k_ref = _forward_ceiling(_N2_B16K, "GPU", "230900000", limits=limits, device=device)
    rows = (
        _forward_row("cpp-hip-forward-session", _N2_B1, "1950000", b1_ref),
        _forward_row(
            "cpp-hip-forward-session",
            _N2_B16K,
            "230900000",
            b16k_ref,
            tol_reason=UNTRACED_BATCH_REASON,
        ),
        _forward_row("rust-educational-forward-session", _N2_B1, "18500000", None),
        _forward_row(
            "rust-educational-forward-session",
            _N2_B16K,
            "2474731634688",
            None,
            tol_reason=UNTRACED_BATCH_REASON,
        ),
    )
    for row in rows:
        _put(checkout, canonical_json_bytes(row))
    # When: projecting to docs-site Markdown, HTML, README, and results JSON.
    base_pin = _pin(checkout)
    evidence = _write_probe_evidence(tmp_path / "hw-archive.json", commit=base_pin.revision)
    projected = read_preview_results(
        v010_root, ResultsPin(checkout, base_pin.revision, hardware_limits_path=evidence)
    )
    docs_md = projected.markdown()
    readme_md = projected.markdown(repository_front_page=True)
    html, _ = render_markdown(docs_md)
    # Then: Machine references column renders with Internet Archive dates, 395/PRO 395 substitution,
    # and reached matrix TFLOPS even when machine_reference is absent on a compute point.
    expected = (
        "| Machine references |",
        "30.3% of theoretical (memory bandwidth); 39.7% of measured reference (memory bandwidth)",
        "38.3% of measured reference (compute); 10.7 TFLOPS (matrix work)",
        "| not measured |",
        "| not measured; 0.001 TFLOPS (matrix work) |",
        MACHINE_REFERENCES_NOTE,
        TRAINING_CONFORMANCE_NOTE,
        "(256 / 8) bytes per transfer * 8000 million transfers/s = 256,000,000,000 B/s (256 GB/s)",
        "https://web.archive.org/web/20260819011747/",
        "Internet Archive capture 2026-08-19",
        "https://web.archive.org/web/20261202182213/",
        "Internet Archive capture 2026-12-02",
        "identical Radeon 8060S Graphics, 40 cores, 2900 MHz, used because the PRO 395 page omits",
        "these two AMD pages give no BF16 figure",
    )
    for page in (docs_md, readme_md):
        for fragment in expected:
            assert fragment in page
        assert "| Machine ceiling |" not in page
        assert "AMD publishes no BF16 figure" not in page
    assert projected.ceiling_escalations == ()
    assert "ceiling_escalations" not in projected.record()
    assert "output_check_escalations" not in projected.record()
    for artifact in (docs_md, readme_md, html, json.dumps(projected.record())):
        lowered = artifact.casefold()
        assert "unqualified" not in lowered and "not eligible for publication" not in lowered


def test_should_render_training_references_and_reached_tflops_when_projected(
    checkout: Path, v010_root: Path, tmp_path: Path
) -> None:
    # Given: production-built GPU training (compute + optimizer bandwidth), partial CPU training
    # (memory bandwidth only), and a training row without machine_reference.
    device = _strix_device()
    gpu_ref = _training_ceiling("GPU", "731600000", limits=_gpu_limits(), device=device)
    cpu_ref = _training_ceiling("CPU", "2110000000", limits=_cpu_fp32_only_limits(), device=device)
    rows = (
        _training_row("cpp-hip-forward-session", "731600000", gpu_ref),
        _training_row("rust-educational-forward-session", "2110000000", cpu_ref),
        _training_row("cpp-kokkos-forward-session", "7423389597696", None),
    )
    for row in rows:
        _put(checkout, canonical_json_bytes(row))
    # When: projecting pinned training rows to docs-site Markdown and repository front page.
    base_pin = _pin(checkout)
    evidence = _write_probe_evidence(
        tmp_path / "hw-training.json",
        commit=base_pin.revision,
        cpu_cache=64 * 1024 * 1024,
        gpu_cache=4 * 1024 * 1024,
    )
    projected = read_preview_results(
        v010_root, ResultsPin(checkout, base_pin.revision, hardware_limits_path=evidence)
    )
    docs_md = projected.markdown()
    readme_md = projected.markdown(repository_front_page=True)
    # Then: every compute-point training row shows its reached matrix-work TFLOPS rate regardless
    # of whether references are complete, partial, or absent.
    for page in (docs_md, readme_md):
        assert (
            "37.8% of measured reference "
            "(compute + optimizer bandwidth); 10.1 TFLOPS (matrix work)" in page
        )
        assert (
            "| at least 0.7% of measured reference "
            "(memory bandwidth); 3.52 TFLOPS (matrix work) |" in page
        )
        assert "| not measured; 0.001 TFLOPS (matrix work) |" in page
        assert "Training output was not compared with a numerical reference." in page
        assert TRAINING_CONFORMANCE_NOTE in page
        assert "these two AMD pages give no BF16 figure" in page
    assert projected.output_check_escalations == ()


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param("wrong-matrix-ops", id="wrong-matrix-operations-count"),
        pytest.param("wrong-theoretical-seconds", id="wrong-theoretical-reference-seconds"),
        pytest.param("suppressed-audit", id="suppressed-audit-flag"),
    ],
)
def test_should_refuse_tampered_machine_reference_when_docs_reader_loads_results(
    checkout: Path, v010_root: Path, tamper: str
) -> None:
    # Given: a valid production-built machine_reference with one tampered field.
    device = _strix_device()
    ref = _forward_ceiling(_N2_B1, "GPU", "1950000", limits=_gpu_limits(), device=device)
    if tamper == "wrong-matrix-ops":
        ref["matrix_operations"] = 151_071_744
    elif tamper == "wrong-theoretical-seconds":
        require_object(ref["theoretical"], "theoretical")["reference_seconds"] = "0.0009000"
    else:
        bad = deepcopy(ref)
        require_object(bad["measured_reference"], "measured")["reference_seconds"] = "0.005"
        require_object(bad["measured_reference"], "measured")["utilization_share"] = "2.56410256"
        require_object(bad["audit"], "audit")["engine_exceeds_measured_reference"] = False
        ref = bad
    _put(
        checkout,
        canonical_json_bytes(_forward_row("cpp-hip-forward-session", _N2_B1, "1950000", ref)),
    )
    # When: the docs-site reader validates the pinned commit.
    # Then: fail-closed validation rejects every tampered machine_reference.
    with pytest.raises(ValueError, match="invalid public result file"):
        read_preview_results(v010_root, _pin(checkout))
