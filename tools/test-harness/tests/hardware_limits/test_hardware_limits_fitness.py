"""Fitness rejection controls and failed-postflight model admission, never hardware claims."""

from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_benchmark.hardware_limits.errors import ConfigurationError
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_fitness import verify_fitness
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_report import (
    load_verified_cpu_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.schemas import JsonObject
from kamerton_benchmark.hardware_limits.work_model.ladder import rung_from_verified_report

from hardware_limits.hardware_limits_cpu_support import (
    create_cpu_roof_probe_fixture,
    recompute_measurement_binding_sha256,
)
from hardware_limits.hardware_limits_fitness_support import (
    POSTFLIGHT_FAILURE_CASES,
    apply_unfit_postflight,
    create_fitness_document,
)


def _set(document: JsonObject, path: str, value: object) -> None:
    selected: object = document
    parts = path.split("/")
    for part in parts[:-1]:
        selected = (
            selected[int(part)]
            if isinstance(selected, list)
            else cast(dict[str, Any], selected)[part]
        )
    if isinstance(selected, list):
        selected[int(parts[-1])] = value
    else:
        cast(dict[str, Any], selected)[parts[-1]] = value


@pytest.mark.parametrize(
    "path,value,message",
    [
        pytest.param(
            "thresholds/maximum_cpu_busy_percent", 6, "thresholds", id="cpu-busy-threshold"
        ),
        pytest.param("preflight/verdict", "fail", "verdict", id="preflight-verdict"),
        pytest.param(
            "preflight/samples/1/elapsed_nanoseconds", "9999999999", "interval", id="interval"
        ),
        pytest.param("preflight/samples/1/sample_index", 3, "indices", id="sample-order"),
        pytest.param(
            "preflight/samples/1/cpu_stat_counters",
            ["1051", "0", "500", "20949", "1000", "0", "0", "0"],
            "unfit",
            id="preflight-genuinely-busy",
        ),
        pytest.param(
            "preflight/samples/1/cpu_stat_counters",
            ["999", "0", "500", "21000", "1000", "0", "0", "0"],
            "unfit",
            id="preflight-counter-regression",
        ),
        pytest.param(
            "preflight/samples/1/cpu_temperature_millicelsius",
            "80001",
            "unfit",
            id="preflight-temperature",
        ),
        pytest.param(
            "preflight/samples/1/memory_available_kibibytes",
            "79999",
            "unfit",
            id="preflight-memory",
        ),
        pytest.param(
            "preflight/samples/1/swap_pages_in", "13", "unfit", id="preflight-swap-page-in"
        ),
        pytest.param(
            "preflight/samples/1/swap_pages_out", "1275", "unfit", id="preflight-swap-regression"
        ),
        pytest.param("postflight/sample/sample_index", 3, "index", id="postflight-index"),
        pytest.param(
            "postflight/sample/elapsed_nanoseconds", "29999999999", "precedes", id="postflight-time"
        ),
        pytest.param(
            "postflight/sample/memory_total_kibibytes", "100001", "capacity", id="capacity-drift"
        ),
        pytest.param(
            "postflight/absolute_temperature_drift_millicelsius", "701", "drift", id="false-drift"
        ),
        pytest.param("postflight/limits_passed", False, "verdict", id="false-verdict"),
        pytest.param(
            "scope/temperature_source_absolute_path",
            "/fixture/temp1_input",
            "sysfs",
            id="outside-sysfs-sensor",
        ),
        pytest.param(
            "scope/temperature_source_absolute_path",
            "/sys/devices/fixture/arbitrary",
            "sysfs",
            id="not-a-temperature-attribute",
        ),
    ],
)
def test_should_reject_fitness_mutations_when_retained_samples_disagree(
    path: str, value: object, message: str
) -> None:
    # Given: one adjacent mutation of independently constructed sustained fitness evidence.
    document = create_fitness_document()
    _set(document, path, value)
    # When: the actual fitness verifier reaches its corresponding rejection branch.
    with pytest.raises(ConfigurationError) as failure:
        verify_fitness(document)
    # Then: the actual rejection names the altered independently reconstructed fact.
    assert message in str(failure.value)


def test_should_accept_known_idle_host_even_when_load_average_exceeds_old_threshold() -> None:
    # Given: a known-idle host (/proc/stat busy <= 5%) whose 1-minute loadavg is high.
    high_load = 9.5
    document = create_fitness_document()
    for index in range(4):
        _set(document, f"preflight/samples/{index}/load_average_1m", high_load)
    # When: the CPU roof fitness verifier evaluates the sustained preflight windows.
    verified = verify_fitness(document)
    # Then: load average is retained as diagnostic only and never vetoes an idle host.
    assert all(sample.load_average_1m == high_load for sample in verified.preflight_samples)


def test_should_accept_stale_used_swap_when_vmstat_paging_counters_stay_constant() -> None:
    # Given: stale swap occupancy (swap_free < swap_total) with constant pswpin/pswpout counters.
    stale_swap_free_kib = 1024
    document = create_fitness_document()
    for index in range(4):
        _set(document, f"preflight/samples/{index}/swap_free_kibibytes", str(stale_swap_free_kib))
    _set(document, "postflight/sample/swap_free_kibibytes", str(stale_swap_free_kib))
    # When: the CPU roof fitness verifier evaluates preflight and postflight samples.
    verified = verify_fitness(document)
    # Then: stale swap occupancy is retained as observation only and passes with zero paging.
    assert verified.postflight_limits_passed is True
    assert verified.postflight_sample.swap_free_kibibytes == stale_swap_free_kib


@pytest.mark.parametrize(
    "case_id",
    [
        pytest.param("temperature-only", id="temperature-only"),
        pytest.param("drift-only", id="drift-only"),
        pytest.param("memory-only", id="memory-only"),
        pytest.param("swap-only", id="swap-only"),
        pytest.param("combined-all-four", id="combined-all-four"),
    ],
)
def test_should_refuse_measured_rungs_when_an_authenticated_postflight_is_unfit(
    tmp_path: Path, case_id: str
) -> None:
    # Given: valid raw probes with an honestly false, independently reconstructed postflight.
    case = POSTFLIGHT_FAILURE_CASES[case_id]
    fixture = create_cpu_roof_probe_fixture(tmp_path)
    apply_unfit_postflight(fixture.document, case)
    binding = recompute_measurement_binding_sha256(fixture.document)
    cast(JsonObject, fixture.document["measurement_binding"])["sha256"] = binding
    for role in ("compute", "memory_bandwidth"):
        cast(JsonObject, fixture.document[role])["measurement_binding_sha256"] = binding
    report = load_verified_cpu_roof_probe_report(
        fixture.write(), repository_root=fixture.repository_root
    )
    # When: model admission consumes the verified postflight instead of ignoring it.
    with pytest.raises(ConfigurationError, match="postflight fitness failed") as failure:
        rung_from_verified_report(
            report, "a" * 64, power_profile="performance", power_policy_sha256="b" * 64
        )
    # Then: evidence stays retained and the refusal names every failing postflight condition.
    assert report.fitness.postflight_limits_passed is False
    message = str(failure.value)
    for token in case.expected_tokens:
        assert token in message
    for token in case.absent_tokens:
        assert token not in message
