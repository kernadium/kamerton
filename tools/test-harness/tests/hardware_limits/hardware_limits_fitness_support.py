"""Independent fixture construction for CPU sustained-fitness evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from kamerton_benchmark.hardware_limits.schemas import JsonObject, JsonValue

_PREFLIGHT_SAMPLE_COUNT = 4


def create_fitness_document() -> JsonObject:
    """Create four sustained samples plus one postflight observation."""

    samples: list[JsonValue] = [
        _sample(
            index,
            index * 10_000_000_000,
            0.25 + index * 0.05,
            50_000 + index * 100,
            (1000 + index * 10, 0, 500 + index * 5, 20_000 + index * 985, 1000, 0, 0, 0),
        )
        for index in range(4)
    ]
    return {
        "policy_id": "cpu-sustained-quiet-v3",
        "scope": {
            "cpu_usage_source": "/proc/stat",
            "cpu_usage_visibility": "linux_proc_stat_aggregate_cpu_first_eight_counters_whole_host",
            "load_source": "/proc/loadavg",
            "load_visibility": (
                "linux_proc_loadavg_as_exposed_in_current_container_host_relationship_unverified"
            ),
            "memory_source": "/proc/meminfo",
            "swap_paging_source": "/proc/vmstat",
            "swap_paging_visibility": "linux_proc_vmstat_pswpin_pswpout_whole_host",
            "temperature_source_absolute_path": "/sys/devices/fixture/temp1_input",
            "process_visibility": "current_linux_pid_namespace_only",
            "pid_namespace_identity": "pid:[1234]",
            "publication_scope": "diagnostic_only_host_competitor_absence_unassessable",
        },
        "thresholds": {
            "preflight_sample_count": 4,
            "preflight_interval_nanoseconds": "10000000000",
            "maximum_cpu_busy_percent": 5,
            "maximum_cpu_temperature_millicelsius": "80000",
            "maximum_cpu_temperature_drift_millicelsius": "5000",
            "minimum_available_memory_ratio_numerator": "4",
            "minimum_available_memory_ratio_denominator": "5",
            "require_no_swap_paging": True,
        },
        "preflight": {
            "verdict": "pass",
            "start_monotonic_nanoseconds": "1000000000",
            "samples": samples,
        },
        "postflight": {
            "sample": _sample(
                4,
                40_000_000_000,
                2.0,
                51_000,
                (1500, 0, 600, 23_500, 1000, 0, 0, 0),
            ),
            "absolute_temperature_drift_millicelsius": "700",
            "limits_passed": True,
        },
    }


def fitness_binding_fields(document: JsonObject) -> tuple[str, ...]:
    """Serialize fixture fitness fields independently from the verifier."""

    scope = _object(document, "scope")
    preflight = _object(document, "preflight")
    postflight = _object(document, "postflight")
    fields = [
        cast(str, scope["cpu_usage_source"]),
        cast(str, scope["cpu_usage_visibility"]),
        cast(str, scope["load_source"]),
        cast(str, scope["load_visibility"]),
        cast(str, scope["memory_source"]),
        cast(str, scope["swap_paging_source"]),
        cast(str, scope["swap_paging_visibility"]),
        cast(str, scope["temperature_source_absolute_path"]),
        cast(str, scope["process_visibility"]),
        cast(str, scope["pid_namespace_identity"]),
        cast(str, scope["publication_scope"]),
        "4",
        "10000000000",
        "5",
        "80000",
        "5000",
        "4",
        "5",
        "true",
        cast(str, preflight["start_monotonic_nanoseconds"]),
    ]
    for value in cast(list[JsonValue], preflight["samples"]):
        fields.extend(_sample_binding_fields(cast(JsonObject, value)))
    fields.extend(_sample_binding_fields(_object(postflight, "sample")))
    fields.extend(
        (
            cast(str, postflight["absolute_temperature_drift_millicelsius"]),
            "true" if cast(bool, postflight["limits_passed"]) else "false",
        )
    )
    return tuple(fields)


def _sample(
    index: int,
    elapsed: int,
    load: float,
    temperature: int,
    cpu_stat_counters: tuple[int, ...],
) -> JsonObject:
    return {
        "sample_index": index,
        "elapsed_nanoseconds": str(elapsed),
        "load_average_1m": load,
        "cpu_temperature_millicelsius": str(temperature),
        "memory_total_kibibytes": "100000",
        "memory_available_kibibytes": "90000" if index < _PREFLIGHT_SAMPLE_COUNT else "89000",
        "swap_total_kibibytes": "4096",
        "swap_free_kibibytes": "2048",
        "cpu_stat_counters": [str(counter) for counter in cpu_stat_counters],
        "swap_pages_in": "12",
        "swap_pages_out": "1276",
    }


def _sample_binding_fields(document: JsonObject) -> tuple[str, ...]:
    return (
        str(document["sample_index"]),
        cast(str, document["elapsed_nanoseconds"]),
        format(float(cast(int | float, document["load_average_1m"])), ".17g"),
        cast(str, document["cpu_temperature_millicelsius"]),
        cast(str, document["memory_total_kibibytes"]),
        cast(str, document["memory_available_kibibytes"]),
        cast(str, document["swap_total_kibibytes"]),
        cast(str, document["swap_free_kibibytes"]),
        *(cast(str, value) for value in cast(list[JsonValue], document["cpu_stat_counters"])),
        cast(str, document["swap_pages_in"]),
        cast(str, document["swap_pages_out"]),
    )


def _object(document: JsonObject, field_name: str) -> JsonObject:
    return cast(JsonObject, document[field_name])


def create_power_observation() -> JsonObject:
    return {
        "power_profile": {"status": "observed", "value": "performance", "source": "/sys/profile"},
        "mains": {"status": "online", "supplies": []},
        "cpu_policies": [{"status": "observed", "value": "performance", "source": "/sys/policy"}],
        "gpu_policies": [],
        "gpu_pci_bus_id": None,
        "host_boot_id_sha256": "a" * 64,
        "diagnostic_sensors_not_policy": [],
    }


@dataclass(frozen=True, slots=True)
class PostflightFailureCase:
    case_id: str
    updates: dict[str, str]
    baseline_temperature: str | None
    expected_tokens: tuple[str, ...]
    absent_tokens: tuple[str, ...]


POSTFLIGHT_FAILURE_CASES: dict[str, PostflightFailureCase] = {
    case.case_id: case
    for case in (
        PostflightFailureCase(
            "temperature-only",
            {"cpu_temperature_millicelsius": "80001"},
            "78000",
            ("temperature=80001mC",),
            ("drift=", "memory=", "swap_paging="),
        ),
        PostflightFailureCase(
            "drift-only",
            {"cpu_temperature_millicelsius": "56000"},
            None,
            ("drift=5700mC",),
            ("temperature=", "memory=", "swap_paging="),
        ),
        PostflightFailureCase(
            "memory-only",
            {"memory_available_kibibytes": "79999"},
            None,
            ("memory=79999/100000KiB",),
            ("temperature=", "drift=", "swap_paging="),
        ),
        PostflightFailureCase(
            "swap-only",
            {"swap_pages_in": "15", "swap_pages_out": "1276"},
            None,
            ("swap_paging=pswpin=+3,pswpout=0",),
            ("temperature=", "drift=", "memory="),
        ),
        PostflightFailureCase(
            "combined-all-four",
            {
                "cpu_temperature_millicelsius": "85000",
                "memory_available_kibibytes": "70000",
                "swap_pages_in": "16",
                "swap_pages_out": "1285",
            },
            None,
            (
                "temperature=85000mC",
                "drift=34700mC",
                "memory=70000/100000KiB",
                "swap_paging=pswpin=+4,pswpout=+9",
            ),
            (),
        ),
    )
}


def apply_unfit_postflight(document: JsonObject, case: PostflightFailureCase) -> None:
    """Mutate a CPU roof fixture to retain an honestly failed postflight observation."""

    fitness = _object(document, "fitness")
    preflight_samples = cast(list[JsonObject], _object(fitness, "preflight")["samples"])
    if case.baseline_temperature is not None:
        preflight_samples[-1]["cpu_temperature_millicelsius"] = case.baseline_temperature
    baseline = int(cast(str, preflight_samples[-1]["cpu_temperature_millicelsius"]))
    postflight = _object(fitness, "postflight")
    sample = _object(postflight, "sample")
    sample.update(case.updates)
    temperature = int(cast(str, sample["cpu_temperature_millicelsius"]))
    postflight["absolute_temperature_drift_millicelsius"] = str(abs(temperature - baseline))
    postflight["limits_passed"] = False


__all__ = [
    "POSTFLIGHT_FAILURE_CASES",
    "PostflightFailureCase",
    "apply_unfit_postflight",
    "create_fitness_document",
    "create_power_observation",
    "fitness_binding_fields",
]
