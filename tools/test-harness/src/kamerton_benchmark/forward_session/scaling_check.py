"""Twice the forward passes take about twice the time: the scaling guard rail.

The calibration session doubles its warm measured work until one RUN reaches the target duration
(time_budget.py), so its last two calibration RUNs are N/2 and N warm forwards of the same inputs,
timed the same way. When the engine really runs every forward the second takes about twice as
long. A ratio below the band means the time did not grow with the work: dead-code elimination, a
reused result or skipped forwards. A ratio above it means the engine slows down as the work grows
(throttling or accumulating state).

The scaling band is derived from the plan's warm-up stability ratio (sampling
stable_ratio_max, 1.10): the doubling ratio must lie within [2 / 1.10, 2 x 1.10]
([1.8182, 2.2000]).

The check marks a row, it never withholds a time: outside the band the measured time stays and
the report carries a label naming the direction. Without a doubling pair (for example when one
warm forward already reaches the target duration) the check is not assessed and says so. The check
reads only retained values, so replay recomputes it exactly.
"""

from __future__ import annotations

from decimal import Decimal

from ..jsonio import BenchmarkError, JsonObject, require_array, require_object

SCALING_CHECK = "scaling_check"
BELOW_BAND = "scaling_check_below_band"
ABOVE_BAND = "scaling_check_above_band"
NOT_ASSESSED = "scaling_check_not_assessed"
_LABELS = {"below_band": BELOW_BAND, "above_band": ABOVE_BAND, "not_assessed": NOT_ASSESSED}
# derived: twice the forwards; the band is this ratio divided and multiplied by the stability
# ratio, so a stricter or looser warm-up rule moves the band with it.
_DOUBLING = Decimal(2)
_RATIO_PLACES = Decimal("0.0001")


def scaling_band(parameters: JsonObject) -> JsonObject:
    stable = Decimal(str(require_object(parameters["sampling"], "sampling")["stable_ratio_max"]))
    return {
        "minimum_ratio": str((_DOUBLING / stable).quantize(_RATIO_PLACES)),
        "maximum_ratio": str((_DOUBLING * stable).quantize(_RATIO_PLACES)),
        "basis": "two divided and multiplied by the plan's warm-up stability ratio",
    }


def scaling_check(metadata: JsonObject, parameters: JsonObject) -> JsonObject:
    """The calibration's last doubling: both RUNs, their time ratio and where it lies."""
    band = scaling_band(parameters)
    pair = _doubling_pair(metadata)
    record: JsonObject = {
        "check": SCALING_CHECK,
        "band": band,
        "smaller": None,
        "larger": None,
        "ratio": None,
        "status": "not_assessed",
    }
    if pair is None:
        return record
    smaller, larger = pair
    ratio = (Decimal(str(larger["duration_ns"])) / Decimal(str(smaller["duration_ns"]))).quantize(
        _RATIO_PLACES
    )
    status = (
        "below_band"
        if ratio < Decimal(str(band["minimum_ratio"]))
        else "above_band"
        if ratio > Decimal(str(band["maximum_ratio"]))
        else "within_band"
    )
    return {**record, "smaller": smaller, "larger": larger, "ratio": str(ratio), "status": status}


def _doubling_pair(metadata: JsonObject) -> tuple[JsonObject, JsonObject] | None:
    """The last two calibration RUNs when the second ran exactly twice the first's forwards."""
    calibration = metadata.get("calibration")
    if calibration is None:
        return None
    sample = require_object(require_object(calibration, "calibration")["sample"], "sample")
    record = require_object(sample["session_time_budget"], "calibration record")
    runs = [
        require_object(run, "calibration run")
        for run in require_array(record["runs"], "calibration runs")
        if require_object(run, "calibration run")["phase"] == "calibration"
    ]
    if len(runs) < len(("smaller", "larger")):
        return None
    smaller, larger = runs[-2], runs[-1]
    if int(str(larger["work_count"])) != 2 * int(str(smaller["work_count"])):
        return None
    return (
        {"work_count": smaller["work_count"], "duration_ns": smaller["duration_ns"]},
        {"work_count": larger["work_count"], "duration_ns": larger["duration_ns"]},
    )


def apply_scaling_check(metadata: JsonObject, failures: list[str]) -> JsonObject:
    """Return the report member and append its direction label; the time is never withheld."""
    if "scaling_check" not in metadata:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "forward session lacks scaling_check")
    check = require_object(metadata["scaling_check"], "scaling check")
    label = _LABELS.get(str(check["status"]))
    if label is not None:
        failures.append(label)
    return {"scaling_check": check}


def verify_scaling_check(metadata: JsonObject, parameters: JsonObject) -> None:
    """Replay: require scaling_check to equal its recomputation from the retained calibration."""
    if "scaling_check" not in metadata:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "forward session lacks scaling_check")
    if require_object(metadata["scaling_check"], "scaling check") != scaling_check(
        metadata, parameters
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "scaling check differs from calibration")
