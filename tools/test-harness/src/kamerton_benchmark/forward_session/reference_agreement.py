"""Cross-engine agreement: a second witness beside the reference answer.

Results whose timed sessions ran the same network, batch, store type, weights seed and input
under the same answer identity are compared with each other. The element-wise median of their
final outputs is the engines' consensus, and each engine's largest distance from it is reported.
The reference is flagged suspect when more than half of the engines are closer to that median
than the reference is, and each of those engines is more than one stored step from the
reference: most engines then agree with each other but not with the reference, so a reference
defect at a large size cannot silently make correct engines look wrong. One stored step is
excluded because a single rounding of a legal summation order can move a value by one step.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from kamerton_canonical.diagnostics.tolerance_calibration_records import calibrated_record_values
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.tensorpack import TensorRecord

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_object,
)
from .reference.metrics import ulp_distance
from .reference_answer import load_reference_answer
from .reference_check import identified_sessions

# contract: a median of two outputs cannot tell which one is wrong, so three engines is the least.
MINIMUM_ENGINES = 3


def cross_engine_agreement(root: Path, results: dict[str, Path]) -> JsonObject | None:
    """Agreement among the given routes' results (route id to result folder) on one network."""
    groups: dict[bytes, tuple[JsonObject, dict[str, TensorRecord]]] = {}
    for route, bundle in sorted(results.items()):
        for identity, output in _final_outputs(root, bundle):
            key = canonical_json_bytes(identity)
            groups.setdefault(key, (identity, {}))[1].setdefault(route, output)
    judged = [
        _group(root, identity, outputs)
        for identity, outputs in groups.values()
        if len(outputs) >= MINIMUM_ENGINES
    ]
    if not judged:
        return None
    from_median: dict[str, float] = {}
    for row in judged:
        for route, distance in require_object(row["from_median"], "distances").items():
            from_median[route] = max(from_median.get(route, 0.0), float(str(distance)))
    references = [row["reference_from_median"] for row in judged]
    suspect = [row for row in judged if row["reference_suspect"] is True]
    return {
        "engine_count": max(int(str(row["engine_count"])) for row in judged),
        "from_median": dict[str, JsonValue](sorted(from_median.items())),
        "reference_from_median": None
        if None in references
        else max(float(str(value)) for value in references),
        "reference_suspect": bool(suspect),
        "closer_engine_count": max(
            (int(str(row["closer_engine_count"])) for row in suspect or judged), default=0
        ),
    }


def _final_outputs(root: Path, bundle: Path) -> list[tuple[JsonObject, TensorRecord]]:
    try:
        rows = identified_sessions(root, bundle)
    except BenchmarkError:
        return []  # A run whose store types differ has no shared answer identity to join.
    return [(identity, stored_tensor_records(session.output)[0]) for identity, session in rows]


def _group(root: Path, identity: JsonObject, outputs: dict[str, TensorRecord]) -> JsonObject:
    """One input's engines: distances from their median and the reference-suspect test."""
    values = {route: calibrated_record_values(record)[0] for route, record in outputs.items()}
    shapes = {value.shape for value in values.values()}
    if len(shapes) != 1:
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "engines stored outputs of other shapes")
    median = np.median(np.stack(list(values.values())), axis=0)
    from_median = {route: float(np.max(np.abs(value - median))) for route, value in values.items()}
    answer = load_reference_answer(root, identity)
    reference_from_median: float | None = None
    closer: list[str] = []
    suspect = False
    if answer is not None:
        reference = calibrated_record_values(answer.output)[0]
        reference_from_median = float(np.max(np.abs(reference - median)))
        closer = [
            route for route, distance in from_median.items() if distance < reference_from_median
        ]
        suspect = 2 * len(closer) > len(outputs) and all(
            ulp_distance(answer.output, outputs[route]) > 1 for route in closer
        )
    return {
        "engine_count": len(outputs),
        "from_median": dict[str, JsonValue](from_median),
        "reference_from_median": reference_from_median,
        "reference_suspect": suspect,
        "closer_engine_count": len(closer),
    }
