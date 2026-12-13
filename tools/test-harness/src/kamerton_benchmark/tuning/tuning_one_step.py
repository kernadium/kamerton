"""Optional warning from the existing untimed one-update memory attempt, never new work."""

from __future__ import annotations

import struct
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject, load_json, require_array, require_object

_ARM_COUNT = 2


def one_step_identity(bundle: Path, memory_run: JsonObject) -> JsonObject:
    if memory_run["status"] != "succeeded":
        return {"status": "not_verified", "reason": "existing_untimed_attempt_failed"}
    sample = require_object(memory_run["sample"], "untimed sample")
    if sample["step_count"] != 1:
        return {"status": "not_verified", "reason": "untimed_attempt_was_not_one_update"}
    report = load_json(
        bundle / "samples" / str(sample["sample_id"]) / "outputs/report.json",
        "one-update report",
        canonical=True,
    )
    steps = require_array(
        require_object(report["provenance"], "provenance")["train_steps"], "steps"
    )
    if report["verb"] != "train" or len(steps) != 1:
        return {"status": "not_verified", "reason": "one_update_training_report_unavailable"}
    output = next(
        (
            require_object(row, "output")
            for row in require_array(report["outputs"], "outputs")
            if require_object(row, "output")["name"] == "next_parameters"
        ),
        None,
    )
    if output is None:
        raise BenchmarkError("BENCH_TUNING_ONE_STEP", "one-update report lacks updated parameters")
    loss = require_object(steps[0], "one-update step")["loss"]
    if isinstance(loss, bool) or not isinstance(loss, (int, float)):
        raise BenchmarkError("BENCH_TUNING_ONE_STEP", "reported loss is not a number")
    try:
        loss_bits = struct.pack("<f", loss).hex()
    except (OverflowError, struct.error) as error:
        raise BenchmarkError("BENCH_TUNING_ONE_STEP", "reported loss is not FP32") from error
    return {
        "status": "observed",
        "reported_fp32_loss_bits": loss_bits,
        "updated_parameter_tensorpack": {
            "sha256": output["sha256"],
            "byte_count": output["byte_count"],
        },
        "scope": "reported_FP32_loss_and_exact_parameter_TensorPack_bytes_including_metadata",
        "numerical_conformance_proof": False,
    }


def one_step_warning(runs: list[JsonObject], enabled: bool) -> JsonObject:
    if not enabled:
        return {"status": "disabled", "numerical_conformance_proof": False}
    identities = [
        require_object(require_object(run["report"], "report")["tuning"], "tuning").get(
            "one_step_identity"
        )
        for run in runs[:2]
    ]
    if len(identities) != _ARM_COUNT or any(
        not isinstance(row, dict) or row.get("status") != "observed" for row in identities
    ):
        return {
            "status": "not_verified",
            "reason": "one_update_identities_unavailable",
            "numerical_conformance_proof": False,
        }
    return {
        "status": "matched" if identities[0] == identities[1] else "warning_mismatch",
        "arm_identities": identities,
        "numerical_conformance_proof": False,
        "mismatch_is_not_automatic_tuning_rejection": True,
    }
