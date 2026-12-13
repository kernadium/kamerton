"""Shared staging helpers for batch-1 BF16 smoke-line policy tests."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import numpy as np
from kamerton_benchmark.forward_session.distinct_examples import (
    DESCRIPTOR_FIELD,
    DISTINCT_EXAMPLE_COUNT,
)
from kamerton_benchmark.forward_session.reference.asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
)
from kamerton_benchmark.forward_session.reference.metrics import median_reference_magnitude
from kamerton_benchmark.forward_session.reference.source import reference_source
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_FILE,
    ANSWER_SCHEMA,
    COMMITTED_ANSWER_DIRECTORY,
    OUTPUT_COMPARISON_ID,
    TOLERANCE_PHASE,
    answer_folder,
    answer_identity,
)
from kamerton_benchmark.forward_session.reference_examples import (
    EXAMPLES_SCHEMA,
    network_examples_digest,
)
from kamerton_benchmark.forward_session.workload_profile import (
    load_workload_profile,
    materialize_workload_profile,
)
from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.configuration import (
    ModelConfiguration,
    decode_initialization_input,
    initialization_input_bytes,
)
from kamerton_canonical.data_type.bfloat16 import bfloat16_bits_from_float64
from kamerton_canonical.engine import initialize_parameters
from kamerton_canonical.runner.artifacts.artifact_records import parameter_records
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

from .reference_support import EXECUTION, PLAN_FOLDER, SOURCE_ROOT, cache_weights, reference

_NONDISCRIMINATING_MODEL: JsonObject = {
    "input_width": 32,
    "model_width": 8,
    "intermediate_width": 16,
    "block_count": 1,
    "output_width": 1,
    "output_bias": False,
    "rms_epsilon": 1e-6,
}
_NETWORK_1_BATCH1_PROFILE = Path("benchmarks/profiles/network-1-batch1.json")


def model_configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=32,
        model_width=8,
        intermediate_width=16,
        block_count=1,
        output_width=1,
        output_bias=False,
        rms_epsilon=1e-6,
    )


def nondiscriminating_batch1_inputs() -> tuple[
    bytes, bytes, np.ndarray[tuple[int, int], np.dtype[np.float32]]
]:
    """Build real seeded weights and a batch-1 input whose canonical BF16 gate genuinely refuses."""
    model = model_configuration()
    seed_bytes = initialization_input_bytes(0x123)
    parameters = initialize_parameters(
        model,
        decode_initialization_input(
            seed_bytes,
            expected_byte_count=len(seed_bytes),
            expected_sha256=sha256_bytes(seed_bytes),
        ),
    )
    input_weight = parameters["input_projection.weight"].astype(np.float64)
    _, _, right_singular = np.linalg.svd(input_weight)
    null_input = right_singular[-1].astype(np.float32).reshape(1, 32)
    weights_payload = encode_tensorpack(parameter_records(model, parameters))
    return seed_bytes, weights_payload, null_input


def write_nondiscriminating_batch1_plan(root: Path) -> tuple[Path, JsonObject, JsonObject]:
    """Create a prepared batch-1 BF16 plan that triggers real bf16_nondiscriminating_at_extent."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    numerics = Path("spec/decisions/NUMERICS-001.json")
    reference(root, numerics, (SOURCE_ROOT / numerics).read_bytes())
    seed_bytes, weights_payload, null_input = nondiscriminating_batch1_inputs()
    seed_ref = reference(root, PLAN_FOLDER / "seed.json", seed_bytes)
    input_record = TensorRecord(
        name="input", dtype=TensorDType.FP32, shape=(1, 32), payload=null_input.tobytes()
    )
    target_record = TensorRecord(
        name="target",
        dtype=TensorDType.FP32,
        shape=(1, 1),
        payload=np.zeros((1, 1), dtype="<f4").tobytes(),
    )
    input_ref = reference(root, PLAN_FOLDER / "input-0.tpk", encode_tensorpack((input_record,)))
    target_ref = reference(root, PLAN_FOLDER / "target.tpk", encode_tensorpack((target_record,)))
    workload_doc: JsonObject = {
        "model_configuration": _NONDISCRIMINATING_MODEL,
        "workload_configuration": {"batch_size": 1, "loss_identity": "mean_squared_error"},
        "initialization_input": seed_ref,
        "steps": [{"input": input_ref, "target": target_ref}],
    }
    workload_ref = reference(
        root, PLAN_FOLDER / "workload.json", canonical_json_bytes(workload_doc)
    )
    plan_doc: JsonObject = {
        "cells": [{"requested_execution": EXECUTION, "training_profile": workload_ref}]
    }
    plan_path = PLAN_FOLDER / "plan.json"
    reference(root, plan_path, canonical_json_bytes(plan_doc))
    weights_digest = cache_weights(root, weights_payload)
    identity = answer_identity(root, workload_doc, EXECUTION, input_ref, weights_digest)
    return plan_path, weights_digest, identity


def perturbed_bf16_output(reference_record: TensorRecord, delta: float) -> bytes:
    words = np.frombuffer(reference_record.payload, dtype="<u2")
    values = (words.astype("<u4") << 16).view("<f4")
    codes = [bfloat16_bits_from_float64(float(item + delta)) for item in values]
    perturbed = TensorRecord(
        name=reference_record.name,
        dtype=TensorDType.BF16,
        shape=reference_record.shape,
        payload=np.array(codes, dtype="<u2").tobytes(),
    )
    return encode_tensorpack((perturbed,))


def _write_answer_doc(
    folder: Path,
    identity: JsonObject,
    weights_digest: JsonObject,
    output_record: TensorRecord,
    *,
    refusal: JsonObject | None = None,
) -> None:
    payload = encode_tensorpack((output_record,))
    digest = sha256_bytes(payload)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{digest}.tpk").write_bytes(payload)
    doc: JsonObject = {
        "schema": ANSWER_SCHEMA,
        "identity": identity,
        "parameters": weights_digest,
        "output": {"path": f"{digest}.tpk", "byte_count": len(payload), "sha256": digest},
        "tolerance_asset": None,
        "reference_source": reference_source(),
    }
    if refusal is not None:
        doc["tolerance_asset_refusal"] = refusal
    (folder / ANSWER_FILE).write_bytes(canonical_json_bytes(doc))


def _stage_examples_answer(
    root: Path,
    identity: JsonObject,
    examples_digest: JsonObject,
    example_magnitude: float,
    identity_overrides: JsonObject | None,
) -> float:
    examples_record = TensorRecord(
        name="output",
        dtype=TensorDType.BF16,
        shape=(DISTINCT_EXAMPLE_COUNT, 1),
        payload=np.asarray(
            [bfloat16_bits_from_float64(example_magnitude)] * DISTINCT_EXAMPLE_COUNT, dtype="<u2"
        ).tobytes(),
    )
    network_id: JsonObject = {
        "schema": EXAMPLES_SCHEMA,
        "model_configuration": identity["model_configuration"],
        "numeric_mode": identity["numeric_mode"],
        "initialization_input": identity["initialization_input"],
        "weights": identity["weights"],
        "reference_profile": identity["reference_profile"],
        "reference_source": identity["reference_source"],
        "examples": examples_digest,
        "example_count": DISTINCT_EXAMPLE_COUNT,
    }
    if identity_overrides is not None:
        network_id.update(identity_overrides)
    _write_answer_doc(
        root / COMMITTED_ANSWER_DIRECTORY / answer_folder(network_id).name,
        network_id,
        require_object(network_id["weights"], "network weights"),
        examples_record,
    )
    return median_reference_magnitude(examples_record)


def stage_refused_network_batch1_repo(
    root: Path,
    *,
    example_magnitude: float,
    batch1_magnitude: float = 1.0,
    identity_overrides: JsonObject | None = None,
) -> tuple[JsonObject, JsonObject, JsonObject, TensorRecord, float]:
    """Materialize Network-1 batch-1 (no distinct_examples) with refused asset & 251 examples."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    for rel in (Path("spec/decisions/NUMERICS-001.json"), _NETWORK_1_BATCH1_PROFILE):
        reference(root, rel, (SOURCE_ROOT / rel).read_bytes())
    profile = load_workload_profile(root, _NETWORK_1_BATCH1_PROFILE)
    with closing(FileStore(root / "build")) as store:
        workload_ref = materialize_workload_profile(root, store, PLAN_FOLDER, profile, step_count=1)
    workload_doc = load_json(root / str(workload_ref["path"]), "batch1 workload")
    manifest_ref = require_object(workload_doc["scenario_manifest"], "scenario_manifest")
    assert DESCRIPTOR_FIELD not in load_json(root / str(manifest_ref["path"]), "batch1 descriptor")
    examples_digest = network_examples_digest(root, workload_doc)
    assert examples_digest is not None
    reference(
        root,
        PLAN_FOLDER / "plan.json",
        canonical_json_bytes(
            {"cells": [{"requested_execution": EXECUTION, "training_profile": workload_ref}]}
        ),
    )
    weights_digest = cache_weights(
        root,
        encode_tensorpack(
            (TensorRecord(name="w", dtype=TensorDType.BF16, shape=(1,), payload=b"\x80\x3f"),)
        ),
    )
    input_ref = require_object(
        require_object(require_array(workload_doc["steps"], "steps")[0], "step 0")["input"],
        "step 0 input",
    )
    identity = answer_identity(root, workload_doc, EXECUTION, input_ref, weights_digest)
    batch1_record = TensorRecord(
        name="output",
        dtype=TensorDType.BF16,
        shape=(1, 1),
        payload=np.asarray([bfloat16_bits_from_float64(batch1_magnitude)], dtype="<u2").tobytes(),
    )
    _write_answer_doc(
        root / answer_folder(identity),
        identity,
        weights_digest,
        batch1_record,
        refusal={
            "reason_id": BF16_NONDISCRIMINATING_REASON,
            "phase": TOLERANCE_PHASE,
            "comparison_id": OUTPUT_COMPARISON_ID,
        },
    )
    median = _stage_examples_answer(
        root, identity, examples_digest, example_magnitude, identity_overrides
    )
    return weights_digest, identity, examples_digest, batch1_record, median
