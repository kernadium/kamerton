"""The reference's answers for the distinct examples a batch above 1 repeats, computed once.

Above batch 1 a workload's input repeats 251 distinct examples (distinct_examples.py), named by
its descriptor through the examples file's checksum. The reference answers them once per network,
weights, store type and reference, one example at a time (a batch-1 forward each), and every batch
size of that network reuses the same answers: no answer depends on the batch. The answer is
stored in the ordinary answer format, with an identity naming the examples instead of a batch and
an input. It keeps no TOL-001 forward asset: one example's asset is about 2.6 MB for network 1 and
15 MB for network 2, so 251 of them exceed the 256 MiB bound an answer may keep, and the check
then says that TOL-001 gives no tolerance at this batch size.
"""

from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import numpy as np
from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
    model_sha256,
)
from kamerton_canonical.data_type import FloatTensor, require_numeric_mode
from kamerton_canonical.engine import (
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    evaluate_forward,
)
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    parse_json_bytes,
    require_integer,
    require_object,
    sha256_bytes,
)
from ..runtime.route_inputs import authenticated_reference
from .distinct_examples import DESCRIPTOR_FIELD, DISTINCT_EXAMPLE_COUNT, ROW_RULE, repeated_rows
from .reference.answer_files import (
    envelope_cross_check,
    matched_cross_check,
    require_reusable_cross_check,
)
from .reference.worker_limits import select_worker_count as _select_worker_count
from .reference_answer import (
    AnswerFacts,
    CachedWeights,
    ComputedAnswer,
    ReferenceAnswer,
    _admitted_profile,
    _synthesized_payload,
    answer_identity,
    compute_answers_for_weights,
    computed_answer,
    cycle_inputs,
    load_reference_answer,
    load_weights,
    model_from_configuration,
    plan_workload,
    projected_asset_bytes,
    reference_profile,
    store_answer,
    stored_output,
    workload_configuration,
)
from .reference_weights import (
    cache_synthesized_weights,
    cached_weights,
    file_digest,
    matching_weights,
)

EXAMPLES_SCHEMA = "kamerton.reference-example-answers/v1"
FORWARD_PRODUCER = "kamerton_canonical.engine.evaluate_forward, one example at a time (batch 1)"
SYNTHESIZED_WEIGHTS_PRODUCER = (
    "kamerton_canonical.engine.initialize_parameters (PRNG-001 seed), cached by checksum"
)
_MAXIMUM_BATCH = (1 << 31) - 1
_NETWORK_IDENTITY_FIELDS: Final = (
    "model_configuration",
    "numeric_mode",
    "initialization_input",
    "weights",
    "reference_profile",
    "reference_source",
)


@dataclass(frozen=True, slots=True)
class DistinctExamples:
    """The examples file a workload's rows repeat, authenticated, and its FP32 record."""

    reference: JsonObject
    record: TensorRecord

    @property
    def count(self) -> int:
        return self.record.shape[0]


def _load_descriptor(root: Path, workload: JsonObject) -> JsonObject | None:
    manifest = workload.get("scenario_manifest")
    if manifest is None:
        return None
    return parse_json_bytes(
        authenticated_reference(root, require_object(manifest, "scenario manifest")),
        "workload descriptor",
    )


def _declared_from_descriptor(
    root: Path, workload: JsonObject, descriptor: JsonObject
) -> DistinctExamples | None:
    value = descriptor.get(DESCRIPTOR_FIELD)
    if value is None:
        return None
    member = require_object(value, "distinct examples")
    if (member.get("count"), member.get("row_rule")) != (DISTINCT_EXAMPLE_COUNT, ROW_RULE):
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "the distinct-example rule differs")
    reference = require_object(member["input"], "examples file")
    model = require_object(workload["model_configuration"], "model configuration")
    width = require_integer(model["input_width"], 1, _MAXIMUM_BATCH, "input width")
    records = stored_tensor_records(authenticated_reference(root, reference))
    if len(records) != 1 or (records[0].dtype, records[0].shape) != (
        TensorDType.FP32,
        (DISTINCT_EXAMPLE_COUNT, width),
    ):
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "the examples file is not one FP32 table")
    return DistinctExamples(reference=reference, record=records[0])


def distinct_examples(root: Path, workload: JsonObject) -> DistinctExamples | None:
    """The examples a workload above batch 1 repeats; None for batch 1 or any other workload."""
    configuration = require_object(workload["workload_configuration"], "workload configuration")
    if configuration.get("batch_size") == 1:
        return None
    descriptor = _load_descriptor(root, workload)
    return None if descriptor is None else _declared_from_descriptor(root, workload, descriptor)


def network_examples_digest(root: Path, workload: JsonObject) -> JsonObject | None:
    """Authenticated 251-example input digest for a workload's smoke-line identity."""
    descriptor = _load_descriptor(root, workload)
    if descriptor is None:
        return None
    declared = _declared_from_descriptor(root, workload, descriptor)
    if declared is not None:
        return file_digest(declared.reference)
    # Check-only lookup stays lazy so forward-answer generation imports only producer modules.
    profile_module = importlib.import_module(".workload_profile", __package__)
    return cast(JsonObject | None, profile_module.diagnostic_examples_digest(workload, descriptor))


def _missing_network_identity_fields(identity: JsonObject) -> tuple[str, ...]:
    return tuple(field for field in _NETWORK_IDENTITY_FIELDS if identity.get(field) is None)


def network_examples_identity(
    identity: JsonObject,
    *,
    examples: JsonObject,
    example_count: int = DISTINCT_EXAMPLE_COUNT,
) -> JsonObject:
    """Build the bound distinct-example answer identity from network and provenance fields."""
    missing = _missing_network_identity_fields(identity)
    if missing:
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER", f"incomplete examples identity: missing {', '.join(missing)}"
        )
    return {
        "schema": EXAMPLES_SCHEMA,
        **{field: identity[field] for field in _NETWORK_IDENTITY_FIELDS},
        "examples": file_digest(examples),
        "example_count": example_count,
    }


def _load_network_examples_answer(
    root: Path, identity: JsonObject, *, examples: JsonObject
) -> ReferenceAnswer | None:
    """Load the exact bound distinct-example reference answer for a forward identity."""
    if _missing_network_identity_fields(identity):
        return None
    expected = network_examples_identity(identity, examples=examples)
    answer = load_reference_answer(root, expected)
    if answer is None:
        return None
    if answer.output.shape[0] != DISTINCT_EXAMPLE_COUNT:
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "stored examples answer row count differs")
    return answer


def network_reference_median(
    root: Path, identity: JsonObject, *, examples: JsonObject
) -> float | None:
    """Median |reference| from the exact bound distinct-example reference answer."""
    answer = _load_network_examples_answer(root, identity, examples=examples)
    if answer is None:
        return None
    metrics = importlib.import_module(".reference.metrics", __package__)
    return cast(float, metrics.median_reference_magnitude(answer.output))


def require_repeated_input(examples: DistinctExamples, batch_size: int, data: JsonValue) -> None:
    """Prove by checksum that an input's row r is example r mod the example count."""
    expected = encode_tensorpack((repeated_rows(examples.record, batch_size),))
    if file_digest(data) != {"byte_count": len(expected), "sha256": sha256_bytes(expected)}:
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER", "the batch input is not the repeated distinct examples"
        )


def examples_identity(
    root: Path,
    workload: JsonObject,
    execution: JsonObject,
    examples: DistinctExamples,
    weights: JsonValue,
) -> JsonObject:
    """The batch answer's identity, naming the examples file in place of a batch and an input."""
    base = answer_identity(root, workload, execution, examples.reference, weights)
    return network_examples_identity(
        base, examples=examples.reference, example_count=examples.count
    )


def resolve_plan_weights(
    root: Path,
    workload: JsonObject,
    weights_directory: Path,
    *,
    selected: str | None = None,
    cross_check: bool = False,
) -> tuple[JsonObject, CachedWeights | None]:
    """Return cached weights or synthesize seeded weights under the pinned profile when absent."""
    matches = matching_weights(weights_directory, workload, selected)
    if len(matches) == 1:
        return matches[0], None
    if len(matches) > 1 or selected is not None:
        return cached_weights(weights_directory, workload, selected), None
    profile = reference_profile(root)
    attestation = _admitted_profile({"reference_profile": profile})
    model = model_from_configuration(workload["model_configuration"])
    started = time.perf_counter_ns()
    parameters, encoded = _synthesized_payload(root, workload, model)
    elapsed = time.perf_counter_ns() - started
    digest = cache_synthesized_weights(weights_directory, workload, encoded)
    return digest, CachedWeights(
        model=model,
        parameters=parameters,
        digest={**digest, "basis": "canonical PRNG-001 initialization cached by checksum"},
        elapsed_ns=elapsed,
        attestation=attestation,
        cross_check=matched_cross_check(len(encoded), sha256_bytes(encoded), elapsed)
        if cross_check
        else None,
        producer=SYNTHESIZED_WEIGHTS_PRODUCER,
    )


def compute_plan_answers(
    root: Path,
    plan_path: Path,
    weights_directory: Path,
    *,
    selected: str | None = None,
    cross_check: bool = False,
) -> JsonObject:
    """A plan's answers: per cycle input at batch 1, per distinct example above batch 1."""
    workload, execution = plan_workload(root, plan_path)
    resolved = resolve_plan_weights(
        root,
        workload,
        weights_directory,
        selected=selected,
        cross_check=cross_check,
    )
    examples = distinct_examples(root, workload)
    if examples is None:
        return compute_answers_for_weights(
            root,
            (workload, execution),
            weights_directory,
            resolved_weights=resolved,
            cross_check=cross_check,
        )
    batch = workload_configuration(workload).batch_size
    for data in cycle_inputs(workload):
        require_repeated_input(examples, batch, data)
    digest, synthesized = resolved
    identity = examples_identity(root, workload, execution, examples, digest)
    weights: CachedWeights | None = None
    existing = load_reference_answer(root, identity)
    if existing is None:
        weights = (
            synthesized
            if synthesized is not None
            else load_weights(root, workload, identity, (weights_directory, cross_check))
        )
        store_answer(root, identity, _example_answers(workload, identity, examples, weights))
        answer = load_reference_answer(root, identity)
        if answer is None:
            raise BenchmarkError("BENCH_REFERENCE_ANSWER", "the written answer is unreadable")
    else:
        require_reusable_cross_check(
            str(existing.reference["path"]), existing.document, identity, cross_check=cross_check
        )
        answer = existing
    return {
        "kind": "reference_answers",
        "weights": digest,
        "answers": [
            {
                "answer": answer.reference,
                "existing": weights is None,
                "example_count": examples.count,
                "row_rule": ROW_RULE,
            }
        ],
        "weights_load_elapsed_ns": None if weights is None else weights.elapsed_ns,
        "initialization_cross_check": envelope_cross_check(
            answer.document if weights is None else None,
            cross_check=cross_check,
            fresh=None if weights is None else weights.cross_check,
        ),
    }


_EXPECTED_COORDINATOR_ARGUMENT_COUNT: Final[int] = 2
_NUMERICS_PINNED_CONTROLS: Final[dict[str, str]] = {
    "OPENBLAS_NUM_THREADS": "1",
    "OPENBLAS_CORETYPE": "Haswell",
    "OPENBLAS_L2_SIZE": "2048",
    "NPY_DISABLE_CPU_FEATURES": "X86_V4",
}


def _worker_forward_slice(
    model: ModelConfiguration,
    parameters: Mapping[str, FloatTensor],
    sub_table: FloatTensor,
    request: ForwardEvaluationRequest,
) -> list[FloatTensor]:
    for key, value in _NUMERICS_PINNED_CONTROLS.items():
        if os.environ.get(key) != value:
            msg = f"worker {key}={os.environ.get(key)!r} differs from pinned {value!r}"
            raise BenchmarkError("BENCH_REFERENCE_PROFILE", msg)
    single = WorkloadConfiguration(batch_size=1, loss_identity=None)
    return [
        evaluate_forward(
            model, single, parameters, sub_table[sample_index : sample_index + 1], request
        ).output
        for sample_index in range(sub_table.shape[0])
    ]


def _worker_forward_from_directory(
    model: ModelConfiguration,
    parameters_directory: Path,
    sub_table: FloatTensor,
    request: ForwardEvaluationRequest,
) -> list[FloatTensor]:
    parameters = {
        entry.stem: cast(FloatTensor, np.load(entry, allow_pickle=False))
        for entry in parameters_directory.iterdir()
        if entry.name.endswith(".npy")
    }
    return _worker_forward_slice(model, parameters, sub_table, request)


def _run_coordinator_child(workdir: Path) -> None:
    with (workdir / "input.json").open("rb") as input_file:
        data = json.loads(input_file.read().decode("utf-8"))
    config_object = data["model"]
    model = ModelConfiguration(
        input_width=int(config_object["input_width"]),
        model_width=int(config_object["model_width"]),
        intermediate_width=int(config_object["intermediate_width"]),
        block_count=int(config_object["block_count"]),
        output_width=int(config_object["output_width"]),
        output_bias=bool(config_object["output_bias"]),
        rms_epsilon=float(config_object["rms_epsilon"]),
    )
    request_object = data["request"]
    numeric_mode = require_numeric_mode(request_object["numeric_mode"])
    request = ForwardEvaluationRequest(
        batch_identity=str(request_object["batch_identity"]),
        configuration_sha256=str(request_object["configuration_sha256"]),
        numeric_request=ForwardNumericRequest(
            numeric_mode=numeric_mode,
            capture_numeric_trace=bool(request_object["capture_numeric_trace"]),
        ),
        retain_activation_cache=bool(request_object["retain_activation_cache"]),
    )
    worker_count = int(data["worker_count"])
    table = cast(FloatTensor, np.load(workdir / "table.npy", allow_pickle=False))
    parameters_directory = workdir / "parameters"

    count = table.shape[0]
    step = (count + worker_count - 1) // worker_count
    slices = [
        table[slice_offset : min(slice_offset + step, count)]
        for slice_offset in range(0, count, step)
    ]
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(len(slices))
    try:
        results = pool.starmap(
            _worker_forward_from_directory,
            [(model, parameters_directory, sub_table, request) for sub_table in slices],
        )
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()
    outputs: list[FloatTensor] = [item for sublist in results for item in sublist]
    if len(outputs) != count:
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "parallel answer assembly count differs")
    concatenated = cast(FloatTensor, np.concatenate(outputs))
    np.save(workdir / "output.npy", concatenated, allow_pickle=False)


def _save_coordinator_inputs(
    workdir: Path,
    payload: JsonObject,
    table: FloatTensor,
    parameters: Mapping[str, FloatTensor],
) -> None:
    with (workdir / "input.json").open("w", encoding="utf-8") as input_file:
        json.dump(payload, input_file)
    np.save(workdir / "table.npy", table, allow_pickle=False)
    parameters_directory = workdir / "parameters"
    parameters_directory.mkdir()
    for name, tensor in parameters.items():
        np.save(parameters_directory / f"{name}.npy", tensor, allow_pickle=False)


def _parallel_example_forwards(
    model: ModelConfiguration,
    parameters: Mapping[str, FloatTensor],
    table: FloatTensor,
    request: ForwardEvaluationRequest,
    *,
    max_workers: int | None = None,
) -> list[FloatTensor]:
    count = table.shape[0]
    single = WorkloadConfiguration(batch_size=1, loss_identity=None)
    worker_count = _select_worker_count(count, max_workers=max_workers)
    if worker_count <= 1:
        return [
            evaluate_forward(
                model, single, parameters, table[sample_index : sample_index + 1], request
            ).output
            for sample_index in range(count)
        ]
    with tempfile.TemporaryDirectory() as temporary_directory_name:
        workdir = Path(temporary_directory_name)
        input_payload: JsonObject = {
            "model": {
                "input_width": model.input_width,
                "model_width": model.model_width,
                "intermediate_width": model.intermediate_width,
                "block_count": model.block_count,
                "output_width": model.output_width,
                "output_bias": model.output_bias,
                "rms_epsilon": model.rms_epsilon,
            },
            "request": {
                "batch_identity": request.batch_identity,
                "configuration_sha256": request.configuration_sha256,
                "numeric_mode": request.numeric_request.numeric_mode,
                "capture_numeric_trace": request.numeric_request.capture_numeric_trace,
                "retain_activation_cache": request.retain_activation_cache,
            },
            "worker_count": worker_count,
        }
        _save_coordinator_inputs(workdir, input_payload, table, parameters)
        sub_environment = {**os.environ, **_NUMERICS_PINNED_CONTROLS}
        existing_pythonpath = os.environ.get("PYTHONPATH", "")
        test_harness_src = str(Path(__file__).resolve().parents[2])
        if test_harness_src not in existing_pythonpath.split(os.pathsep):
            sub_environment["PYTHONPATH"] = (
                f"{test_harness_src}:{existing_pythonpath}"
                if existing_pythonpath
                else test_harness_src
            )
        target_module = "kamerton_benchmark.forward_session.reference_examples"
        completed = subprocess.run(
            [sys.executable, "-m", target_module, str(workdir)],
            env=sub_environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            error_message = completed.stderr.strip() or f"child exit code {completed.returncode}"
            code = (
                "BENCH_REFERENCE_PROFILE"
                if "BENCH_REFERENCE_PROFILE" in error_message
                else "BENCH_REFERENCE_ANSWER"
            )
            raise BenchmarkError(code, f"parallel coordinator failed: {error_message}")
        output_file_path = workdir / "output.npy"
        if not output_file_path.exists():
            raise BenchmarkError(
                "BENCH_REFERENCE_ANSWER", "parallel coordinator produced no output"
            )
        concatenated = cast(FloatTensor, np.load(output_file_path, allow_pickle=False))
        if concatenated.shape[0] != count:
            raise BenchmarkError("BENCH_REFERENCE_ANSWER", "parallel answer assembly count differs")
        return [concatenated[sample_index : sample_index + 1] for sample_index in range(count)]


def _example_answers(
    workload: JsonObject, identity: JsonObject, examples: DistinctExamples, weights: CachedWeights
) -> ComputedAnswer:
    """One batch-1 canonical forward per example; the outputs stored in example order."""
    del workload
    model = weights.model
    mode = require_numeric_mode(identity["numeric_mode"])
    table = cast(
        FloatTensor,
        np.frombuffer(examples.record.payload, dtype="<f4").reshape(examples.record.shape),
    )
    request = ForwardEvaluationRequest(
        "reference_answer", model_sha256(model), ForwardNumericRequest(mode, False), False
    )
    started = time.perf_counter_ns()
    outputs = _parallel_example_forwards(model, weights.parameters, table, request)
    forwarded = time.perf_counter_ns()
    return computed_answer(
        (identity, weights),
        encode_tensorpack((stored_output(cast(FloatTensor, np.concatenate(outputs)), mode),)),
        None,
        AnswerFacts(
            forward_producer=FORWARD_PRODUCER,
            forward_ns=forwarded - started,
            asset_ns=None,
            projected_asset_bytes=examples.count * projected_asset_bytes(model, 1),
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) != _EXPECTED_COORDINATOR_ARGUMENT_COUNT:
        sys.stderr.write(
            "Usage: python -m kamerton_benchmark.forward_session.reference_examples <workdir>\n"
        )
        sys.exit(2)
    _run_coordinator_child(Path(sys.argv[1]))
