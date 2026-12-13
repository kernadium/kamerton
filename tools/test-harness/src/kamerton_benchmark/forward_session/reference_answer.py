"""The canonical reference's forward answer for a prepared forward-session plan, computed once.

A prepared plan binds the network, its PRNG-001 seed and the inputs its forwards read. The
reference reads the same initial weights file the engines read, from the local weights cache by
checksum, runs its forward entry point on each input in the run's store type, and derives the
forward-phase TOL-001 asset from its own numeric trace. For ad-hoc local answers, its own
initialization from the seed is an optional cross-check (conformance tests already pin
initialization); committed answers under benchmarks/reference-answers/ require a matched
cross-check bound to the weights digest. The answer is
stored once under build/benchmark/reference-answers/, in a folder named by everything it read,
including the weights digest and the reference's own source digest, so a changed reference or
other weights never reuse it. Binary files are named by their own SHA-256; answer.json is
written last and marks completion.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Final, cast

import numpy as np
from kamerton_canonical.configuration import (
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
    decode_initialization_input,
    model_sha256,
)
from kamerton_canonical.data_type import FloatTensor, NumericMode, require_numeric_mode
from kamerton_canonical.data_type.bfloat16 import bfloat16_bits_from_float64
from kamerton_canonical.diagnostics.tolerance_asset_codec import (
    decode_tolerance_asset,
    encode_tolerance_asset,
)
from kamerton_canonical.diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from kamerton_canonical.engine import (
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    evaluate_forward,
    initialize_parameters,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.artifact_records import (
    parameter_records,
    parameters_from_records,
    stored_tensor_records,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_asset import (
    derive_graph_phase_tolerance_asset,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
    encode_tensorpack,
    read_tensorpack_stream,
)

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..measurement.measurement_inference_inputs import inference_cycle_steps
from ..runtime.route_inputs import authenticated_reference
from ..storage.artifacts import file_record
from ..storage.completion_bytes import fp32_parameter_extent
from .reference.answer_files import (
    envelope_cross_check,
    find_answers_for_other_weights,
    matched_cross_check,
    require_reusable_cross_check,
    write_answer_folder,
)
from .reference.asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
    decode_asset_refusal,
    encode_asset_refusal,
    is_bf16_nondiscriminating_args,
)
from .reference.source import reference_source
from .reference_weights import cached_weights, file_digest, open_cached_weights

ANSWER_SCHEMA = "kamerton.reference-forward-answer/v1"
ANSWER_DIRECTORY = Path("build/benchmark/reference-answers")
COMMITTED_ANSWER_DIRECTORY = Path("benchmarks/reference-answers")
ANSWER_FILE = "answer.json"
NUMERICS_DECISION = Path("spec/decisions/NUMERICS-001.json")
OUTPUT_NAME = "output"
TOLERANCE_PHASE: Final = "canonical_forward_v1"
# The output projection's store site is the TOL-001 comparison id of the forward output.
OUTPUT_COMPARISON_ID = "output_projection"
# contract: a folder name keeps 128 bits of the input identity digest.
_KEY_CHARACTERS = 32
# contract: one answer's forward asset is kept under 256 MiB; by the estimate below that traces
# network 2 up to batch 17 and network 1 up to batch 103, and larger batches keep no asset.
_MAXIMUM_ASSET_BYTES = 256 << 20
# measured_for_named_target: the asset's marginal canonical-JSON size per stored graph value,
# from traced 32- and 64-wide two-block networks on this machine (161,171 - 113,026 bytes over
# 1,313 - 673 values); a larger figure stops tracing at smaller batches.
_ASSET_BYTES_PER_VALUE = 75
_MAXIMUM_DIMENSION = (1 << 31) - 1


@dataclass(frozen=True, slots=True)
class ReferenceAnswer:
    """One authenticated stored answer: its record, output and forward tolerance asset."""

    reference: JsonObject
    document: JsonObject
    output: TensorRecord
    asset: GraphPhaseToleranceAsset | None
    asset_refusal_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ComputedAnswer:
    document: JsonObject
    files: dict[str, bytes]


@dataclass(frozen=True, slots=True)
class CachedWeights:
    """The initial weights, decoded once per plan, how they were checked and who produced them."""

    model: ModelConfiguration
    parameters: Mapping[str, FloatTensor]
    digest: JsonObject
    elapsed_ns: int
    attestation: bytes
    cross_check: JsonObject | None
    producer: str = "engine initial_parameters from the local weights cache"


def cycle_inputs(workload: JsonObject) -> list[JsonObject]:
    """The distinct inputs the session cycles through, in the order the requests name them."""
    return [
        require_object(require_object(step, "cyclic step")["input"], "cyclic input")
        for step in inference_cycle_steps(workload)
    ]


def execution_numeric_mode(execution: JsonObject) -> NumericMode:
    """Validated numeric store mode shared by execution declarations and answer identities."""
    mode = require_numeric_mode(execution["storage_dtype"])
    if execution.get("compute_dtype") != mode:
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "compute and storage types differ")
    return mode


def answer_identity(
    root: Path, workload: JsonObject, execution: JsonObject, data: JsonObject, weights: JsonValue
) -> JsonObject:
    """Everything one reference forward reads: network, batch, stores, weights, input, profile.

    The numeric mode is the run's store type (BF16 stores give float64 arithmetic between exact
    BF16 roundings); the profile is the pinned NUMERICS-001 generation profile and the source is
    the imported reference's own digest, so an answer made under another profile, store type,
    weights file or reference source is never reused.
    """
    configuration = require_object(workload["workload_configuration"], "workload configuration")
    mode = execution_numeric_mode(execution)
    return {
        "schema": ANSWER_SCHEMA,
        "model_configuration": require_object(workload["model_configuration"], "model"),
        "batch_size": _dimension(configuration, "batch_size"),
        "numeric_mode": mode,
        "initialization_input": file_digest(workload["initialization_input"]),
        "weights": file_digest(weights),
        "input": file_digest(data),
        "reference_profile": reference_profile(root),
        "reference_source": reference_source(),
    }


def reference_profile(root: Path) -> JsonObject:
    """The canonical generation profile: its identifier and the pinned runtime controls."""
    numerics_id = str(_suite_authority().CANONICAL_NUMERICS_ID)
    decision = load_json(root / NUMERICS_DECISION, "NUMERICS-001 decision")
    normative = require_object(decision["normative_value"], "normative value")
    pinned = require_object(normative["pinned_generation_profile"], "pinned generation profile")
    if pinned.get("profile_id") != numerics_id:
        raise BenchmarkError("BENCH_REFERENCE_PROFILE", "the pinned profile differs from the code")
    return {
        "canonical_numerics_id": numerics_id,
        "controls": require_object(pinned["controls"], "pinned controls"),
    }


def _admitted_profile(identity: JsonObject) -> bytes:
    """The existing generation attestation of this process; refused under any other profile."""
    authority = _suite_authority()
    try:
        artifact = authority.capture_runtime_attestation()
    except CanonicalReferenceError as error:
        raise BenchmarkError(
            "BENCH_REFERENCE_PROFILE",
            "run reference answers under the canonical_reference gate environment "
            "(spec/quality-gates.json): " + str(error),
        ) from error
    controls = require_object(identity["reference_profile"], "profile")["controls"]
    if parse_json_bytes(artifact.requested_environment_payload, "requested profile") != controls:
        raise BenchmarkError("BENCH_REFERENCE_PROFILE", "attested controls differ from the pin")
    return cast(bytes, authority.encode_runtime_attestation(artifact))


def _suite_authority() -> ModuleType:
    """The canonical suite authority, imported only where an answer is named or computed.

    It imports the canonical witnesses package (canonical-reference/), which harness processes
    need not have on their path: importing the CLI, a run or a check of any other result never
    loads it.
    """
    return importlib.import_module("kamerton_canonical.runner.suite.suite_authority")


def answer_folder(identity: JsonObject) -> Path:
    return ANSWER_DIRECTORY / sha256_bytes(canonical_json_bytes(identity))[:_KEY_CHARACTERS]


def compute_reference_answers(
    root: Path,
    plan_path: Path,
    weights_directory: Path,
    *,
    selected: str | None = None,
    cross_check: bool = False,
) -> JsonObject:
    """Store one answer per distinct cycle input once; answers already stored are reused.

    The weights come from the cached engine-produced file for the plan's network and seed, read
    once for all of the plan's missing inputs.
    """
    workload, execution = plan_workload(root, plan_path)
    digest = cached_weights(weights_directory, workload, selected)
    return compute_answers_for_weights(
        root,
        (workload, execution),
        weights_directory,
        resolved_weights=(digest, None),
        cross_check=cross_check,
    )


def compute_answers_for_weights(
    root: Path,
    plan_inputs: tuple[JsonObject, JsonObject],
    weights_directory: Path,
    *,
    resolved_weights: tuple[JsonObject, CachedWeights | None],
    cross_check: bool = False,
) -> JsonObject:
    """Store one answer per distinct cycle input using pre-resolved cached or seeded weights."""
    workload, execution = plan_inputs
    digest, synthesized = resolved_weights
    rows: list[JsonValue] = []
    weights: CachedWeights | None = None
    reused_document: JsonObject | None = None
    for data in cycle_inputs(workload):
        identity = answer_identity(root, workload, execution, data, digest)
        answer = load_reference_answer(root, identity)
        if answer is None:
            if weights is None:
                weights = (
                    synthesized
                    if synthesized is not None
                    else load_weights(root, workload, identity, (weights_directory, cross_check))
                )
            store_answer(root, identity, _forward_answer(root, workload, identity, weights))
            answer = load_reference_answer(root, identity)
            if answer is None:
                raise BenchmarkError("BENCH_REFERENCE_ANSWER", "the written answer is unreadable")
            rows.append({"answer": answer.reference, "existing": False, **_elapsed(answer)})
        else:
            require_reusable_cross_check(
                str(answer.reference["path"]), answer.document, identity, cross_check=cross_check
            )
            reused_document = answer.document
            rows.append({"answer": answer.reference, "existing": True})
    return {
        "kind": "reference_answers",
        "weights": digest,
        "answers": rows,
        "weights_load_elapsed_ns": None if weights is None else weights.elapsed_ns,
        "initialization_cross_check": envelope_cross_check(
            reused_document,
            cross_check=cross_check,
            fresh=None if weights is None else weights.cross_check,
        ),
    }


def plan_workload(root: Path, plan_path: Path) -> tuple[JsonObject, JsonObject]:
    """The prepared plan's authenticated workload and its requested execution."""
    plan = load_json(root / plan_path, "prepared plan")
    cell = require_object(require_array(plan["cells"], "plan cells")[0], "plan cell")
    profile = require_object(cell["training_profile"], "workload reference")
    workload = parse_json_bytes(authenticated_reference(root, profile), "workload")
    return workload, require_object(cell["requested_execution"], "requested execution")


def _elapsed(answer: ReferenceAnswer) -> JsonObject:
    return {"elapsed_ns": answer.document["elapsed_ns"]}


def store_answer(root: Path, identity: JsonObject, computed: ComputedAnswer) -> None:
    write_answer_folder(
        root, answer_folder(identity), ANSWER_FILE, computed.document, computed.files
    )


def model_from_configuration(raw_model: JsonValue) -> ModelConfiguration:
    """Validate and decode a ModelConfiguration from a JSON object."""
    model = require_object(raw_model, "model configuration")
    epsilon, bias = model["rms_epsilon"], model["output_bias"]
    if not isinstance(epsilon, float) or not isinstance(bias, bool):
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "model configuration types differ")
    return ModelConfiguration(
        input_width=_dimension(model, "input_width"),
        model_width=_dimension(model, "model_width"),
        intermediate_width=_dimension(model, "intermediate_width"),
        block_count=_dimension(model, "block_count"),
        output_width=_dimension(model, "output_width"),
        output_bias=bias,
        rms_epsilon=epsilon,
    )


def _dimension(document: JsonObject, name: str) -> int:
    return require_integer(document[name], 1, _MAXIMUM_DIMENSION, name)


def workload_configuration(workload: JsonObject) -> WorkloadConfiguration:
    configuration = require_object(workload["workload_configuration"], "workload")
    return WorkloadConfiguration(
        batch_size=_dimension(configuration, "batch_size"),
        loss_identity=cast("LossIdentity | None", configuration["loss_identity"]),
    )


def load_weights(
    root: Path, workload: JsonObject, identity: JsonObject, source: tuple[Path, bool]
) -> CachedWeights:
    """The engines' initial weights file by checksum, under the admitted reference profile."""
    directory, cross_check = source
    attestation = _admitted_profile(identity)
    model = model_from_configuration(identity["model_configuration"])
    digest = require_object(identity["weights"], "weights digest")
    started = time.perf_counter_ns()
    parameters = parameters_from_records(model, cached_weight_records(directory, digest, model))
    elapsed = time.perf_counter_ns() - started
    return CachedWeights(
        model=model,
        parameters=parameters,
        digest={
            **digest,
            "basis": "engine-produced initial_parameters TensorPack read from the weights "
            "cache by checksum",
        },
        elapsed_ns=elapsed,
        attestation=attestation,
        cross_check=_cross_check(root, workload, model, digest) if cross_check else None,
    )


def weights_budget(model: ModelConfiguration) -> TensorPackResourceBudget:
    """The exact TensorPack extent of the network's FP32 parameter inventory (TENSORPACK-001).

    The engines' initial weights hold one FP32 record per canonical parameter, so the file's size,
    record count and payload bytes follow from the model alone: 33,896,832 bytes for network 1
    and 302,152,064 for network 2. Both exceed the canonical 16 MiB whole-bytes adapter, which
    stays unchanged; the weights are streamed under this budget instead.
    """
    file_bytes, tensors, payload_bytes = fp32_parameter_extent(model)
    return TensorPackResourceBudget(
        maximum_file_byte_count=file_bytes,
        maximum_tensor_count=tensors,
        maximum_total_payload_byte_count=payload_bytes,
    )


def cached_weight_records(
    directory: Path, digest: JsonObject, model: ModelConfiguration
) -> tuple[TensorRecord, ...]:
    """The cached weights decoded by the streaming reader, refused unless they fit the network.

    A recorded size other than the inventory's exact extent is refused before any byte is read;
    the reader then authenticates the size, every payload CRC and the complete-file SHA-256.
    """
    budget = weights_budget(model)
    count = int(str(digest["byte_count"]))
    if count != budget.maximum_file_byte_count:
        raise BenchmarkError(
            "BENCH_REFERENCE_WEIGHTS",
            f"the cached weights hold {count} bytes; this network's parameter inventory is "
            f"{budget.maximum_file_byte_count} bytes",
        )
    with open_cached_weights(directory, digest) as stream:
        try:
            return read_tensorpack_stream(
                stream,
                expected_file_byte_count=count,
                expected_sha256=str(digest["sha256"]),
                resource_budget=budget,
            )
        except ValueError as error:
            raise BenchmarkError(
                "BENCH_REFERENCE_WEIGHTS", f"cached weights bytes differ: {error}"
            ) from error


def _synthesized_payload(
    root: Path, workload: JsonObject, model: ModelConfiguration
) -> tuple[Mapping[str, FloatTensor], bytes]:
    payload = authenticated_reference(root, require_object(workload["initialization_input"], ""))
    parameters = initialize_parameters(
        model,
        decode_initialization_input(
            payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
        ),
    )
    return parameters, encode_tensor_records(
        parameter_records(model, parameters), weights_budget(model)
    )


def _cross_check(
    root: Path, workload: JsonObject, model: ModelConfiguration, digest: JsonObject
) -> JsonObject:
    """Require the reference's own PRNG-001 initialization to match the cached weights bytes."""
    started = time.perf_counter_ns()
    _, encoded = _synthesized_payload(root, workload, model)
    encoded_bytes, encoded_sha = len(encoded), sha256_bytes(encoded)
    if (encoded_bytes, encoded_sha) != (digest["byte_count"], digest["sha256"]):
        raise BenchmarkError(
            "BENCH_REFERENCE_WEIGHTS", "the reference's own initialization differs from the cache"
        )
    return matched_cross_check(encoded_bytes, encoded_sha, time.perf_counter_ns() - started)


def _forward_answer(
    root: Path, workload: JsonObject, identity: JsonObject, weights: CachedWeights
) -> ComputedAnswer:
    """Run the canonical forward on one input and, when it fits, derive its TOL-001 asset."""
    model, batch = weights.model, workload_configuration(workload)
    mode = require_numeric_mode(identity["numeric_mode"])
    reference = next(
        data for data in cycle_inputs(workload) if file_digest(data) == identity["input"]
    )
    projected = projected_asset_bytes(model, batch.batch_size)
    traced = projected <= _MAXIMUM_ASSET_BYTES
    started = time.perf_counter_ns()
    evaluation = evaluate_forward(
        model,
        batch,
        weights.parameters,
        input_tensor(
            authenticated_reference(root, reference), (batch.batch_size, model.input_width)
        ),
        ForwardEvaluationRequest(
            "reference_answer", model_sha256(model), ForwardNumericRequest(mode, traced), False
        ),
    )
    forwarded = time.perf_counter_ns()
    asset_payload: bytes | None = None
    asset_refusal_reason: str | None = None
    if evaluation.numeric_trace is not None:
        try:
            asset_payload = encode_tolerance_asset(
                derive_graph_phase_tolerance_asset(
                    model, batch, TOLERANCE_PHASE, mode, evaluation.numeric_trace
                )
            )
        except CanonicalReferenceError as error:
            if not is_bf16_nondiscriminating_args(error.args):
                raise
            asset_refusal_reason = BF16_NONDISCRIMINATING_REASON
    finished = time.perf_counter_ns()
    return computed_answer(
        (identity, weights),
        encode_tensorpack((stored_output(evaluation.output, mode),)),
        asset_payload,
        AnswerFacts(
            forward_producer="kamerton_canonical.engine.evaluate_forward",
            forward_ns=forwarded - started,
            asset_ns=None if asset_payload is None else finished - forwarded,
            projected_asset_bytes=projected,
            asset_refusal_reason=asset_refusal_reason,
        ),
    )


@dataclass(frozen=True, slots=True)
class AnswerFacts:
    """How an answer's output was produced: its forward producer, times and projected asset."""

    forward_producer: str
    forward_ns: int
    asset_ns: int | None
    projected_asset_bytes: int
    asset_refusal_reason: str | None = None


def computed_answer(
    inputs: tuple[JsonObject, CachedWeights],
    output_payload: bytes,
    asset_payload: bytes | None,
    facts: AnswerFacts,
) -> ComputedAnswer:
    """The answer document and its files, each binary named by its own SHA-256."""
    identity, weights = inputs
    output, attestation = (
        named_file(output_payload, ".tpk"),
        named_file(weights.attestation, ".json"),
    )
    files = {str(output["path"]): output_payload, str(attestation["path"]): weights.attestation}
    asset: JsonObject | None = None
    if asset_payload is not None:
        asset = {**named_file(asset_payload, ".json"), "phase": TOLERANCE_PHASE}
        files[str(asset["path"])] = asset_payload
    return ComputedAnswer(
        document={
            "schema": ANSWER_SCHEMA,
            "identity": identity,
            "parameters": weights.digest,
            "output": output,
            "tolerance_asset": None
            if asset is None
            else {**asset, "comparison_id": OUTPUT_COMPARISON_ID},
            "tolerance_asset_refusal": encode_asset_refusal(
                facts.asset_refusal_reason,
                has_asset=asset is not None,
                phase=TOLERANCE_PHASE,
                comparison_id=OUTPUT_COMPARISON_ID,
            ),
            "tolerance_asset_projected_bytes": facts.projected_asset_bytes,
            "reference_source": reference_source(),
            "runtime_attestation": attestation,
            "initialization_cross_check": weights.cross_check,
            "producers": {
                "weights": weights.producer,
                "forward": facts.forward_producer,
                "tolerance": "kamerton_canonical.runner.tolerance_evidence.tolerance_asset."
                "derive_graph_phase_tolerance_asset",
            },
            "elapsed_ns": {
                "weights_load": weights.elapsed_ns,
                "forward": facts.forward_ns,
                "tolerance_asset": facts.asset_ns,
            },
        },
        files=files,
    )


def projected_asset_bytes(model: ModelConfiguration, batch_size: int) -> int:
    """Upper estimate of one answer's forward TOL-001 asset, before tracing the forward.

    Each example stores its input, the input projection, the final normalization and the output,
    and per block three model-width stores and three intermediate-width stores, with two
    elementary sigmoid values per intermediate element; the asset spends about 75 bytes of
    canonical JSON on each.
    """
    per_example = (
        model.input_width
        + 2 * model.model_width
        + model.output_width
        + model.block_count * (3 * model.model_width + 5 * model.intermediate_width)
    )
    return per_example * batch_size * _ASSET_BYTES_PER_VALUE


def named_file(payload: bytes, suffix: str) -> JsonObject:
    digest = sha256_bytes(payload)
    return {"path": digest + suffix, "byte_count": len(payload), "sha256": digest}


def input_tensor(payload: bytes, shape: tuple[int, int]) -> FloatTensor:
    """The plan's one FP32 input record, exactly as the engine receives it."""
    records = stored_tensor_records(payload)
    if len(records) != 1 or (records[0].dtype, records[0].shape) != (TensorDType.FP32, shape):
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "the forward input is not one FP32 batch")
    return cast(FloatTensor, np.frombuffer(records[0].payload, dtype="<f4").reshape(shape))


def output_tensor_dtype(mode: NumericMode) -> TensorDType:
    """TensorPack dtype matching a forward answer's numeric store mode."""
    return TensorDType.BF16 if mode == "bf16" else TensorDType.FP32


def stored_output(output: FloatTensor, mode: NumericMode) -> TensorRecord:
    """The forward output as an engine stores it: FP32 words, or the exact BF16 store's words."""
    dtype = output_tensor_dtype(mode)
    if mode == "fp32":
        payload = output.astype("<f4", copy=False).tobytes(order="C")
        return TensorRecord(name=OUTPUT_NAME, dtype=dtype, shape=output.shape, payload=payload)
    codes = [bfloat16_bits_from_float64(float(value)) for value in output.reshape(-1)]
    words = np.asarray(codes, dtype="<u2")
    if not np.array_equal((words.astype("<u4") << 16).view("<f4"), output.reshape(-1)):
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "the canonical output is not a BF16 store")
    return TensorRecord(name=OUTPUT_NAME, dtype=dtype, shape=output.shape, payload=words.tobytes())


def answers_for_other_weights(root: Path, identity: JsonObject) -> list[JsonObject]:
    """Stored answers for the same network, input and reference, made from other weights."""
    directories = (root / COMMITTED_ANSWER_DIRECTORY, root / ANSWER_DIRECTORY)
    return find_answers_for_other_weights(root, directories, ANSWER_FILE, identity)


def validate_answer_payload(
    folder: Path, document: JsonObject
) -> tuple[TensorRecord, GraphPhaseToleranceAsset | None, str | None]:
    """Authenticate a stored answer's output tensor, tolerance asset, and refusal record."""
    output = stored_tensor_records(answer_file(folder, document["output"], None))
    asset = _stored_asset(folder, document["tolerance_asset"])
    refusal_reason = decode_asset_refusal(
        document,
        has_asset=asset is not None,
        phase=TOLERANCE_PHASE,
        comparison_id=OUTPUT_COMPARISON_ID,
    )
    if len(output) != 1 or output[0].name != OUTPUT_NAME:
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "stored answer content differs")
    return output[0], asset, refusal_reason


def load_reference_answer(root: Path, identity: JsonObject) -> ReferenceAnswer | None:
    """The complete stored answer for these inputs, authenticated; None when not computed."""
    build_folder = root / answer_folder(identity)
    folder = root / COMMITTED_ANSWER_DIRECTORY / build_folder.name
    folder = folder if (folder / ANSWER_FILE).exists() else build_folder
    if not (folder / ANSWER_FILE).exists():
        return None
    document = load_json(folder / ANSWER_FILE, "reference answer", canonical=True)
    if document.get("schema") != ANSWER_SCHEMA or document.get("identity") != identity:
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "stored answer identity differs")
    output, asset, refusal_reason = validate_answer_payload(folder, document)
    return ReferenceAnswer(
        file_record(root, folder / ANSWER_FILE), document, output, asset, refusal_reason
    )


def _stored_asset(folder: Path, value: JsonValue) -> GraphPhaseToleranceAsset | None:
    """The answer's forward asset; None when the batch was too large to trace."""
    if value is None:
        return None
    record = require_object(value, "tolerance asset")
    payload = answer_file(folder, record, _MAXIMUM_ASSET_BYTES)
    digest = require_string(record["sha256"], "asset digest")
    asset = decode_tolerance_asset(
        payload, expected_byte_count=len(payload), expected_sha256=digest
    )
    if asset.phase != TOLERANCE_PHASE:
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "stored answer asset phase differs")
    return asset


def answer_file(folder: Path, value: JsonValue, maximum: int | None) -> bytes:
    record = require_object(value, "answer file")
    name = require_string(record["path"], "answer file name")
    if name != f"{record['sha256']}{Path(name).suffix}" or "/" in name:
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "answer file is not named by its digest")
    payload = read_regular_file(folder / name, maximum_bytes=maximum)
    if len(payload) != record["byte_count"] or sha256_bytes(payload) != record["sha256"]:
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "answer file bytes differ")
    return payload
