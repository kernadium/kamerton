"""Prepared plans and published results for the reference-answer and reference-check tests.

Every tensor file is written by the canonical TensorPack encoder, every answer by the canonical
reference's own forward, and every engine output is the reference answer's own stored bytes or a
single stored word moved by one representable step. Report, request and response documents keep
only the fields the check reads, with the shapes the harness writes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
from kamerton_benchmark.forward_session.distinct_examples import (
    DESCRIPTOR_FIELD,
    DISTINCT_EXAMPLE_COUNT,
    ROW_RULE,
    repeated_rows,
)
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.reference.source import reference_source
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_FILE,
    ANSWER_SCHEMA,
    COMMITTED_ANSWER_DIRECTORY,
    OUTPUT_COMPARISON_ID,
    TOLERANCE_PHASE,
    answer_folder,
    answer_identity,
    named_file,
    stored_output,
)
from kamerton_benchmark.forward_session.reference_check import assess_result
from kamerton_benchmark.forward_session.reference_examples import (
    EXAMPLES_SCHEMA,
    network_examples_digest,
)
from kamerton_benchmark.forward_session.reference_weights import (
    WEIGHTS_DIRECTORY,
    cached_weights,
    keep_initial_weights,
)
from kamerton_benchmark.forward_session.workload_profile import (
    load_workload_profile,
    materialize_workload_profile,
)
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    sha256_bytes,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
    decode_initialization_input,
    initialization_input_bytes,
    model_sha256,
)
from kamerton_canonical.diagnostics.tolerance_asset_codec import encode_tolerance_asset
from kamerton_canonical.engine import (
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    evaluate_forward,
    initialize_parameters,
)
from kamerton_canonical.runner.artifacts.artifact_records import (
    parameter_records,
    stored_tensor_records,
)
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.tolerance_evidence.tolerance_asset import (
    derive_graph_phase_tolerance_asset,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

SOURCE_ROOT = Path(__file__).resolve().parents[5]
PLAN_FOLDER = Path("build/benchmark/plans/tiny-forward-session")
BATCH = 2
TINY_MODEL: JsonObject = {
    "input_width": 32,
    "model_width": 8,
    "intermediate_width": 16,
    "block_count": 2,
    "output_width": 2,
    "output_bias": False,
    "rms_epsilon": 9.999999974752427e-7,
}
EXECUTION: JsonObject = {"compute_dtype": "bf16", "storage_dtype": "bf16"}
# The registered 2a case: its stored answers name the seed, model, input and initial weights.
_STATUS = Path("spec/canonical-reference-status.json")
_ANSWERS = Path("docs/evidence/goldens/v1")
_NUMERICS = Path("spec/decisions/NUMERICS-001.json")


def reference(root: Path, path: Path, payload: bytes) -> JsonObject:
    """Write one plan file and return the reference the harness records for it."""
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_bytes(payload)
    return {"path": path.as_posix(), "byte_count": len(payload), "sha256": sha256_bytes(payload)}


def _tensor(name: str, shape: tuple[int, int], seed: int) -> bytes:
    values = np.random.default_rng(seed).standard_normal(shape).astype("<f4")
    record = TensorRecord(name=name, dtype=TensorDType.FP32, shape=shape, payload=values.tobytes())
    return encode_tensorpack((record,))


def _repository(root: Path) -> None:
    """A Git root holding the pinned generation profile the answers are bound to."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    reference(root, _NUMERICS, (SOURCE_ROOT / _NUMERICS).read_bytes())


def gate_environment() -> dict[str, str]:
    """This process's environment under the canonical_reference gate's own settings."""
    gates = load_json(SOURCE_ROOT / "spec/quality-gates.json", "quality gates")
    component = next(
        _object(row)
        for row in _list(gates["components"])
        if _object(row)["component_id"] == "canonical_reference"
    )
    command = [str(item) for item in _list(_list(_object(component["gates"])["test"])[0])]
    environment = dict(os.environ)
    arguments = iter(command[1:])
    for argument in arguments:
        if argument == "-u":
            environment.pop(next(arguments), None)
        elif "=" in argument:
            name, value = argument.split("=", 1)
            environment[name] = value
        else:
            break
    return environment


def run_answer_command(root: Path, plan: Path, *options: str) -> tuple[int, JsonObject]:
    """Run the answer command in a fresh process under the canonical reference profile."""
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_benchmark",
            "reference-answer",
            "--repository-root",
            str(root),
            "--plan",
            plan.as_posix(),
            "--json",
            *options,
        ],
        cwd=SOURCE_ROOT,
        env=gate_environment(),
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    return completed.returncode, _object(json.loads(completed.stdout or completed.stderr))


def compute_answers(root: Path, plan: Path, *options: str) -> JsonObject:
    status, envelope = run_answer_command(root, plan, *options)
    assert status == 0, envelope
    return _object(envelope["data"])


def initialized_weights(root: Path) -> bytes:
    """The canonical TensorPack of the plan's seeded weights, as an engine's init writes it."""
    data = workload(root)
    seed = _object(data["initialization_input"])
    payload = (root / str(seed["path"])).read_bytes()
    model = _model(_object(data["model_configuration"]))
    parameters = initialize_parameters(
        model,
        decode_initialization_input(
            payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
        ),
    )
    return encode_tensorpack(parameter_records(model, parameters))


def _model(model: JsonObject) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=int(str(model["input_width"])),
        model_width=int(str(model["model_width"])),
        intermediate_width=int(str(model["intermediate_width"])),
        block_count=int(str(model["block_count"])),
        output_width=int(str(model["output_width"])),
        output_bias=model["output_bias"] is True,
        rms_epsilon=float(str(model["rms_epsilon"])),
    )


def prepare_weights(root: Path, store: FileStore, payload: bytes) -> Path:
    """A timed session's preparation folder holding these engine initial weights."""
    bundle = store.root / "work" / f"prepared-{sha256_bytes(payload)[:12]}"
    outputs = bundle / "preparation/outputs"
    _parent(outputs / "initial_parameters").write_bytes(payload)
    shutil.copyfile(root / PLAN_FOLDER / "workload.json", bundle / "profile.json")
    reference: JsonObject = {
        "name": "initial_parameters",
        "path": "outputs/initial_parameters",
        "byte_count": str(len(payload)),
        "sha256": sha256_bytes(payload),
    }
    _write(outputs / "report.json", {"outputs": [reference]})
    return bundle


def cache_weights(root: Path, payload: bytes) -> JsonObject:
    """Fill the weights cache through the run's own step, as a timed session does."""
    store = FileStore(root / "build/benchmark")
    bundle = prepare_weights(root, store, payload)
    keep_initial_weights(store, bundle, {"report_kind": "benchmark", "forward_session": {}})
    return {"byte_count": len(payload), "sha256": sha256_bytes(payload)}


def weights_directory(root: Path) -> Path:
    return root / "build/benchmark" / WEIGHTS_DIRECTORY


def write_plan(
    root: Path, *, input_count: int = 1, step_count: int = 4, batch_size: int = BATCH
) -> Path:
    """A prepared plan whose forwards cycle through input_count distinct inputs."""
    _repository(root)
    seed = reference(root, PLAN_FOLDER / "seed.json", initialization_input_bytes(0x123))
    inputs = [
        reference(
            root, PLAN_FOLDER / f"input-{index}.tpk", _tensor("input", (batch_size, 32), index)
        )
        for index in range(input_count)
    ]
    target = reference(root, PLAN_FOLDER / "target.tpk", _tensor("target", (batch_size, 2), 99))
    workload: JsonObject = {
        "model_configuration": TINY_MODEL,
        "workload_configuration": {"batch_size": batch_size, "loss_identity": "mean_squared_error"},
        "initialization_input": seed,
        "steps": [
            {"input": inputs[index % input_count], "target": target} for index in range(step_count)
        ],
    }
    return _plan(root, workload)


def write_examples_plan(root: Path, batch: int) -> tuple[Path, TensorRecord]:
    """A plan above batch 1: its input repeats 251 distinct examples, named by checksum."""
    _repository(root)
    examples = stored_tensor_records(_tensor("input", (DISTINCT_EXAMPLE_COUNT, 32), 7))[0]
    descriptor: JsonObject = {
        DESCRIPTOR_FIELD: {
            "count": DISTINCT_EXAMPLE_COUNT,
            "row_rule": ROW_RULE,
            "input": reference(root, PLAN_FOLDER / "examples.tpk", encode_tensorpack((examples,))),
        }
    }
    data = encode_tensorpack((repeated_rows(examples, batch),))
    workload: JsonObject = {
        "model_configuration": TINY_MODEL,
        "workload_configuration": {"batch_size": batch, "loss_identity": "mean_squared_error"},
        "initialization_input": reference(
            root, PLAN_FOLDER / "seed.json", initialization_input_bytes(0x123)
        ),
        "scenario_manifest": reference(
            root, PLAN_FOLDER / "descriptor.json", canonical_json_bytes(descriptor)
        ),
        "steps": [{"input": reference(root, PLAN_FOLDER / "input.tpk", data)}],
    }
    return _plan(root, workload), examples


def _plan(root: Path, workload: JsonObject) -> Path:
    profile = reference(root, PLAN_FOLDER / "workload.json", canonical_json_bytes(workload))
    plan = PLAN_FOLDER / "plan.json"
    reference(
        root,
        plan,
        canonical_json_bytes(
            {"cells": [{"training_profile": profile, "requested_execution": EXECUTION}]}
        ),
    )
    return plan


def write_registered_case_plan(root: Path) -> tuple[Path, bytes]:
    """The 2a BF16 case's own seed, model and input; returns its stored initial weights."""
    _repository(root)
    status = load_json(SOURCE_ROOT / _STATUS, "stored-answer locator")
    suite = load_json(_stored_answer_path(_object(status["suite_manifest"])), "suite")
    row = next(
        _object(value)
        for value in _list(suite["cases"])
        if (_object(value)["roster_id"], _object(value)["numeric_mode"]) == ("2a", "bf16")
    )
    case = load_json(_answer(_object(row["manifest"])), "case manifest")
    roles = {str(_object(item)["role"]): _object(item) for item in _list(case["artifacts"])}
    configuration = load_json(_answer(roles["configuration"]), "case configuration")
    record = load_json(_answer(roles["initialization_record"]), "initialization record")
    seed = initialization_input_bytes(int(str(record["parameter_seed"]), 16))
    data = _answer(roles["logical_input"]).read_bytes()
    workload: JsonObject = {
        "model_configuration": configuration["model_configuration"],
        "workload_configuration": configuration["workload_configuration"],
        "initialization_input": reference(root, PLAN_FOLDER / "seed.json", seed),
        "steps": [{"input": reference(root, PLAN_FOLDER / "input.tpk", data)}],
    }
    return _plan(root, workload), _answer(roles["initial_parameters"]).read_bytes()


def _answer(reference_row: JsonObject) -> Path:
    return answer_directory(SOURCE_ROOT, str(_ANSWERS)) / str(reference_row["path"])


def _stored_answer_path(reference_row: JsonObject) -> Path:
    """A row whose path is repository-shaped, read from the answers root when one is set."""
    return Path(os.environ.get("KAMERTON_ANSWERS_ROOT") or SOURCE_ROOT) / str(reference_row["path"])


def _object(value: JsonValue) -> JsonObject:
    assert isinstance(value, dict)
    return value


def _list(value: JsonValue) -> list[JsonValue]:
    assert isinstance(value, list)
    return value


_NETWORK_1_BATCH1_PROFILE = Path("benchmarks/profiles/network-1-batch1.json")


@lru_cache(maxsize=1)
def _single_output_asset() -> tuple[TensorRecord, bytes]:
    """Derive one genuine (1, 1) BF16 output and TOL-001 asset once for batch-1 test fixtures."""
    model = ModelConfiguration(
        input_width=32,
        model_width=8,
        intermediate_width=16,
        block_count=1,
        output_width=1,
        output_bias=False,
        rms_epsilon=1e-6,
    )
    seed_bytes = initialization_input_bytes(0x123)
    parameters = initialize_parameters(
        model,
        decode_initialization_input(
            seed_bytes,
            expected_byte_count=len(seed_bytes),
            expected_sha256=sha256_bytes(seed_bytes),
        ),
    )
    batch = WorkloadConfiguration(batch_size=1, loss_identity="mean_squared_error")
    sample_input = np.random.default_rng(7).standard_normal((1, 32)).astype("<f4")
    evaluation = evaluate_forward(
        model,
        batch,
        parameters,
        sample_input,
        ForwardEvaluationRequest(
            "direct_control", model_sha256(model), ForwardNumericRequest("bf16", True), False
        ),
    )
    assert evaluation.numeric_trace is not None
    asset = derive_graph_phase_tolerance_asset(
        model, batch, TOLERANCE_PHASE, "bf16", evaluation.numeric_trace
    )
    return stored_output(evaluation.output, "bf16"), encode_tolerance_asset(asset)


def _stage_network_batch1_root(root: Path) -> Path:
    """Materialize a real Network-1 batch-1 workload (no distinct_examples) with bound answers."""
    _repository(root)
    reference(
        root, _NETWORK_1_BATCH1_PROFILE, (SOURCE_ROOT / _NETWORK_1_BATCH1_PROFILE).read_bytes()
    )
    profile = load_workload_profile(root, _NETWORK_1_BATCH1_PROFILE)
    with closing(FileStore(root / "build")) as store:
        workload_ref = materialize_workload_profile(root, store, PLAN_FOLDER, profile, step_count=4)
    plan = PLAN_FOLDER / "plan.json"
    reference(
        root,
        plan,
        canonical_json_bytes(
            {"cells": [{"training_profile": workload_ref, "requested_execution": EXECUTION}]}
        ),
    )
    data = workload(root)
    manifest_ref = _object(data["scenario_manifest"])
    descriptor = load_json(root / str(manifest_ref["path"]), "batch1 descriptor")
    assert DESCRIPTOR_FIELD not in descriptor
    examples_digest = network_examples_digest(root, data)
    assert examples_digest is not None
    weights_bytes = encode_tensorpack(
        (TensorRecord(name="w", dtype=TensorDType.BF16, shape=(1,), payload=b"\x80\x3f"),)
    )
    weights_digest = cache_weights(root, weights_bytes)
    input_ref = _object(_object(_list(data["steps"])[0])["input"])
    batch1_id = answer_identity(root, data, EXECUTION, input_ref, weights_digest)
    output_record, asset_bytes = _single_output_asset()
    output_bytes = encode_tensorpack((output_record,))
    output_ref = named_file(output_bytes, ".tpk")
    asset_ref = named_file(asset_bytes, ".json")
    batch1_folder = root / answer_folder(batch1_id)
    batch1_folder.mkdir(parents=True, exist_ok=True)
    (batch1_folder / str(output_ref["path"])).write_bytes(output_bytes)
    (batch1_folder / str(asset_ref["path"])).write_bytes(asset_bytes)
    batch1_doc: JsonObject = {
        "schema": ANSWER_SCHEMA,
        "identity": batch1_id,
        "parameters": weights_digest,
        "output": output_ref,
        "tolerance_asset": {
            **asset_ref,
            "phase": TOLERANCE_PHASE,
            "comparison_id": OUTPUT_COMPARISON_ID,
        },
        "reference_source": reference_source(),
    }
    (batch1_folder / ANSWER_FILE).write_bytes(canonical_json_bytes(batch1_doc))
    repeated = encode_tensorpack((repeated_rows(output_record, DISTINCT_EXAMPLE_COUNT),))
    repeated_ref = named_file(repeated, ".tpk")
    network_id: JsonObject = {
        "schema": EXAMPLES_SCHEMA,
        "model_configuration": batch1_id["model_configuration"],
        "numeric_mode": batch1_id["numeric_mode"],
        "initialization_input": batch1_id["initialization_input"],
        "weights": batch1_id["weights"],
        "reference_profile": batch1_id["reference_profile"],
        "reference_source": batch1_id["reference_source"],
        "examples": examples_digest,
        "example_count": DISTINCT_EXAMPLE_COUNT,
    }
    folder = root / COMMITTED_ANSWER_DIRECTORY / answer_folder(network_id).name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / str(repeated_ref["path"])).write_bytes(repeated)
    doc: JsonObject = {
        "schema": ANSWER_SCHEMA,
        "identity": network_id,
        "parameters": weights_digest,
        "output": repeated_ref,
        "tolerance_asset": None,
        "reference_source": reference_source(),
    }
    (folder / ANSWER_FILE).write_bytes(canonical_json_bytes(doc))
    return plan


def answered_root(
    tmp_path: Path,
    *,
    input_count: int = 1,
    batch_size: int = BATCH,
    with_network_examples: bool = False,
) -> tuple[Path, Path]:
    """A repository whose plan's reference answers are computed and stored."""
    root = tmp_path / "repository"
    if with_network_examples:
        assert batch_size == 1 and input_count == 1
        return root, _stage_network_batch1_root(root)
    plan = write_plan(root, input_count=input_count, batch_size=batch_size)
    cache_weights(root, initialized_weights(root))
    compute_answers(root, plan)
    return root, plan


def workload(root: Path) -> JsonObject:
    return load_json(root / PLAN_FOLDER / "workload.json", "workload")


def _answer_folder(root: Path, input_index: int) -> Path:
    data = workload(root)
    member = _object(_object(_list(data["steps"])[input_index])["input"])
    weights = cached_weights(weights_directory(root), data)
    return root / answer_folder(answer_identity(root, data, EXECUTION, member, weights))


def stored_answer(root: Path, input_index: int = 0) -> JsonObject:
    return load_json(_answer_folder(root, input_index) / ANSWER_FILE, "answer")


def answer_output(root: Path, input_index: int = 0) -> bytes:
    """The stored reference output bytes for one cycle input."""
    name = str(_object(stored_answer(root, input_index)["output"])["path"])
    return (_answer_folder(root, input_index) / name).read_bytes()


def answer_weights(root: Path) -> JsonObject:
    """The weights digest the stored answer was computed with."""
    parameters = stored_answer(root)["parameters"]
    assert isinstance(parameters, dict)
    return parameters


def check_result(
    root: Path, tmp_path: Path, sessions: list[tuple[int, bytes, JsonObject]]
) -> JsonObject:
    """The check record of a result published from these sessions."""
    record = assess_result(root, write_result(tmp_path / "state", root, sessions))
    assert record is not None
    return record


def moved_word(payload: bytes, steps: int) -> bytes:
    """The same stored output with its first BF16 word moved away from zero by steps."""
    record = stored_tensor_records(payload)[0]
    words = np.frombuffer(record.payload, dtype="<u2").copy()
    # Sign-magnitude words: adding to the magnitude bits moves either sign away from zero.
    words[0] += steps
    moved = TensorRecord(
        name=record.name, dtype=record.dtype, shape=record.shape, payload=words.tobytes()
    )
    return encode_tensorpack((moved,))


def write_result(
    state: Path,
    root: Path,
    sessions: list[tuple[int, bytes, JsonObject]],
    *,
    cell: str = "tiny-forward-session",
) -> Path:
    """A published result: (declared forward count, final output, weights digest) per session."""
    bundle = state / "results/job-reference" / cell / "result-tiny"
    shutil.copyfile(root / PLAN_FOLDER / "workload.json", _parent(bundle / "profile.json"))
    data = workload(root)
    cycle: list[JsonObject] = []
    for step in _list(data["steps"]):
        member = _object(_object(step)["input"])
        if member in cycle:
            break
        cycle.append(member)
    observations: list[JsonValue] = []
    for index, (count, output, weights) in enumerate(sessions):
        observations.append(_sample(bundle, f"sample-{index}", (count, output, weights), cycle))
    _write(
        bundle / "report.json",
        {
            "result_identity": "tiny",
            "report_kind": "benchmark",
            "measurement_basis": SESSION_BASIS,
            "requested_execution": EXECUTION,
            "scored_observations": observations,
        },
    )
    return bundle


def _sample(
    bundle: Path, name: str, session: tuple[int, bytes, JsonObject], cycle: list[JsonObject]
) -> JsonValue:
    count, output, weights = session
    directory = bundle / "samples" / name
    _parent(directory / "loss-output").write_bytes(output)
    _write(directory / "worker-response.json", {"status": "success"})
    inputs: list[JsonValue] = [
        {
            "name": "parameters",
            "byte_count": str(weights["byte_count"]),
            "sha256": weights["sha256"],
        },
        *({"name": f"step_{ordinal:08d}_input", **member} for ordinal, member in enumerate(cycle)),
    ]
    _write(directory / "request.json", {"inputs": inputs})
    return {
        "sample": {
            "sample_id": name,
            "step_count": count,
            "sample_output_loss": {
                "output": {"byte_count": str(len(output)), "sha256": sha256_bytes(output)},
                "retained_output_path": "loss-output",
            },
        }
    }


def _parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write(path: Path, document: JsonObject) -> None:
    _parent(path).write_bytes(canonical_json_bytes(document))
