"""Frozen-network diagnostic operands, without parameter allocation or stored answers.

The two networks' dimensions, loss and parameter counts are frozen and checked exactly; the
batch size comes from the profile (one run description holds the size), and every
identity derived from it names that batch. Batch 1's input and target are the first row of the
registered 2a streams. Above batch 1, row r holds example r mod 251 of the streams' first 251 rows
(distinct_examples.py), so batch 1's row is the first row of every larger
batch, a batch of up to 251 rows is the streams' own prefix, and the 251 examples are retained
once, in examples.tpk, named by the workload descriptor.

A training point draws K * batch_size strictly distinct sequential examples directly from the
registered 2a input and target streams (never tiling the 251 forward examples), choosing K as the
largest batch count up to 2,045 that fits within the configured input byte and input file limits,
and reports distinct_example_count, batch_count, and input_byte_count.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from kamerton_canonical.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    initialization_input_bytes,
    parse_configuration,
    plan_parameter_shapes,
    serialize_configuration,
    validate_configuration,
)
from kamerton_canonical.runner.artifacts.fixture_artifacts import materialize_mode_fixture
from kamerton_canonical.runner.scenarios.scenario_generation import (
    ScenarioDefinition,
    materialize_fixture,
    scenario_definition,
)
from kamerton_canonical.tensorpack import TensorRecord, encode_tensorpack

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..measurement.measurement_inference_inputs import MAXIMUM_FORWARD_COUNT
from ..models import DIAGNOSTIC_WORKLOAD_SCHEMA
from ..ordinary.ordinary_requests import configuration
from ..runtime.route_inputs import authenticated_reference
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from ..time_budget.training_cycle_inputs import (
    TrainingCycleResult,
    TrainingCycleSpec,
    TrainingInputLimits,
    materialize_training_cycle_steps,
)
from .distinct_examples import (
    DESCRIPTOR_FIELD,
    DISTINCT_EXAMPLE_COUNT,
    ROW_RULE,
    repeated_rows,
)


@dataclass(frozen=True, slots=True)
class _Network:
    model_width: int
    intermediate_width: int
    block_count: int
    parameter_count: int


# Frozen full benchmark shapes with diagnostic operands from the existing registered 2a streams.
# These definitions do not match or register the separate planned correctness fixtures.
_NETWORKS = {
    "network_1": _Network(
        model_width=512,
        intermediate_width=1376,
        block_count=4,
        parameter_count=8_473_600,
    ),
    "network_2": _Network(
        model_width=768,
        intermediate_width=2048,
        block_count=16,
        parameter_count=75_535_872,
    ),
}
# contract: the largest batch whose forward-path limits were checked for network 2 (the trial
# runs 16 to 16,384 and may extend upward). At this size every tensor
# extent fits, but a session point's retained evidence (128 MiB) refuses it before its first
# session, so such a point records "stopped at the evidence limit"; a larger batch needs that
# check again before it is admitted.
MAXIMUM_DIAGNOSTIC_BATCH = 65_536
# contract: OPT-STATE-001 configuration.common_fields, with the closed empty variant payload.
_OPTIMIZER_VALUES = ("learning_rate", "beta_one", "beta_two", "optimizer_epsilon", "weight_decay")
_OPTIMIZER_FIELDS = frozenset({"optimizer_variant", "variant_payload", *_OPTIMIZER_VALUES})
_FORWARD_TRAJECTORY = "fixed seeded weights, forward only; target labels the final loss"
_TRAINING_TRAJECTORY = (
    "fixed seeded starting weights; every step trains them with the workload's optimizer "
    "on cyclic distinct logical batches from the registered 2a streams, and the target labels "
    "each step's loss"
)
_PROFILE_EXECUTION: JsonObject = {
    "engine_id": "none",
    "backend_id": "none",
    "provider_id": "none",
    "configuration_id": "diagnostic_forward",
    "target_id": "none",
    "device_id": "none",
    "master_dtype": "fp32",
    "compute_dtype": "bf16",
    "accumulation_dtype": "fp32",
    "storage_dtype": "bf16",
    "materialization_permission": "none",
}


@dataclass(frozen=True, slots=True)
class WorkloadProfile:
    """One authenticated profile and its canonical, unregistered operand definition."""

    source_path: str
    byte_count: int
    sha256: str
    network_id: str
    parameter_count: int
    definition: ScenarioDefinition
    model_configuration: JsonObject
    # None for a forward point; a training point trains with this canonical configuration.
    optimizer_configuration: JsonObject | None = None
    training_limits: TrainingInputLimits | None = None

    @property
    def batch_size(self) -> int:
        return self.definition.workload_configuration.batch_size

    @property
    def diagnostic_id(self) -> str:
        return diagnostic_id(self.network_id, self.batch_size)

    @property
    def reference(self) -> JsonObject:
        return {"path": self.source_path, "byte_count": self.byte_count, "sha256": self.sha256}


def diagnostic_id(network_id: str, batch_size: int) -> str:
    """The profile's identity in plan, job and page ids: network and batch size."""
    return f"diagnostic_{network_id}_batch{batch_size}_existing_2a_streams"


def _configuration(document: JsonObject) -> ConfigurationRecord:
    payload = canonical_json_bytes(
        configuration(
            {"optimizer_configuration": None, **document}, _PROFILE_EXECUTION, training=True
        )
    )
    try:
        return validate_configuration(
            parse_configuration(
                payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
            )
        )
    except ConfigurationError as error:
        raise BenchmarkError(
            "BENCH_WORKLOAD_PROFILE", f"invalid diagnostic configuration: {error}"
        ) from error


def _frozen_network_model(template: ScenarioDefinition, network: _Network) -> ModelConfiguration:
    return replace(
        template.graph_configuration,
        input_width=32,
        model_width=network.model_width,
        intermediate_width=network.intermediate_width,
        block_count=network.block_count,
        output_width=1,
        output_bias=False,
    )


def _definition_examples_digest(definition: ScenarioDefinition) -> JsonObject:
    examples_workload = replace(
        definition.workload_configuration, batch_size=DISTINCT_EXAMPLE_COUNT
    )
    examples, _ = _stream_rows(replace(definition, workload_configuration=examples_workload))
    encoded = encode_tensorpack((examples,))
    return {"byte_count": len(encoded), "sha256": sha256_bytes(encoded)}


def profile_examples_digest(profile: WorkloadProfile) -> JsonObject:
    """Canonical distinct-example input digest for a validated diagnostic network profile."""
    return _definition_examples_digest(profile.definition)


def _profile_seed_bytes(profile: WorkloadProfile) -> bytes:
    return initialization_input_bytes(profile.definition.initialization_input.parameter_seed)


def profile_initialization_digest(profile: WorkloadProfile) -> JsonObject:
    """Canonical byte count and SHA-256 of a validated profile's PRNG-001 seed document."""
    seed_bytes = _profile_seed_bytes(profile)
    return {"byte_count": len(seed_bytes), "sha256": sha256_bytes(seed_bytes)}


def diagnostic_examples_digest(workload: JsonObject, descriptor: JsonObject) -> JsonObject | None:
    """Canonical distinct-example input digest for a registered diagnostic stream workload."""
    if (
        descriptor.get("schema") != DIAGNOSTIC_WORKLOAD_SCHEMA
        or descriptor.get("fixture_source_scenario") != "2a"
    ):
        return None
    network_id = descriptor.get("network_id")
    if not isinstance(network_id, str) or network_id not in _NETWORKS:
        return None
    template = scenario_definition("2a")
    if str(template.input_stream_id) != descriptor.get("input_stream_id") or str(
        template.target_stream_id
    ) != descriptor.get("target_stream_id"):
        return None
    selected = _configuration(
        {
            "model_configuration": workload["model_configuration"],
            "workload_configuration": workload["workload_configuration"],
        }
    )
    expected = _frozen_network_model(template, _NETWORKS[network_id])
    selected_workload = selected.workload_configuration
    if (
        selected.model_configuration != expected
        or selected_workload is None
        or selected_workload.loss_identity != template.workload_configuration.loss_identity
    ):
        return None
    return _definition_examples_digest(replace(template, graph_configuration=expected))


def load_workload_profile(root: Path, path: Path) -> WorkloadProfile:
    """Validate the two frozen full shapes at the profile's own batch using canonical types."""
    candidate = root / path
    resolved = candidate.resolve(strict=True)
    if candidate.absolute() != resolved or not resolved.is_relative_to(root.resolve(strict=True)):
        raise BenchmarkError("BENCH_WORKLOAD_PROFILE", "profile path traverses a symlink or parent")
    reference = file_record(root, candidate)
    payload = authenticated_reference(root, reference)
    document = parse_json_bytes(payload, "diagnostic workload profile")
    require_exact_fields(
        document,
        frozenset(
            {
                "network_id",
                "fixture_source_scenario",
                "model_configuration",
                "workload_configuration",
            }
        ),
        "workload profile",
    )
    network_id = require_string(document["network_id"], "network id")
    if document["fixture_source_scenario"] != "2a":
        raise BenchmarkError(
            "BENCH_WORKLOAD_PROFILE", "diagnostic operands require existing registered 2a streams"
        )
    if network_id not in _NETWORKS:
        raise BenchmarkError("BENCH_WORKLOAD_PROFILE", "unknown frozen benchmark network")
    network = _NETWORKS[network_id]
    selected = _configuration(document)
    workload = selected.workload_configuration
    batch = 0 if workload is None else workload.batch_size
    if not 1 <= batch <= MAXIMUM_DIAGNOSTIC_BATCH:
        raise BenchmarkError(
            "BENCH_WORKLOAD_PROFILE",
            f"diagnostic batch must be 1 to {MAXIMUM_DIAGNOSTIC_BATCH}, the checked limits",
        )
    template = scenario_definition("2a")
    expected = _frozen_network_model(template, network)
    if selected.model_configuration != expected or workload != replace(
        template.workload_configuration, batch_size=batch
    ):
        raise BenchmarkError(
            "BENCH_WORKLOAD_PROFILE", "profile differs from frozen network dimensions or loss"
        )
    count = sum(row.shape.checked_element_count for row in plan_parameter_shapes(expected))
    if count != network.parameter_count:
        raise BenchmarkError(
            "BENCH_WORKLOAD_PROFILE", "canonical parameter count differs from frozen network"
        )
    definition = replace(
        template,
        roster_id=diagnostic_id(network_id, batch),
        case_id=diagnostic_id(network_id, batch),
        variant_id="forward_only_diagnostic",
        graph_configuration=expected,
        workload_configuration=replace(template.workload_configuration, batch_size=batch),
        optimizer_variant=None,
        golden_bearing=False,
    )
    return WorkloadProfile(
        source_path=str(reference["path"]),
        byte_count=len(payload),
        sha256=sha256_bytes(payload),
        network_id=network_id,
        parameter_count=count,
        definition=definition,
        model_configuration=require_object(document["model_configuration"], "model configuration"),
    )


def training_optimizer_configuration(
    root: Path, profile: WorkloadProfile, optimizer: JsonObject
) -> JsonObject:
    """The optimizer as the canonical configuration writes it for this network and batch.

    Each value is rounded once to binary32 (OPT-STATE-001), so a profile states the recipe's own
    decimal values and every engine receives the same materialized ones.
    """
    require_exact_fields(optimizer, _OPTIMIZER_FIELDS, "optimizer configuration")
    if optimizer["variant_payload"] != {}:
        raise BenchmarkError("BENCH_TRAINING_PROFILE", "the release optimizers take no payload")
    values = {name: optimizer[name] for name in _OPTIMIZER_VALUES}
    if any(type(value) not in {int, float} for value in values.values()):
        raise BenchmarkError("BENCH_TRAINING_PROFILE", "optimizer values must be numbers")
    document = parse_json_bytes(authenticated_reference(root, profile.reference), "network profile")
    try:
        selected = OptimizerConfiguration(
            optimizer_variant=cast(
                OptimizerVariant, require_string(optimizer["optimizer_variant"], "optimizer")
            ),
            **{name: float(cast(float, value)) for name, value in values.items()},
            variant_payload=OptimizerVariantPayload(),
        )
        materialized = serialize_configuration(
            replace(_configuration(document), optimizer_configuration=selected)
        )
    except ConfigurationError as error:
        raise BenchmarkError(
            "BENCH_TRAINING_PROFILE", f"invalid optimizer configuration: {error}"
        ) from error
    written = parse_json_bytes(materialized, "training configuration")
    return require_object(written["optimizer_configuration"], "optimizer configuration")


def batch_operands(
    profile: WorkloadProfile,
) -> tuple[TensorRecord, TensorRecord, TensorRecord | None]:
    """The batch's FP32 input and target, and above batch 1 the distinct examples they repeat."""
    definition = profile.definition
    if profile.batch_size == 1:
        input_record, target_record = _stream_rows(definition)
        return input_record, target_record, None
    workload = replace(definition.workload_configuration, batch_size=DISTINCT_EXAMPLE_COUNT)
    examples, targets = _stream_rows(replace(definition, workload_configuration=workload))
    return (
        repeated_rows(examples, profile.batch_size),
        repeated_rows(targets, profile.batch_size),
        examples,
    )


def _stream_rows(definition: ScenarioDefinition) -> tuple[TensorRecord, TensorRecord]:
    """The first batch-size rows of the registered input and target streams, as FP32 records."""
    fixture = materialize_fixture(definition)
    operands = materialize_mode_fixture(
        definition.graph_configuration,
        definition.workload_configuration,
        fixture.input_data,
        fixture.target,
        "fp32",
    )
    return operands.input_record, operands.target_record


def _input_policy(
    repository: Path,
    destination: Path,
    repeated: bool,
    work: str,
    *,
    training_cycle: TrainingCycleResult | None = None,
) -> JsonObject:
    if training_cycle is not None:
        return {
            "input_policy": (
                f"cyclic {training_cycle.batch_count} distinct-example deterministic logical "
                f"input/target batches drawn sequentially from the registered 2a streams "
                f"(no example tiling) at every {work}"
            ),
            "training_inputs": {
                "distinct_example_count": training_cycle.distinct_example_count,
                "batch_count": training_cycle.batch_count,
                "input_byte_count": training_cycle.input_byte_count,
            },
        }
    policy = f"one deterministic logical input/target batch at every {work}"
    if not repeated:
        return {"input_policy": policy}
    return {
        "input_policy": policy + "; " + ROW_RULE + " of the registered streams",
        DESCRIPTOR_FIELD: {
            "count": DISTINCT_EXAMPLE_COUNT,
            "row_rule": ROW_RULE,
            "input": file_record(repository, destination / "examples.tpk"),
        },
    }


def _materialize_steps(
    profile: WorkloadProfile,
    count: int,
    store: FileStore,
    locations: tuple[Path, Path, Path],
    *,
    limits: TrainingInputLimits | None,
) -> tuple[list[JsonValue], TrainingCycleResult | None, bool]:
    repository, destination, directory = locations
    if profile.optimizer_configuration is not None:
        if limits is None:
            raise BenchmarkError(
                "BENCH_WORKLOAD_PROFILE",
                "training workload requires authenticated train_input_byte_limit and "
                "train_input_file_limit",
            )
        definition = profile.definition
        if definition.input_stream_id is None or definition.target_stream_id is None:
            raise BenchmarkError(
                "BENCH_WORKLOAD_PROFILE", "training workload requires registered 2a stream ids"
            )
        result = materialize_training_cycle_steps(
            TrainingCycleSpec(
                input_stream_id=definition.input_stream_id,
                target_stream_id=definition.target_stream_id,
                parameter_seed=definition.initialization_input.parameter_seed,
                input_width=definition.graph_configuration.input_width,
                output_width=definition.graph_configuration.output_width,
                batch_size=profile.batch_size,
                step_count=count,
                limits=limits,
            ),
            store,
            repository=repository,
            destination=destination,
            directory=directory,
        )
        return result.steps, result, False
    operands = batch_operands(profile)
    store.create_once_bytes(directory / "input.tpk", encode_tensorpack((operands[0],)))
    store.create_once_bytes(directory / "target.tpk", encode_tensorpack((operands[1],)))
    if operands[2] is not None:
        store.create_once_bytes(directory / "examples.tpk", encode_tensorpack((operands[2],)))
    pair: JsonObject = {
        "input": file_record(repository, destination / "input.tpk"),
        "target": file_record(repository, destination / "target.tpk"),
    }
    forward_steps: list[JsonValue] = [pair.copy() for _ in range(count)]
    return forward_steps, None, operands[2] is not None


def materialize_workload_profile(
    root: Path,
    store: FileStore,
    relative_directory: Path,
    profile: WorkloadProfile,
    *,
    step_count: int,
) -> JsonObject:
    """Retain seed/logical operands and the existing single-route diagnostic workload.

    Without an optimizer the workload is forward only; with one, every step trains across
    distinct-example sequential (input, target) pairs drawn from the registered 2a streams.
    """
    count = require_integer(step_count, 1, MAXIMUM_FORWARD_COUNT, "diagnostic ordered forwards")
    source = authenticated_reference(root, profile.reference)
    document = parse_json_bytes(source, "authenticated workload profile")
    store_path = store.root.resolve(strict=True)
    repository = root.resolve(strict=True)
    if not store_path.is_relative_to(repository):
        raise BenchmarkError("BENCH_ROUTE_INPUT", "workload store escapes the repository root")
    destination = repository / validate_relative_path(
        relative_directory.as_posix(), "workload destination"
    )
    if not destination.is_relative_to(store_path):
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "workload destination escapes its authenticated store"
        )
    child = destination.relative_to(store_path)
    directory = store.root if child == Path() else store.create_directory(child)
    for name, payload in (
        ("profile.json", source),
        ("seed.json", _profile_seed_bytes(profile)),
        ("freeze.json", canonical_json_bytes({"frozen_cohort_ordinals": []})),
    ):
        store.create_once_bytes(directory / name, payload)
    steps, training_cycle, repeated = _materialize_steps(
        profile,
        count,
        store,
        (repository, destination, directory),
        limits=profile.training_limits,
    )
    store.create_once_json(
        directory / "descriptor.json",
        _descriptor(
            profile,
            (repository, destination),
            count,
            repeated=repeated,
            training_cycle=training_cycle,
        ),
    )
    store.create_once_json(
        directory / "workload.json",
        {
            "schema": "kamerton.benchmark-workload/v1",
            "model_configuration": document["model_configuration"],
            "workload_configuration": document["workload_configuration"],
            "optimizer_configuration": profile.optimizer_configuration,
            "initialization_input": file_record(repository, destination / "seed.json"),
            "freeze_selection": file_record(repository, destination / "freeze.json"),
            "scenario_manifest": file_record(repository, destination / "descriptor.json"),
            "steps": steps,
        },
    )
    return file_record(repository, destination / "workload.json")


def _descriptor(
    profile: WorkloadProfile,
    location: tuple[Path, Path],
    count: int,
    *,
    repeated: bool,
    training_cycle: TrainingCycleResult | None = None,
) -> JsonObject:
    """What the workload claims: its operands' source, its steps and its narrow scope."""
    repository, destination = location
    training = profile.optimizer_configuration is not None
    return {
        "schema": DIAGNOSTIC_WORKLOAD_SCHEMA,
        "diagnostic_id": profile.diagnostic_id,
        "network_id": profile.network_id,
        "parameter_count": profile.parameter_count,
        "fixture_source_scenario": "2a",
        "input_stream_id": str(profile.definition.input_stream_id),
        "target_stream_id": str(profile.definition.target_stream_id),
        "logical_fixture_scope": "existing registered 2a streams, NOT planned correctness fixtures",
        "source_profile": file_record(repository, destination / "profile.json"),
        "ordered_step_count": count,
        **_input_policy(
            repository,
            destination,
            repeated,
            "training step" if training else "forward",
            training_cycle=training_cycle,
        ),
        "trajectory": _TRAINING_TRAJECTORY if training else _FORWARD_TRAJECTORY,
        "qualification": None,
        "canonical_case": False,
        "accepted_baseline": False,
        "cross_engine_comparison": False,
        "scope": "single_route_only",
    }
