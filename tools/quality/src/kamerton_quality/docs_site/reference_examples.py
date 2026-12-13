"""Small educational observations produced by the current numerical owners, not engine results."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.configuration.codec import canonical_bytes
from kamerton_canonical.configuration.initialization_input import (
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
)
from kamerton_canonical.configuration.source_closure import (
    canonical_source_closure,
    imported_canonical_modules,
)
from kamerton_canonical.data_type import FloatTensor, NumericMode, bfloat16_bits_from_float64
from kamerton_canonical.engine import (
    BackwardRequest,
    BackwardResult,
    ForwardEvaluation,
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    backward,
    evaluate_forward,
    initialize_parameters,
)
from kamerton_canonical.kernels.numeric_trace import NumericTrace
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_records
from kamerton_canonical.optimizer.update import core as optimizer_core
from kamerton_canonical.optimizer.update.core import OptimizerState, OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.random_number_generation import philox4x32_10, uniform_fraction
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)

from .muon_examples import muon_example

_VARIANTS: tuple[OptimizerVariant, ...] = (
    "adamw32",
    "hybrid_blockwise_adamw8bit",
    "muon_hybrid32",
    "muon_hybrid_blockwise8bit",
)
_MODES: tuple[NumericMode, ...] = ("fp32", "bf16")
_STEPS = 8
_MAXIMUM_DEMO_STEPS = 64
_SEED = 0x123


def _model(
    width: int = 2, intermediate: int = 2, blocks: int = 1, output_bias: bool = True
) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=width,
        intermediate_width=intermediate,
        block_count=blocks,
        output_width=2,
        output_bias=output_bias,
        rms_epsilon=1e-6,
    )


def _optimizer(variant: OptimizerVariant, learning_rate: float = 0.01) -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=learning_rate,
        beta_one=0.9,
        beta_two=0.99,
        optimizer_epsilon=1e-8,
        weight_decay=0.1,
        momentum=0.5 if variant.startswith("muon_") else None,
        variant_payload=OptimizerVariantPayload(),
    )


def _initial(model: ModelConfiguration, seed: int = _SEED) -> Mapping[str, FloatTensor]:
    payload = initialization_input_bytes(seed)
    return initialize_parameters(
        model,
        decode_initialization_input(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=initialization_input_sha256(payload),
        ),
    )


def starting_weights(seed: int) -> JsonObject:
    return {
        "seed": f"0x{seed:016x}",
        "scope": "current_canonical_initialization_educational_example",
        "weights": {name: value.tolist() for name, value in _initial(_model(), seed).items()},
        "qualification": "not_claimed",
    }


def _context(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    variant: OptimizerVariant,
    rate: float,
) -> str:
    return hashlib.sha256(
        canonical_bytes(
            {
                "model": asdict(model),
                "workload": asdict(workload),
                "optimizer": variant,
                "learning_rate": rate,
            }
        )
    ).hexdigest()


def _frames(trace: NumericTrace | None, phase: str) -> list[JsonValue]:
    if trace is None:
        raise ValueError("requested educational trace was not captured")
    return [
        {
            "phase": phase,
            "site": store.site,
            "numeric_mode": store.numeric_mode,
            "shape": list(store.stored.shape),
            "stored": store.stored.tolist(),
            "pre_round": store.pre_round.tolist(),
        }
        for store in trace.stores
    ]


def _state_values(model: ModelConfiguration, state: OptimizerState) -> JsonObject:
    dtypes = {"fp32": "<f4", "uint8": "u1", "uint64": "<u8"}
    return {
        record.name: {
            "dtype": record.dtype.value[0],
            "shape": list(record.shape),
            "values": np.frombuffer(record.payload, dtype=dtypes[record.dtype.value[0]])
            .reshape(record.shape)
            .tolist(),
        }
        for record in optimizer_state_records(plan_parameter_shapes(model), state)
    }


@dataclass(frozen=True)
class ExampleConfiguration:
    model: ModelConfiguration
    workload: WorkloadConfiguration
    context: str
    mode: NumericMode


def evaluate_example(
    configuration: ExampleConfiguration,
    parameters: Mapping[str, FloatTensor],
    inputs: FloatTensor,
    target: FloatTensor,
    *,
    capture: bool = False,
) -> tuple[ForwardEvaluation, BackwardResult]:
    """Ask the existing graph owners for observations, never reimplement a loss."""
    evaluation = evaluate_forward(
        configuration.model,
        configuration.workload,
        parameters,
        inputs,
        ForwardEvaluationRequest(
            batch_identity="docs.fictional-film-example",
            configuration_sha256=configuration.context,
            numeric_request=ForwardNumericRequest(
                numeric_mode=configuration.mode, capture_numeric_trace=capture
            ),
            retain_activation_cache=True,
        ),
    )
    if evaluation.cached_result is None:
        raise ValueError("educational training example lacks its backward cache")
    result = backward(
        configuration.model,
        configuration.workload,
        parameters,
        evaluation.cached_result,
        BackwardRequest(target=target, configuration_sha256=configuration.context),
    )
    return evaluation, result


def graph_run(
    mode: NumericMode,
    variant: OptimizerVariant,
    learning_rate: float,
    batch_size: int = 2,
    *,
    step_count: int = _STEPS,
) -> JsonObject:
    model = _model()
    if batch_size not in (1, 2):
        raise ValueError("the fictional example has one or two rows only")
    if type(step_count) is not int or not 1 <= step_count <= _MAXIMUM_DEMO_STEPS:
        raise ValueError("the explicit demonstration permits 1..64 updates")
    workload = WorkloadConfiguration(batch_size=batch_size, loss_identity="mean_squared_error")
    optimizer = _optimizer(variant, learning_rate)
    parameters = _initial(model)
    initial_weights: JsonObject = {name: value.tolist() for name, value in parameters.items()}
    plan = plan_parameter_shapes(model)
    registry_port = canonical_optimizer_parameter_registry_port()
    state = optimizer_core.create_state(
        parameter_plan=plan,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
        parameter_registry_port=registry_port,
    )
    inputs = np.array([[0.7, 0.2], [0.9, 0.8]], dtype=np.float32)[:batch_size]
    target = np.array([[0.8, 0.4], [0.9, 0.1]], dtype=np.float32)[:batch_size]
    context = _context(model, workload, variant, learning_rate)
    config = ExampleConfiguration(model, workload, context, mode)
    history: list[JsonValue] = []
    frames: list[JsonValue] = []
    for ordinal in range(step_count):
        evaluation, result = evaluate_example(
            config, parameters, inputs, target, capture=ordinal == 0
        )
        if ordinal == 0:
            frames = _frames(evaluation.numeric_trace, "forward") + _frames(
                result.numeric_trace, "backward"
            )
        history.append(
            {"step": ordinal, "loss": float(result.loss), "prediction": evaluation.output.tolist()}
        )
        updated = optimizer_core.apply_step(
            parameter_plan=plan,
            optimizer_configuration=optimizer,
            request=OptimizerStepRequest(
                parameter_registry=parameters,
                gradient_registry=result.gradient_registry,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
                phase_context=OptimizerOnlyContext(),
            ),
            parameter_registry_port=registry_port,
        )
        parameters, state = updated.parameter_registry, updated.optimizer_state
        cast(JsonObject, history[-1])["optimizer_state_after"] = _state_values(model, state)
        cast(JsonObject, history[-1])["parameters_after"] = {
            name: value.tolist() for name, value in parameters.items()
        }
    return {
        "mode": mode,
        "initial_weights": initial_weights,
        "optimizer": variant,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "history": history,
        "frames": frames,
        "initial_parameters": {name: value.tolist() for name, value in _initial(model).items()},
        "final_parameters": {name: value.tolist() for name, value in parameters.items()},
        "steps": step_count,
        "model_configuration": cast(JsonObject, asdict(model)),
        "optimizer_configuration": {
            name: value
            for name, value in asdict(optimizer).items()
            if isinstance(value, (int, float, str)) or value is None
        },
        "seed": "0x0000000000000123",
        "qualification": "not_claimed",
    }


def storage_cases() -> list[JsonValue]:
    cases: list[JsonValue] = []
    for width, intermediate, blocks, output_bias in (
        (2, 3, 1, True),
        (3, 2, 3, False),
        (257, 3, 1, True),
        (64, 64, 1, True),
        (65, 65, 1, True),
    ):
        model = _model(width, intermediate, blocks, output_bias)
        plan = plan_parameter_shapes(model)
        parameters = {
            descriptor.name.canonical_name: np.zeros(descriptor.shape.dimensions, dtype=np.float32)
            for descriptor in plan
        }
        registry_port = canonical_optimizer_parameter_registry_port()
        for variant in _VARIANTS:
            state = optimizer_core.create_state(
                parameter_plan=plan,
                optimizer_configuration=_optimizer(variant),
                parameter_registry=parameters,
                parameter_registry_port=registry_port,
            )
            cases.append(
                {
                    "width": width,
                    "intermediate_width": intermediate,
                    "optimizer": variant,
                    "blocks": blocks,
                    "output_bias": output_bias,
                    "parameter_count": sum(value.size for value in parameters.values()),
                    "optimizer_payload_bytes": sum(
                        len(record.payload) for record in optimizer_state_records(plan, state)
                    ),
                    "cohort_count": state.cohort_ages.first_beta_product.size,
                }
            )
    return cases


def rounding_cases() -> list[JsonValue]:
    values = (
        0.0,
        -0.0,
        1.0,
        1.00390625,
        1.00390625 - 2**-30,
        1.00390625 + 2**-30,
        -1.00390625,
        2**-133,
        2**-134,
        2**-126,
        3.3895313892515355e38,
    )
    generator = random.Random(31)
    values = (
        *values,
        *(struct.unpack(">d", generator.getrandbits(64).to_bytes(8, "big"))[0] for _ in range(256)),
    )
    return [
        {
            "input_binary64_hex": struct.pack(">d", value).hex(),
            "bf16_bits": f"{bfloat16_bits_from_float64(value):04x}",
        }
        for value in values
    ]


def random_cases() -> list[JsonValue]:
    cases: list[JsonValue] = []
    for counter, key in (
        ((0, 0, 0, 0), (0, 0)),
        ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2),
        ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0)),
    ):
        words = philox4x32_10(counter, key)
        cases.append(
            {
                "counter": list(counter),
                "key": list(key),
                "words": list(words),
                "uniform": [uniform_fraction(word) for word in words],
            }
        )
    return cases


def examples(root: Path) -> bytes:
    resolved_root = root.resolve(strict=True)
    source = resolved_root / "canonical-reference/src/kamerton_canonical"
    entries = imported_canonical_modules(
        source, (Path(__file__), Path(__file__).with_name("muon_examples.py"))
    )
    identities = {
        path.relative_to(resolved_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in canonical_source_closure(source, entries)
    }
    record: JsonObject = {
        "schema": "kamerton.docs-reference-examples/v1",
        "scope": "fictional_educational_examples_not_engine_or_learning_qualification",
        "reference_sources_sha256": hashlib.sha256(canonical_bytes(identities)).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "observer_sha256": hashlib.sha256(
            Path(__file__).with_name("muon_examples.py").read_bytes()
        ).hexdigest(),
        "rounding": rounding_cases(),
        "storage": storage_cases(),
        "random": random_cases(),
        "muon": muon_example(),
        "graph_runs": [
            graph_run(mode, variant, rate, batch)
            for mode in _MODES
            for variant in _VARIANTS
            for rate in (0.01, 0.03)
            for batch in (1, 2)
        ],
    }
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path(__file__).resolve().parents[5])
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--check", action="store_true")
    operation.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    root = arguments.repository_root.resolve(strict=True)
    destination = root / "tools/docs-site/data/reference-examples.json"
    payload = examples(root)
    if arguments.check:
        if destination.read_bytes() != payload:
            raise SystemExit(
                "Educational reference examples differ from the current numerical owners"
            )
    else:
        if (
            destination.exists()
            and json.loads(destination.read_bytes()).get("schema")
            != "kamerton.docs-reference-examples/v1"
        ):
            raise SystemExit("Existing file is not a generated educational example asset")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    print(
        "Current educational examples generated/compared; "
        "no engine qualification or dataset training claimed."
    )


if __name__ == "__main__":
    main()
