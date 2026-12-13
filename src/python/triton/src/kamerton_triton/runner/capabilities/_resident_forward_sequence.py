"""Executed resident support rows, never support inferred from an engine/profile name."""

import hashlib
import struct
from dataclasses import asdict
from typing import Any, cast

import rfc8785
from kamerton_canonical.configuration import decode_initialization_input

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime, tile_choices
from kamerton_triton.configuration import parse_configuration
from kamerton_triton.data_type import ElementDataType, TensorView

from .._registered_routes import REGISTERED_EXECUTION_ROUTES


def resident_forward_sequence_rows(anchor: TensorView) -> list[dict[str, object]]:
    """Observe each complete registered execution through its ordinary library owner."""
    rows: list[dict[str, object]] = []
    # Derived probe fixture: seed0x123 and the smallest lawful one-block shapes
    # make a fixed-input support observation, not workload/accuracy evidence.
    seed = b'{"parameter_seed":"0x0000000000000123"}'
    initialization = decode_initialization_input(
        seed, expected_byte_count=len(seed), expected_sha256=hashlib.sha256(seed).hexdigest()
    )
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    for execution in REGISTERED_EXECUTION_ROUTES:
        document = {
            "contract_id": "kamerton:configuration:1.0",
            "execution_configuration": asdict(execution),
            "model_configuration": {
                "input_width": 1,
                "model_width": 1,
                "intermediate_width": 1,
                "block_count": 1,
                "output_width": 1,
                "output_bias": False,
                "rms_epsilon": 0.25,
            },
            "optimizer_configuration": None,
            "workload_configuration": {"batch_size": 1, "loss_identity": None},
        }
        # The route anchor already passed device availability admission. Any
        # subsequent probe exception is an engine failure, not absent support.
        inputs = tuple(
            forward_runtime.bind_source_record(
                anchor, (1, 1), ElementDataType.FP32, struct.pack("<f", value)
            )
            for value in (0.25, -0.5)
        )
        payload = rfc8785.dumps(cast(Any, document))
        configuration = parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        initialization_payload = rfc8785.dumps(
            cast(Any, {**document, "workload_configuration": None})
        )
        initialization_configuration = parse_configuration(
            initialization_payload,
            expected_byte_count=len(initialization_payload),
            expected_sha256=hashlib.sha256(initialization_payload).hexdigest(),
        )
        weights = engine.initialize(
            initialization_configuration, device, initialization_input=initialization
        )
        # Capability probes run the documented default tile on real math, never autotuning or
        # replaying saved tile choices, so cold and populated stores behave identically.
        with tile_choices.force_default_tile():
            engine.resident_forward_sequence_supported(configuration, weights, inputs)
        rows.append(
            {
                "resolved_execution": asdict(execution),
                "status": "implemented",
            }
        )
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            rfc8785.dumps(cast(Any, row["resolved_execution"]))
        ).hexdigest(),
    )
