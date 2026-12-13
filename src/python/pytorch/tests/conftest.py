import hashlib
from dataclasses import asdict
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_canonical.tensorpack import encode_tensorpack
from kamerton_python_shared.graph.forward_sequence import FORWARD_CONTROL_SCHEMA
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from public_request_support import float_tensor


@pytest.fixture
def forward_request(tmp_path: Path) -> ParsedRequest:
    model = ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=1,
        output_width=2,
        output_bias=True,
        rms_epsilon=1e-5,
    )
    selected = {
        "engine_id": "python_pytorch",
        "backend_id": "pytorch",
        "provider_id": "torch",
        "configuration_id": "pytorch_cpu_fp32",
        "target_id": "cpu",
        "device_id": "cpu",
        "master_dtype": "fp32",
        "compute_dtype": "fp32",
        "storage_dtype": "fp32",
        "accumulation_dtype": "fp32",
        "materialization_permission": "forbid",
    }
    config = {
        "contract_id": "kamerton:configuration:1.0",
        "model_configuration": asdict(model),
        "workload_configuration": {"batch_size": 1, "loss_identity": None},
        "optimizer_configuration": None,
        "execution_configuration": selected,
    }
    pack_format = {
        "contract_id": "kamerton:tensorpack:1.0",
        "media_type": "application/vnd.kamerton.tensorpack.v1",
    }
    packs = {
        "parameters": encode_tensorpack(
            float_tensor(part.name.canonical_name, part.shape.dimensions)
            for part in plan_parameter_shapes(model)
        ),
        "step_00000000_input": encode_tensorpack((float_tensor("input", (1, 2)),)),
        "forward_sequence_control": rfc8785.dumps(
            {"schema": FORWARD_CONTROL_SCHEMA, "forward_count": 3}
        ),
    }
    references = []
    for role, payload in packs.items():
        (tmp_path / role).write_bytes(payload)
        fmt = (
            {"contract_id": PROTOCOL_CONTRACT, "media_type": "application/json"}
            if role == "forward_sequence_control"
            else pack_format
        )
        references.append(
            dict(
                name=role,
                path=role,
                sha256=hashlib.sha256(payload).hexdigest(),
                byte_count=str(len(payload)),
                **fmt,
            )
        )
    return parse_request(
        rfc8785.dumps(
            {
                "contract_id": PROTOCOL_CONTRACT,
                "request_id": "test",
                "verb": "forward",
                "configuration": config,
                "requested_execution": selected,
                "allow_substitution": False,
                "output_directory": "out",
                "inputs": references,
                "expected_outputs": [dict(name="output", path="out/output.tpk", **pack_format)],
            }
        )
    )
