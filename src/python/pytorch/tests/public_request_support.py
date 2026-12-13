import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import rfc8785
import torch
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    initialization_outputs,
    ordinary_request,
    output_declaration,
)
from kamerton_canonical.configuration import initialization_input_bytes
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_canonical.tensorpack import TensorDType, TensorRecord


def float_tensor(name: str, shape: tuple[int, ...]) -> TensorRecord:
    return TensorRecord(
        name=name, dtype=TensorDType.FP32, shape=shape, payload=torch.ones(shape).numpy().tobytes()
    )


def select_cpu_precision(document: dict[str, Any], mode: str) -> None:
    for selected in (
        document["requested_execution"],
        document["configuration"]["execution_configuration"],
    ):
        selected.update(
            configuration_id=f"pytorch_cpu_{mode}", compute_dtype=mode, storage_dtype=mode
        )


def initialization_document(directory: Path, operation: ParsedRequest, seed: int) -> dict[str, Any]:
    """Use the harness's real init envelope and artifact declarations for the selected operation."""
    config = json.loads(operation.configuration_json)
    config["workload_configuration"] = None
    payload = initialization_input_bytes(seed)
    (directory / "seed.json").write_bytes(payload)
    source = artifact_reference(
        "initialization_input", "seed.json", payload, operation.contract_id, "application/json"
    )
    outputs = initialization_outputs()
    if config["optimizer_configuration"] is None:
        outputs = [
            output_declaration(name) for name in ("initial_parameters", "initialization_record")
        ]
    return ordinary_request(
        "initialize", "init", asdict(operation.requested_execution), config, ([source], outputs)
    )


def run_command(tmp_path: Path, document: dict[str, Any]) -> int:
    request_path = tmp_path / "request.json"
    request_path.write_bytes(rfc8785.dumps(document))
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_pytorch",
            document["verb"],
            "--request",
            str(request_path),
            "--report",
            str(tmp_path / document["output_directory"] / "report.json"),
        ],
        check=False,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        timeout=60,
    ).returncode
