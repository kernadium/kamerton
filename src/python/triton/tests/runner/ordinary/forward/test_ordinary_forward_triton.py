"""Actual process/native parity for the bounded authenticated no-cache forward route."""

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    parse_request,
)

from kamerton_triton import engine
from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType, parse_configuration
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.tensorpack import TensorRecord, read_tensor_pack
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)
from tests.runner.ordinary.forward.ordinary_forward_test_support import (
    put_artifact,
    request_document,
)
from tests.runtime.device_observation_test_support import require_observed_device

pytestmark = pytest.mark.rocm


@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize(
    "loss",
    [None, LossIdentity.MEAN_SQUARED_ERROR, LossIdentity.SOFTMAX_CROSS_ENTROPY],
    ids=["output_only", "mse", "softmax"],
)
class WhenTheOrdinaryForwardProcessExecutesOnGpu:
    def should_authenticate_original_artifacts_and_match_native_output_bits(
        self, tmp_path: Path, dtype: NumericDataType, loss: LossIdentity | None
    ) -> None:
        # Given: an observed ROCm device and real request artifacts with distinct source words
        require_observed_device()
        document = request_document(tmp_path, loss=loss, dtype=dtype)
        request = _distinct_operands(document, tmp_path)
        path = tmp_path / "request.json"
        path.write_bytes(request.canonical_json)
        report_path = tmp_path / "outputs/report.json"

        # When: the real process selects ROCm, loads parameters and executes no-cache prediction
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "kamerton_triton.runner",
                "forward",
                "--request",
                str(path),
                "--report",
                str(report_path),
            ],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            capture_output=True,
            timeout=120,
            check=False,
        )

        # Then: current report identities authenticate and payloads exactly equal public native math
        assert process.returncode == 0, (
            process.stdout,
            process.stderr,
            report_path.read_bytes() if report_path.exists() else None,
        )
        assert process.stdout == b""
        references = _authenticate_report(request, report_path.read_bytes())
        expected = _native_prediction(request, tmp_path)
        for reference in references:
            payload = (tmp_path / reference.path).read_bytes()
            assert reference.byte_count == str(len(payload))
            records = read_tensor_pack(payload, reference.sha256, FORWARD_RESOURCE_BUDGET).records
            assert len(records) == 1 and records[0].name == reference.name
            view = expected.output if reference.name == "output" else expected.loss
            assert view is not None
            assert records[0].shape == view.descriptor.shape_dimensions
            assert records[0].element_data_type is view.descriptor.element_dtype
            assert records[0].payload == b"".join(
                bits.to_bytes(view.descriptor.element_dtype.byte_count, "little")
                for bits in torch_backend.iter_tensor_payload_bits(view)
            )
        for original in request.inputs:
            payload = (tmp_path / original.path).read_bytes()
            assert str(len(payload)) == original.byte_count
            assert hashlib.sha256(payload).hexdigest() == original.sha256
        assert {entry.name for entry in (tmp_path / "outputs").iterdir()} == {
            "report.json",
            *(reference.name + ".tpk" for reference in references),
        }


def _distinct_operands(document: dict[str, object], directory: Path) -> ParsedRequest:
    original = parse_request(json.dumps(document).encode())
    references: list[dict[str, str]] = []
    for reference in original.inputs:
        payload = (directory / reference.path).read_bytes()
        records = read_tensor_pack(payload, reference.sha256, FORWARD_RESOURCE_BUDGET).records
        changed: list[TensorRecord] = []
        for ordinal, record in enumerate(records):
            data = record.payload
            if record.element_data_type is ElementDataType.FP32:
                count = len(data) // 4
                data = b"".join(
                    struct.pack("<f", ((index + ordinal * 3) % 17 - 8) * 0.0317)
                    for index in range(count)
                )
            changed.append(TensorRecord(record.name, record.element_data_type, record.shape, data))
        references.append(put_artifact(directory, reference.name, tuple(changed)))
    document["inputs"] = references
    return parse_request(json.dumps(document).encode())


def _authenticate_report(
    request: ParsedRequest, payload: bytes
) -> tuple[RequestArtifactReference, ...]:
    decoded = json.loads(payload)
    references = tuple(RequestArtifactReference(**value) for value in decoded["outputs"])
    assert tuple(reference.name for reference in references) == tuple(
        declaration.name for declaration in request.expected_outputs
    )
    for reference, declaration in zip(references, request.expected_outputs, strict=True):
        assert (reference.contract_id, reference.media_type, reference.path) == (
            declaration.contract_id,
            declaration.media_type,
            declaration.path,
        )
    expected = EngineReport(
        contract_id=request.contract_id,
        request_id=request.request_id,
        request_sha256=request.request_sha256,
        verb="forward",
        status="success",
        exit_code=0,
        requested_execution=request.requested_execution,
        resolved_execution=request.requested_execution,
        inputs=request.inputs,
        outputs=references,
        refusal=None,
        error=None,
        capabilities=None,
        provenance=freeze_protocol_json_object(
            {
                "snapshots": [],
                "train_steps": [],
                "selftest": None,
                "update_evidence": None,
                "source_state_configuration_sha256": None,
            }
        ),
    )
    assert payload == serialize_report(expected)
    return references


def _native_prediction(request: ParsedRequest, directory: Path) -> engine.PredictionResult:
    configuration = parse_configuration(
        request.configuration_json,
        expected_byte_count=len(request.configuration_json),
        expected_sha256=hashlib.sha256(request.configuration_json).hexdigest(),
    )
    references = {reference.name: reference for reference in request.inputs}
    reference = references["parameters"]
    payload = (directory / reference.path).read_bytes()
    artifact = engine.authenticate_graph_parameters(configuration, payload, reference.sha256)
    anchor = require_gpu_anchor()
    parameters = engine.load_state(
        configuration, payload, artifact, torch_engine_device(anchor)
    ).parameters
    device = torch_backend.logical_tensor(anchor).device

    def source(name: str) -> TensorView:
        reference = references[name]
        data = (directory / reference.path).read_bytes()
        record = read_tensor_pack(data, reference.sha256, FORWARD_RESOURCE_BUDGET).records[0]
        is_float = record.element_data_type is ElementDataType.FP32
        values = [
            word[0] for word in struct.iter_unpack("<f" if is_float else "<I", record.payload)
        ]
        tensor = torch.tensor(
            values, dtype=torch.float32 if is_float else torch.uint32, device=device
        )
        return torch_backend.admit_contiguous_tensor(tensor.reshape(record.shape))

    return engine.predict(
        configuration,
        parameters,
        source("input"),
        target=None if "target" not in references else source("target"),
        batch_identity="native_process_parity",
    )
