"""Actual ordinary graph process routes with explicit CPU physical-storage standing."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kamerton_canonical.configuration import WorkloadConfiguration
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    deserialize_report,
    serialize_report,
)
from kamerton_canonical.tensorpack import (
    encode_tensor_records,
    tensorpack_inventory,
)
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT
from optimizer.state.optimizer_state_test_support import optimizer_configuration

from kamerton_jax._internal import jax_backend, ordinary_runtime
from kamerton_jax.configuration import serialize_configuration
from kamerton_jax.runner.__main__ import execute_ordinary_operation, main
from kamerton_jax.runner._ordinary_admission import ORDINARY_BUDGET
from kamerton_jax.runner._ordinary_graph import tensor_records
from kamerton_jax.runner.graph.ordinary_cache_consumer import execute_cache_consumer
from kamerton_jax.runner.graph.ordinary_forward import (
    execute_ordinary_backward,
    execute_ordinary_forward,
)
from kamerton_jax.runner.training.ordinary_training import execute_ordinary_training
from kamerton_jax.tensorpack import TensorDType, TensorPackFormatError, TensorRecord
from runner.test_current_ordinary_init import _document


def _standing(monkeypatch: pytest.MonkeyPatch) -> None:
    original = jax_backend._require_canonical_storage

    def cpu_storage(
        array: jax.Array, strides: tuple[int, ...], pointer: int, kind: str, ordinal: int
    ) -> None:
        if kind == "kDLCPU" and array.dtype == jnp.dtype("bfloat16"):
            # JAX CPU BF16 lacks Python buffer support. This explicit physical-boundary
            # double authenticates its host uint16 layout; it is never GPU evidence.
            host = np.asarray(array).view(np.uint16)
            assert host.flags.c_contiguous and pointer > 0 and ordinal == 0
            assert host.strides == tuple(item * 2 for item in strides)
            return
        original(array, strides, pointer, kind, ordinal)

    monkeypatch.setattr(jax_backend, "_require_canonical_storage", cpu_storage)
    monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
    monkeypatch.setattr(
        ordinary_runtime,
        "create_device_anchor",
        lambda: jax_backend.admit_host_array(np.empty((1,), dtype=np.float32)),
    )


def _execute_host_source(
    document: dict[str, Any], directory: Path, report_path: Path
) -> EngineReport:
    """Retain BF16 CPU-standing source controls without claiming GPU qualification.

    FP32 still exercises public dispatch. BF16 uses the same existing owned executor
    and authenticated inputs; explicit CPU storage standing is not GPU qualification.
    """
    payload = json.dumps(document).encode()
    if document["requested_execution"]["compute_dtype"] != "bf16":
        return execute_ordinary_operation(payload, directory, report_path)
    executors = {
        "forward": execute_ordinary_forward,
        "backward": execute_ordinary_backward,
        "backward-from-cache": execute_cache_consumer,
        "dump-activations": execute_cache_consumer,
        "train-step": execute_ordinary_training,
        "train": execute_ordinary_training,
    }
    return executors[document["verb"]](payload, directory, report_path)


def _reference(directory: Path, name: str, values: np.ndarray) -> dict[str, str]:
    dtype = TensorDType.UINT32 if values.dtype == np.dtype("uint32") else TensorDType.FP32
    payload = encode_tensor_records(
        (TensorRecord(name=name, dtype=dtype, shape=values.shape, payload=values.tobytes()),),
        ORDINARY_BUDGET,
    )
    path = directory / f"{name}.tpk"
    path.write_bytes(payload)
    return {
        "name": name,
        "contract_id": TENSORPACK_FORMAT[0],
        "media_type": TENSORPACK_FORMAT[1],
        "path": path.name,
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _graph_document(
    directory: Path,
    verb: str,
    loss: Literal["mean_squared_error", "softmax_cross_entropy"] | None,
    compute: Literal["fp32", "bf16"] = "fp32",
) -> dict[str, Any]:
    initial = execute_ordinary_operation(
        json.dumps(_document(directory, None)).encode(),
        directory,
        directory / "outputs/init-report.json",
    )
    assert initial.exit_code == 0
    parameters = replace(initial.outputs[0], name="parameters")
    configuration = replace(
        optimizer_configuration("adamw32"),
        optimizer_configuration=None,
        workload_configuration=WorkloadConfiguration(batch_size=2, loss_identity=loss),
    )
    configuration = replace(
        configuration,
        execution_configuration=replace(
            configuration.execution_configuration,
            compute_dtype=compute,
            storage_dtype=compute,
            configuration_id="jax_grad",
        ),
    )
    inputs = [
        asdict(parameters),
        _reference(directory, "input", np.array([[0.25, -0.125], [0.5, 0.25]], dtype="<f4")),
    ]
    if loss is not None:
        target = (
            np.array([0, 1], dtype="<u4")
            if loss == "softmax_cross_entropy"
            else np.full((2, 2), 0.125, dtype="<f4")
        )
        inputs.append(_reference(directory, "target", target))
    names = (
        ("backward_output", "gradient_snapshot")
        if verb == "backward"
        else (("output",) if loss is None else ("output", "loss"))
    )
    return {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": "current_jax_graph",
        "verb": verb,
        "output_directory": "graph-outputs",
        "requested_execution": asdict(configuration.execution_configuration),
        "allow_substitution": False,
        "configuration": json.loads(serialize_configuration(configuration)),
        "inputs": inputs,
        "expected_outputs": [
            {
                "name": name,
                "contract_id": TENSORPACK_FORMAT[0],
                "media_type": TENSORPACK_FORMAT[1],
                "path": f"graph-outputs/{name}.tpk",
            }
            for name in names
        ],
    }


class WhenOrdinaryGraphProcessExecutes:
    @pytest.mark.parametrize(
        "verb",
        ("forward", "backward"),
        ids=(
            "forward",
            "backward",
        ),
    )
    @pytest.mark.parametrize(
        "loss",
        ("mean_squared_error", "softmax_cross_entropy"),
        ids=(
            "mean_squared_error",
            "softmax_cross_entropy",
        ),
    )
    @pytest.mark.parametrize(
        "compute",
        ("fp32", "bf16"),
        ids=(
            "fp32",
            "bf16",
        ),
    )
    def should_publish_bound_graph_artifacts_when_actual_dispatch_finishes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        verb: str,
        loss: Literal["mean_squared_error", "softmax_cross_entropy"],
        compute: Literal["fp32", "bf16"],
    ) -> None:
        # Given: actual ordinary init bytes and explicit CPU physical-storage standing only
        _standing(monkeypatch)
        document = _graph_document(tmp_path, verb, loss, compute)
        source = tmp_path / "request.json"
        source.write_bytes(json.dumps(document).encode())
        report_path = tmp_path / "graph-outputs/report.json"

        # When: FP32 uses public dispatch; BF16 tests only the retained private executor.
        # Precision dispatch is separately controlled by preview-offering tests.
        if compute == "bf16":
            executor = execute_ordinary_forward if verb == "forward" else execute_ordinary_backward
            exit_code: int = executor(source.read_bytes(), tmp_path, report_path).exit_code
        else:
            exit_code = main([verb, "--request", str(source), "--report", str(report_path)])

        # Then: artifacts authenticate and identify the preview source, not qualification.
        assert exit_code == 0, report_path.read_text()
        report = deserialize_report(report_path.read_bytes())
        assert serialize_report(report) == report_path.read_bytes()
        assert len(report.outputs) == 2
        for reference in report.outputs:
            payload = (tmp_path / reference.path).read_bytes()
            assert len(payload) == int(reference.byte_count)
            assert hashlib.sha256(payload).hexdigest() == reference.sha256
            records = tensor_records(payload, reference.sha256)
            if reference.name == "output":
                assert records[0].dtype is (
                    TensorDType.BF16 if compute == "bf16" else TensorDType.FP32
                )
            if reference.name == "backward_output":
                assert {item.name for item in records} == {"loss", "input_gradient"}
        wire = json.loads(report_path.read_bytes())
        snapshots = wire["provenance"]["snapshots"]
        if verb == "forward":
            assert not snapshots
        else:
            assert len(snapshots) == 1
            snapshot = snapshots[0]
            assert snapshot["producer_identity"]["implementation"] == {
                "projection_id": "python",
                "family_id": "python_jax",
                "engine_id": "python_jax",
                "registered": True,
            }
            assert snapshot["parameter_generation_id"] == snapshot["parameter_fingerprint_sha256"]
            assert snapshot["snapshot_identity"]["producer_verb"] == "backward"
            assert (
                snapshot["input_artifact_identities"][0]["sha256"]
                == document["inputs"][1]["sha256"]
            )

    def should_publish_no_loss_when_forward_has_null_loss_identity(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a forward-only graph workload without a target
        _standing(monkeypatch)
        document = _graph_document(tmp_path, "forward", None)

        # When: the owned source consumes it
        report = execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "graph-outputs/report.json"
        )

        # Then: the closed output set contains only the graph result
        assert report.exit_code == 0 and tuple(item.name for item in report.outputs) == ("output",)

    @pytest.mark.parametrize(
        "tampering",
        ("bytes", "shape", "nonfinite", "producer"),
        ids=(
            "bytes",
            "shape",
            "nonfinite",
            "producer",
        ),
    )
    def should_refuse_before_allocation_when_input_or_generation_authority_is_invalid(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tampering: str
    ) -> None:
        # Given: authentic artifacts altered independently in one authority dimension
        _standing(monkeypatch)
        document = _graph_document(tmp_path, "forward", "mean_squared_error")
        inputs = document["inputs"]
        assert isinstance(inputs, list)
        if tampering == "bytes":
            (tmp_path / "input.tpk").write_bytes(b"tampered")
        elif tampering == "shape":
            inputs[1] = _reference(tmp_path, "input", np.zeros((2, 3), dtype="<f4"))
        elif tampering == "nonfinite":
            inputs[1] = _reference(tmp_path, "input", np.full((2, 2), np.inf, dtype="<f4"))
        else:
            payload = b"{}"
            (tmp_path / "producer.json").write_bytes(payload)
            inputs.append(
                {
                    "name": "parameter_state_report",
                    "contract_id": "kamerton:engine_protocol:1.0",
                    "media_type": "application/json",
                    "path": "producer.json",
                    "byte_count": str(len(payload)),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        monkeypatch.setattr(
            ordinary_runtime, "create_device_anchor", lambda: pytest.fail("invalid graph allocated")
        )

        # When: all artifact and producer authority is checked before native materialization
        report = execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "graph-outputs/report.json"
        )

        # Then: no fallback to bare parameter bytes or partial success artifacts is possible
        assert (
            report.exit_code == {"bytes": 4, "shape": 2, "nonfinite": 3, "producer": 4}[tampering]
        )
        assert not report.outputs
        assert tuple(item.name for item in (tmp_path / "graph-outputs").iterdir()) == (
            "report.json",
        )


class WhenTheDesignatedCodecProjectsPhysicalExtents:
    def should_authenticate_inventory_when_whole_record_bytes_are_valid(
        self,
    ) -> None:
        # Given: two distinct metadata ranks with exact little-endian immutable payloads
        records = (
            TensorRecord(name="a", dtype=TensorDType.FP32, shape=(), payload=b"\0" * 4),
            TensorRecord(name="b", dtype=TensorDType.UINT32, shape=(2,), payload=b"\1\0\0\0" * 2),
        )
        payload = encode_tensor_records(records, ORDINARY_BUDGET)

        # When: the retained extent projection is captured during the existing full codec read
        inventory = tensorpack_inventory(
            payload, hashlib.sha256(payload).hexdigest(), ORDINARY_BUDGET
        )

        # Then: only actual authenticated offsets become visible, with no alternate byte grammar
        assert tuple(item.name for item in inventory) == ("a", "b")
        for actual, extent in zip(records, inventory, strict=True):
            assert extent.dtype_code == actual.dtype.code and extent.shape == actual.shape
            assert (
                payload[
                    extent.payload_offset_bytes : extent.payload_offset_bytes
                    + extent.payload_byte_count
                ]
                == actual.payload
            )
        corrupted = payload[:-1] + bytes([payload[-1] ^ 1])
        with pytest.raises(TensorPackFormatError, match="CRC"):
            tensorpack_inventory(corrupted, hashlib.sha256(corrupted).hexdigest(), ORDINARY_BUDGET)
