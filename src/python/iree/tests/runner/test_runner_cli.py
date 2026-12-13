"""Protocol verbs, --session transport, direct bundle CLI, and refusals for kamerton_iree."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rfc8785
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    WorkloadConfiguration,
    serialize_configuration,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensor_records
from kamerton_python_shared.graph.forward_sequence import (
    FORWARD_CONTROL_ROLE,
    FORWARD_CONTROL_SCHEMA,
)
from kamerton_python_shared.source_identity import (
    git_output,
    producer_source_metadata,
    producer_source_paths,
)

import kamerton_iree.runner
from kamerton_iree.engine.jax_exported.manifest import MANIFEST_SCHEMA
from kamerton_iree.kernels import execution_target
from kamerton_iree.runner.__main__ import main
from kamerton_iree.runner.ordinary_identity import _ROOTS
from kamerton_iree.tensorpack import GRAPH_RESOURCE_BUDGET

SOURCE_ROOT = Path(__file__).resolve().parents[5]

_ADD_STABLEHLO_MLIR = """module @add_probe {
  func.func public @main(
      %left: tensor<2x3xf32>, %right: tensor<2x3xf32>
  ) -> (tensor<2x3xf32>, tensor<i1>) {
    %sum = stablehlo.add %left, %right : tensor<2x3xf32>
    %ok = stablehlo.constant dense<true> : tensor<i1>
    return %sum, %ok : tensor<2x3xf32>, tensor<i1>
  }
}
"""

_CPU_EXECUTION: dict[str, str] = {
    "engine_id": "python_iree",
    "backend_id": "llvm_cpu",
    "provider_id": "iree_local_task",
    "configuration_id": "python_iree_test",
    "target_id": "cpu",
    "device_id": "cpu",
    "master_dtype": "fp32",
    "compute_dtype": "bf16",
    "accumulation_dtype": "fp32",
    "storage_dtype": "bf16",
    "materialization_permission": "none",
}


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    paths = [
        str(SOURCE_ROOT / "src/python/iree/src"),
        str(SOURCE_ROOT / "src/python/shared/src"),
        str(SOURCE_ROOT / "canonical-reference/src"),
        str(SOURCE_ROOT / "tools/test-harness/src"),
    ]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _write_file(base: Path, rel: str, payload: bytes) -> dict[str, str]:
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "path": rel,
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _tensorpack_bytes(name: str, array: np.ndarray[Any, Any], dtype: TensorDType) -> bytes:
    raw = (
        np.ascontiguousarray(array, dtype="<f4").tobytes("C")
        if dtype is TensorDType.FP32
        else np.ascontiguousarray(array, dtype="<u4").tobytes("C")
    )
    record = TensorRecord(
        name=name, dtype=dtype, shape=tuple(int(dim) for dim in array.shape), payload=raw
    )
    return encode_tensor_records((record,), GRAPH_RESOURCE_BUDGET)


def _write_valid_bundle(bundle_dir: Path) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    forward_bytes = _ADD_STABLEHLO_MLIR.encode("utf-8")
    (bundle_dir / "forward.mlir").write_bytes(forward_bytes)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "configuration_sha256": "a" * 64,
        "compute_dtype": "fp32",
        "loss_identity": None,
        "batch_size": 2,
        "parameter_names": ["weight"],
        "forward_leaf_names": ["activation_cache.output_projection"],
        "forward_leaf_dtypes": ["fp32"],
        "forward": {
            "module_id": "forward",
            "mlir_filename": "forward.mlir",
            "module_name": "add_probe",
            "entry_name": "main",
            "stablehlo_sha256": hashlib.sha256(forward_bytes).hexdigest(),
            "needs_f64": False,
            "input_names": ["weight", "input_tensor"],
            "output_names": ["activation_cache.output_projection", "finite"],
        },
        "loss": None,
        "backward": None,
        "optimizer_variant": None,
        "cohort_count": None,
        "first_beta_product_name": None,
        "second_beta_product_name": None,
        "optimizer_advance": None,
        "optimizer_parameters": [],
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle_dir


def _run_protocol(verb: str, request_path: Path, report_path: Path) -> tuple[int, dict[str, Any]]:
    execution_target._SELECTION.current = None
    captured_stdout = StringIO()
    try:
        with redirect_stdout(captured_stdout):
            returncode = main([verb, "--request", str(request_path), "--report", str(report_path)])
    finally:
        execution_target._SELECTION.current = None
    assert captured_stdout.getvalue() == "", captured_stdout.getvalue()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return returncode, report


def _protocol_request(request_id: str, verb: str, **overrides: object) -> bytes:
    document: dict[str, Any] = {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": request_id,
        "verb": verb,
        "requested_execution": _CPU_EXECUTION,
        "allow_substitution": False,
        "configuration": None,
        "inputs": [],
        "output_directory": "outputs",
        "expected_outputs": [],
    }
    document.update(overrides)
    return rfc8785.dumps(cast(Any, document))


def _small_config(*, with_loss: bool, with_optimizer: bool) -> dict[str, Any]:
    record = ConfigurationRecord(
        contract_id="kamerton:configuration:1.0",
        execution_configuration=ExecutionConfiguration(**cast(Any, _CPU_EXECUTION)),
        model_configuration=ModelConfiguration(
            input_width=4,
            model_width=4,
            intermediate_width=4,
            block_count=1,
            output_width=2,
            output_bias=False,
            rms_epsilon=1.0e-5,
        ),
        optimizer_configuration=(
            OptimizerConfiguration(
                optimizer_variant="adamw32",
                learning_rate=1.0e-3,
                beta_one=0.9,
                beta_two=0.999,
                optimizer_epsilon=1.0e-8,
                weight_decay=0.01,
                variant_payload=OptimizerVariantPayload(),
            )
            if with_optimizer
            else None
        ),
        workload_configuration=(
            WorkloadConfiguration(
                batch_size=2, loss_identity="mean_squared_error" if with_loss else None
            )
            if with_loss or not with_optimizer
            else None
        ),
    )
    return cast(dict[str, Any], json.loads(serialize_configuration(record).decode("utf-8")))


def test_should_validate_and_compile_bundle_when_runner_cli_invokes_local_task(
    tmp_path: Path,
) -> None:
    # Given: a valid exported StableHLO bundle directory on local disk.
    bundle_dir = _write_valid_bundle(tmp_path / "bundle")
    # When: kamerton_iree.runner.__main__.main loads and compiles for local_task.
    load_exit = main(["--bundle-dir", str(bundle_dir)])
    compile_exit = main(["--bundle-dir", str(bundle_dir), "--route", "local_task", "--compile"])
    # Then: both load-only and local_task compilation succeed with zero exit code.
    assert kamerton_iree.runner.__all__ == []
    assert load_exit == 0
    assert compile_exit == 0


def test_should_refuse_missing_tampered_or_unknown_route_when_bundle_cli_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a valid bundle beside missing, tampered, and unsupported-route controls.
    bundle_dir = _write_valid_bundle(tmp_path / "valid_bundle")
    valid_two = _write_valid_bundle(tmp_path / "route_bundle")
    assert main(["--bundle-dir", str(bundle_dir)]) == 0
    (bundle_dir / "forward.mlir").write_text(_ADD_STABLEHLO_MLIR + "\n// tampered\n")

    # When: invoking the bundle CLI on absent, tampered, and unsupported-route inputs.
    with pytest.raises(ValueError, match="bundle directory is missing") as absent_err:
        main(["--bundle-dir", str(tmp_path / "absent_bundle")])
    with pytest.raises(ValueError, match="exported MLIR digest mismatch") as tampered_err:
        main(["--bundle-dir", str(bundle_dir)])
    with pytest.raises(SystemExit) as exited:
        main(["--bundle-dir", str(valid_two), "--route", "unknown_backend_a"])

    # Then: every invalid invocation fails closed with its exact refusal reason.
    assert "bundle directory is missing" in str(absent_err.value)
    assert "exported MLIR digest mismatch" in str(tampered_err.value)
    assert exited.value.code == 2
    assert "invalid choice: 'unknown_backend_a'" in capsys.readouterr().err


def test_should_publish_capabilities_over_protocol_cli_when_cpu_route_runs(tmp_path: Path) -> None:
    # Given: a PROTOCOL-001 capabilities request for the python_iree CPU local-task route.
    req_dir = tmp_path / "cap"
    req_dir.mkdir()
    request_path = req_dir / "request.json"
    request_path.write_bytes(
        _protocol_request(
            "cap-cpu-001",
            "capabilities",
            expected_outputs=[
                {
                    "name": "capability_evidence",
                    "path": "outputs/capability-evidence.json",
                    "contract_id": "kamerton:engine_protocol:1.0",
                    "media_type": "application/json",
                }
            ],
        )
    )
    report_path = req_dir / "outputs/report.json"

    # When: the runner executes `python -m kamerton_iree.runner capabilities`.
    rc, report = _run_protocol("capabilities", request_path, report_path)

    # Then: report succeeds, publishes capability_evidence, and proves live BF16 resident forward.
    assert rc == 0, report
    assert report["status"] == "success"
    assert report["exit_code"] == 0
    assert (req_dir / "outputs/capability-evidence.json").is_file()
    caps = report["capabilities"]
    assert caps["device_rows"][0]["backend_id"] == "llvm_cpu"
    target_pred = next(
        row
        for row in caps["predicate_rows"]
        if row["predicate_id"].endswith(".target_identity_observed")
    )
    assert target_pred["predicate_value"] is True
    cpu_bf16 = next(
        row
        for row in caps["resident_forward_sequence"]
        if row["resolved_execution"]["backend_id"] == "llvm_cpu"
        and row["resolved_execution"]["compute_dtype"] == "bf16"
    )
    assert cpu_bf16["status"] == "implemented"


def _run_init_fixture(
    tmp_path: Path,
    *,
    name: str = "init",
    seed: str = "0x0000000000000042",
) -> Path:
    init_dir = tmp_path / name
    init_dir.mkdir()
    seed_meta = _write_file(init_dir, "seed.json", f'{{"parameter_seed":"{seed}"}}'.encode("ascii"))
    init_req_path = init_dir / "request.json"
    init_req_path.write_bytes(
        _protocol_request(
            f"{name}-001",
            "init",
            configuration=_small_config(with_loss=False, with_optimizer=True),
            inputs=[
                {
                    "name": "initialization_input",
                    "contract_id": "kamerton:engine_protocol:1.0",
                    "media_type": "application/json",
                    **seed_meta,
                }
            ],
            expected_outputs=[
                {
                    "name": "initial_parameters",
                    "path": "outputs/params.tpk",
                    "contract_id": "kamerton:tensorpack:1.0",
                    "media_type": "application/vnd.kamerton.tensorpack.v1",
                },
                {
                    "name": "initialization_record",
                    "path": "outputs/init-record.json",
                    "contract_id": "kamerton:initialization:1.0",
                    "media_type": "application/json",
                },
                {
                    "name": "initial_optimizer_state",
                    "path": "outputs/opt-state.json",
                    "contract_id": "kamerton:optimizer_state:1.0",
                    "media_type": "application/json",
                },
                {
                    "name": "initial_optimizer_state_tensorpack",
                    "path": "outputs/opt-state.tpk",
                    "contract_id": "kamerton:tensorpack:1.0",
                    "media_type": "application/vnd.kamerton.tensorpack.v1",
                },
                {
                    "name": "initial_neuron_reset_ledger",
                    "path": "outputs/ledger.json",
                    "contract_id": "kamerton:optimizer_state:1.0",
                    "media_type": "application/json",
                },
            ],
        )
    )
    rc, init_report = _run_protocol("init", init_req_path, init_dir / "outputs/report.json")
    assert rc == 0, init_report
    assert init_report["status"] == "success"
    return init_dir


def _write_forward_session_request(init_dir: Path, fwd_dir: Path) -> Path:
    fwd_dir.mkdir()
    params_meta = _write_file(fwd_dir, "params.tpk", (init_dir / "outputs/params.tpk").read_bytes())
    batch0 = _write_file(
        fwd_dir,
        "in0.tpk",
        _tensorpack_bytes("input", np.full((2, 4), 0.25, dtype=np.float32), TensorDType.FP32),
    )
    batch1 = _write_file(
        fwd_dir,
        "in1.tpk",
        _tensorpack_bytes("input", np.full((2, 4), -0.5, dtype=np.float32), TensorDType.FP32),
    )
    control_payload = rfc8785.dumps({"schema": FORWARD_CONTROL_SCHEMA, "forward_count": 3})
    control_meta = _write_file(fwd_dir, FORWARD_CONTROL_ROLE + ".json", control_payload)
    tpk = {
        "contract_id": "kamerton:tensorpack:1.0",
        "media_type": "application/vnd.kamerton.tensorpack.v1",
    }
    fwd_req_bytes = _protocol_request(
        "fwd-session-001",
        "forward",
        configuration=_small_config(with_loss=False, with_optimizer=False),
        inputs=[
            {"name": "parameters", **tpk, **params_meta},
            {
                "name": FORWARD_CONTROL_ROLE,
                "contract_id": "kamerton:engine_protocol:1.0",
                "media_type": "application/json",
                **control_meta,
            },
            {"name": "step_00000000_input", **tpk, **batch0},
            {"name": "step_00000001_input", **tpk, **batch1},
        ],
        expected_outputs=[{"name": "output", "path": "outputs/output.tpk", **tpk}],
    )
    fwd_req_path = fwd_dir / "request.json"
    fwd_req_path.write_bytes(fwd_req_bytes)
    return fwd_req_path


def _encode_session_frame(frame: dict[str, object]) -> bytes:
    body = rfc8785.dumps(cast(Any, frame))
    return len(body).to_bytes(4, "big") + body


def _decode_session_frames(raw: bytes) -> list[dict[str, object]]:
    frames: list[dict[str, object]] = []
    offset = 0
    while offset < len(raw):
        size = int.from_bytes(raw[offset : offset + 4], "big")
        offset += 4
        frames.append(cast(dict[str, object], json.loads(raw[offset : offset + size])))
        offset += size
    return frames


def _write_session_source_binding(fwd_dir: Path) -> str:
    source, versions = producer_source_metadata(SOURCE_ROOT, "python_iree", _ROOTS)
    carrier = rfc8785.dumps(
        cast(
            Any,
            {
                "source_commit": source["commit"],
                "source_tree": source["tree"],
                "source_object_format": git_output(
                    SOURCE_ROOT, ["rev-parse", "--show-object-format"]
                ),
                "source_input_paths": list(producer_source_paths(SOURCE_ROOT, "python_iree")),
                **versions.document(),
            },
        )
    )
    (fwd_dir / "source-binding.json").write_bytes(carrier)
    ref = {
        "path": "source-binding.json",
        "byte_count": len(carrier),
        "sha256": hashlib.sha256(carrier).hexdigest(),
    }
    return rfc8785.dumps(cast(Any, ref)).decode("ascii")


def test_should_execute_init_and_forward_session_when_protocol_runs(tmp_path: Path) -> None:
    # Given: initialized parameters and a forward_sequence_control request on CPU local-task.
    init_dir = _run_init_fixture(tmp_path)
    fwd_dir = (tmp_path / "fwd_session").resolve()
    fwd_req_path = _write_forward_session_request(init_dir, fwd_dir)
    binding_ref = _write_session_source_binding(fwd_dir)
    request_obj = json.loads(fwd_req_path.read_bytes())

    # When: driving `forward --session` over binary RFC 8785 frames (open/run/run/finish).
    session_id = "0123456789abcdef0123456789abcdef"
    wire_input = b"".join(
        (
            _encode_session_frame(
                {
                    "kind": "open",
                    "request": request_obj,
                    "sequence": 0,
                    "session_id": session_id,
                    "session_work_limit": 3,
                }
            ),
            _encode_session_frame({"kind": "run", "sequence": 1, "work_count": 1}),
            _encode_session_frame({"kind": "run", "sequence": 2, "work_count": 2}),
            _encode_session_frame({"kind": "finish", "sequence": 3}),
        )
    )
    session_env = {**_subprocess_env(), "KAMERTON_SOURCE_BINDING_REFERENCE": binding_ref}
    fwd_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "kamerton_iree.runner",
            "forward",
            "--session",
            "--report",
            str(fwd_dir / "outputs/report.json"),
        ],
        cwd=fwd_dir,
        input=wire_input,
        env=session_env,
        capture_output=True,
        timeout=180,
        check=False,
    )

    # Then: session returns ready/completed/completed/finished and publishes output.tpk + report.
    assert fwd_proc.returncode == 0, (fwd_proc.stdout, fwd_proc.stderr)
    responses = _decode_session_frames(fwd_proc.stdout)
    assert [frame["kind"] for frame in responses] == ["ready", "completed", "completed", "finished"]
    assert responses[1]["completed_total_work"] == 1
    assert responses[2]["completed_total_work"] == 3
    assert responses[3]["completed_total_work"] == 3
    fwd_report = json.loads((fwd_dir / "outputs/report.json").read_text(encoding="utf-8"))
    assert fwd_report["status"] == "success"
    assert (fwd_dir / "outputs/output.tpk").is_file()


def test_should_refuse_fp16_and_report_unimplemented_verbs_when_protocol_runs(
    tmp_path: Path,
) -> None:
    # Given: an FP16 capability request and an inspect request beside valid structure.
    fp16_dir = tmp_path / "fp16"
    fp16_dir.mkdir()
    fp16_req = fp16_dir / "request.json"
    fp16_req.write_bytes(
        _protocol_request(
            "fp16-refusal",
            "capabilities",
            requested_execution={
                **_CPU_EXECUTION,
                "compute_dtype": "fp16",
                "storage_dtype": "fp16",
            },
            expected_outputs=[
                {
                    "name": "capability_evidence",
                    "path": "outputs/cap.json",
                    "contract_id": "kamerton:engine_protocol:1.0",
                    "media_type": "application/json",
                }
            ],
        )
    )
    unimplemented_results: list[tuple[int, dict[str, Any]]] = []
    # When: executing FP16 and unimplemented verbs through kamerton_iree.runner.
    fp16_rc, fp16_report = _run_protocol("capabilities", fp16_req, fp16_dir / "outputs/report.json")
    for verb in ("inspect", "reset-neurons", "dump-activations"):
        verb_dir = tmp_path / verb.replace("-", "_")
        verb_dir.mkdir()
        verb_req = verb_dir / "request.json"
        verb_req.write_bytes(_protocol_request(f"{verb}-001", verb))
        unimplemented_results.append(
            _run_protocol(verb, verb_req, verb_dir / "outputs/report.json")
        )

    # Then: FP16 fails closed (exit 2) and unimplemented verbs return operation_not_implemented.
    assert fp16_rc == 2
    assert fp16_report["status"] == "usage_or_configuration_error"
    assert fp16_report["error"]["reason_code"] == "fp16_not_in_training_recipe"
    for code, report in unimplemented_results:
        assert code == 1 and report["error"]["reason_code"] == "operation_not_implemented"
