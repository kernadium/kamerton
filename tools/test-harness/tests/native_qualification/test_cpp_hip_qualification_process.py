"""Host-only ordinary capture controls; synthetic children are never GPU evidence."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from kamerton_canonical.diagnostics import native_graph_comparison
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_smoke.process import CapturedStream, ProcessResult, TerminationStage
from native_graph_qualification_comparison import selected_case1b_manifest, selected_sources
from native_graph_qualification_transport import (
    CaseCaptureSelection,
    ProducerBinding,
    load_graph_capture,
    retain_file,
)

from native_qualification import cpp_kokkos_qualification_process
from native_qualification.cpp_hip_qualification_process import (
    CHILD_TIMEOUT_MILLISECONDS,
    MAXIMUM_STREAM_BYTES,
    capture_case1b,
    completed_provider_counts,
    invoke_ordinary,
)

SOURCE_ROOT = Path(native_graph_comparison.__file__).resolve().parents[4]
FIXTURE_ROOT = answer_directory(SOURCE_ROOT, "docs/evidence/goldens/v1")
COMMIT = "1" * 40
TREE = "2" * 40
EXECUTION: JsonObject = {
    "accumulation_dtype": "fp32",
    "backend_id": "rocm_hip",
    "compute_dtype": "bf16",
    "configuration_id": "cpp_hip_rocm_gfx1151_bf16",
    "device_id": "gfx1151",
    "engine_id": "cpp_hip",
    "master_dtype": "fp32",
    "materialization_permission": "forbid",
    "provider_id": "hipblaslt",
    "storage_dtype": "bf16",
    "target_id": "gpu",
}
PROVIDER_ROW = (
    b"diagnostic=hip_bf16_product library=hipblaslt backend=hipblaslt "
    b"kernel=host-control-not-an-actual-algorithm index=0 workspace=0 "
    b"execution=vendor_completed native_matrix_core=false evidence=private_unqualified\n"
)
KOKKOS_EXECUTION: JsonObject = EXECUTION | {
    "engine_id": "cpp_kokkos",
    "backend_id": "kokkos_hip",
    "provider_id": "project_owned_kokkos",
    "configuration_id": "cpp_kokkos_rocm_gfx1151_bf16",
}


def test_should_keep_cpp_capture_profiles_complete_when_mode_selectors_are_absent() -> None:
    # Given: both ordinary family capture profiles, not GPU evidence or new answers.
    fields = {
        "accumulation_dtype",
        "backend_id",
        "compute_dtype",
        "configuration_id",
        "device_id",
        "engine_id",
        "master_dtype",
        "materialization_permission",
        "provider_id",
        "storage_dtype",
        "target_id",
    }
    # When: actual capture admission reads the complete profile.
    # Then: eleven remaining fields retain the same BF16/FP32-state computation.
    for execution in (EXECUTION, KOKKOS_EXECUTION):
        assert set(execution) == fields
        assert execution["master_dtype"] == execution["accumulation_dtype"] == "fp32"
        assert execution["compute_dtype"] == execution["storage_dtype"] == "bf16"
        assert execution["configuration_id"] == f"{execution['engine_id']}_rocm_gfx1151_bf16"


def manifest_reference() -> JsonObject:
    return selected_case1b_manifest(FIXTURE_ROOT, source_root=SOURCE_ROOT)


def stream(payload: bytes, *, truncated: bool = False) -> CapturedStream:
    return CapturedStream(payload, len(payload), sha256_bytes(payload), truncated)


def process(exit_code: int = 0, *, truncated: bool = False) -> ProcessResult:
    return ProcessResult(
        123,
        exit_code,
        None,
        False,
        TerminationStage.NONE,
        1,
        True,
        stream(b""),
        stream(PROVIDER_ROW, truncated=truncated),
        [16, 17],  # Synthetic observed-child metadata, never a GPU execution claim.
    )


def test_should_preserve_logical_sources_when_only_backend_selection_changes(
    native_graph_fixture_root: Path,
) -> None:
    # Given: the authenticated case1b manifest, before any candidate observation.
    selected = manifest_reference()
    # When: mechanical request binding selects the actual declared execution.
    configuration, sources = selected_sources(
        SOURCE_ROOT, native_graph_fixture_root, selected, EXECUTION
    )
    # Then: no expected output or tolerance bytes enter the child source set.
    assert set(sources) == {"parameters", "input", "target"}
    assert configuration["model_configuration"] == {
        "block_count": 2,
        "input_width": 64,
        "intermediate_width": 170,
        "model_width": 64,
        "output_bias": False,
        "output_width": 64,
        "rms_epsilon": 9.5367431640625e-7,
    }
    assert configuration["workload_configuration"] == {
        "batch_size": 4,
        "loss_identity": "softmax_cross_entropy",
    }
    assert configuration["optimizer_configuration"] is None
    assert configuration["execution_configuration"] == EXECUTION
    manifest = parse_json_bytes(
        (FIXTURE_ROOT / require_string(selected["path"], "case path")).read_bytes(), "case1b"
    )
    logical = next(
        row
        for value in require_array(manifest["artifacts"], "artifacts")
        for row in (require_object(value, "artifact"),)
        if row["role"] == "logical_input"
    )
    assert sha256_bytes(sources["input"]) == logical["sha256"]


def test_should_reject_other_case_when_only_case1b_is_authorized() -> None:
    # Given: a request to evaluate a still-gated scenario.
    selected = manifest_reference() | {"sha256": "0" * 64}
    # When: source selection authenticates the requested scenario.
    # Then: it is rejected before loading answers or launching a process.
    with pytest.raises(ValueError, match="only approved case1b"):
        selected_sources(SOURCE_ROOT, FIXTURE_ROOT, selected, EXECUTION)


@pytest.mark.parametrize(
    "exit_code,truncated",
    [
        pytest.param(1, False, id="unsuccessful-child"),
        pytest.param(0, True, id="truncated-child-stream"),
    ],
)
@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("cpp_hip", id="hip-vendor"),
        pytest.param("cpp_kokkos", id="kokkos-project-owned"),
    ],
)
def test_should_retain_failure_when_child_or_complete_stream_control_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exit_code: int,
    truncated: bool,
    engine_id: str,
) -> None:
    # Given: an unsuccessful or truncated synthetic child, not GPU execution.
    monkeypatch.setattr(
        "native_graph_qualification_transport.run_direct_child",
        lambda *_: process(exit_code, truncated=truncated),
    )
    # When: the ordinary process adapter consumes the synthetic child result.
    # Then: the original terminal/stream is saved; no capture PASS is returned.
    with pytest.raises(ValueError, match=r"child failed|SMOKE_OUTPUT_COMPLETE"):
        invoke = invoke_ordinary
        if engine_id == "cpp_kokkos":
            invoke = cpp_kokkos_qualification_process.invoke_ordinary
        invoke(
            tmp_path,
            Path(f"/host-control/kamerton-engine-{engine_id}"),
            {"verb": "forward"},
            expected_binding=ProducerBinding(COMMIT, TREE, "3" * 64),
        )
    assert (tmp_path / "stderr").read_bytes() == PROVIDER_ROW
    receipt = parse_json_bytes((tmp_path / "process.json").read_bytes(), "host control")
    assert receipt["exit_code"] == exit_code
    assert require_object(receipt["stderr"], "stderr")["truncated"] is truncated
    assert receipt["publishable"] is False
    environment = require_object(receipt["environment"], "environment")
    if engine_id == "cpp_hip":
        assert environment["ROCBLAS_USE_HIPBLASLT"] == "0"
        assert environment["ROCBLAS_USE_HIPBLASLT_BATCHED"] == "0"
        assert environment["ROCBLAS_LAYER"] == "9"
    else:
        assert "ROCBLAS_LAYER" not in environment
    assert environment["HIP_VISIBLE_DEVICES"] == "0"
    assert not (tmp_path / "capture.json").exists()


def _synthetic_producer_identity(
    executable: Path, engine_id: str, executable_sha256: str
) -> JsonObject:
    """Bind the synthetic child to its fixture executable, not GPU evidence."""
    return {
        "implementation": {
            "engine_id": engine_id,
            "family_id": "cpp_hip" if engine_id == "cpp_hip" else "cpp_kokkos",
            "projection_id": "cpp",
            "registered": True,
        },
        "source": {"commit": COMMIT, "tree": TREE},
        "build_artifacts": {
            "files": [
                {
                    "path": str(executable.parent / "compiler-source-inputs.json"),
                    "sha256": "e" * 64,
                },
                {"path": str(executable), "sha256": executable_sha256},
            ]
        },
    }


def _assert_capture_environment(argv: tuple[str, ...], engine_id: str, executable: Path) -> None:
    if engine_id == "cpp_hip":
        assert argv[1:5] == (
            "HIP_VISIBLE_DEVICES=0",
            "ROCBLAS_USE_HIPBLASLT=0",
            "ROCBLAS_USE_HIPBLASLT_BATCHED=0",
            "ROCBLAS_LAYER=9",
        )
    else:
        assert argv[:3] == ("/usr/bin/env", "HIP_VISIBLE_DEVICES=0", str(executable))
        assert not any(value.startswith("ROCBLAS_") for value in argv)


@pytest.mark.parametrize(
    "engine_id,execution",
    [
        pytest.param("cpp_hip", EXECUTION, id="hip-vendor"),
        pytest.param("cpp_kokkos", KOKKOS_EXECUTION, id="kokkos-project-owned"),
    ],
)
def test_should_bind_ordinary_executable_when_two_synthetic_runs_are_captured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native_graph_fixture_root: Path,
    engine_id: str,
    execution: JsonObject,
) -> None:
    # Given: explicitly synthetic children and the real source-artifact custody path.
    executable = tmp_path / f"kamerton-engine-{engine_id}"
    # Executables are not JSON documents; exercise the streaming identity path.
    executable.write_bytes(b"x" * (MAXIMUM_JSON_BYTES + 1))
    digest = sha256_bytes(executable.read_bytes())
    producer = _synthetic_producer_identity(executable, engine_id, digest)
    calls: list[str] = []

    def child(argv: tuple[str, ...], directory: Path, timeout: int, bound: int) -> ProcessResult:
        assert timeout == CHILD_TIMEOUT_MILLISECONDS and bound == MAXIMUM_STREAM_BYTES
        _assert_capture_environment(argv, engine_id, executable)
        request = parse_json_bytes((directory / "request.json").read_bytes(), "host request")
        calls.append(require_string(request["verb"], "verb"))
        outputs: list[JsonValue] = []
        for value in require_array(request["expected_outputs"], "expected outputs"):
            declared = require_object(value, "declaration")
            reference = retain_file(
                directory,
                require_string(declared["path"], "path"),
                b"host-control-" + require_string(declared["name"], "name").encode(),
            )
            outputs.append(declared | reference)
        report: JsonObject = {
            "status": "success",
            "exit_code": 0,
            "request_id": request["request_id"],
            "request_sha256": sha256_bytes(canonical_json_bytes(request)),
            "verb": request["verb"],
            "inputs": request["inputs"],
            "outputs": outputs,
            "requested_execution": execution,
            "resolved_execution": execution,
            "provenance": {"snapshots": [{"producer_identity": producer}]},
        }
        retain_file(directory, "outputs/report.json", canonical_json_bytes(report))
        return process()

    monkeypatch.setattr("native_graph_qualification_transport.run_direct_child", child)
    directory = tmp_path / "capture"
    directory.mkdir()
    # When: the same process/custody adapter runs twice without numerical evaluation.
    capture_process = capture_case1b
    if engine_id == "cpp_kokkos":
        capture_process = cpp_kokkos_qualification_process.capture_case1b
    reference = capture_process(
        directory,
        selection=CaseCaptureSelection(
            SOURCE_ROOT, native_graph_fixture_root, manifest_reference(), execution
        ),
        executable=executable,
        expected_binding=ProducerBinding(COMMIT, TREE, digest),
    )
    capture = load_graph_capture(
        directory,
        expected_index_sha256=require_string(reference["sha256"], "capture digest"),
        expected_binding=ProducerBinding(COMMIT, TREE, digest),
        expected_execution=execution,
    )
    # Then: source/executable custody joins, but nothing claims numerical qualification.
    assert calls == ["forward", "backward-from-cache", "forward", "backward-from-cache"]
    assert capture.runs[0] == capture.runs[1]
    assert capture.index["producer"] == producer
    assert "qualification_complete" not in capture.index
    with pytest.raises(ValueError, match="executable identity differs"):
        load_graph_capture(
            directory,
            expected_index_sha256=require_string(reference["sha256"], "capture digest"),
            expected_binding=ProducerBinding(COMMIT, TREE, "0" * 64),
            expected_execution=execution,
        )


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(b"", id="absent-provider-record"),
        pytest.param(PROVIDER_ROW.replace(b"workspace=0 ", b""), id="missing-workspace"),
        pytest.param(PROVIDER_ROW.replace(b"hipblaslt", b"rocblas"), id="wrong-provider"),
    ],
)
def test_should_reject_record_when_completed_provider_evidence_is_missing(payload: bytes) -> None:
    # Given: absent work or an incomplete/mislabelled synthetic provider row.
    # When: the completed-provider counter examines the incomplete record.
    # Then: it cannot become every-product evidence or a fabricated provider count.
    with pytest.raises(ValueError):
        completed_provider_counts(payload)
