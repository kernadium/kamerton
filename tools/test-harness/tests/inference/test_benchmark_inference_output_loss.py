"""Final-prefix diagnostic loss uses actual retained output, never another prediction."""

from __future__ import annotations

import struct
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_output_loss import (
    final_output_loss,
    retain_final_output,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
    tensorpack_extent,
)


def _pack(name: str, dtype: TensorDType, values: bytes) -> bytes:
    file_bytes, count, payload_bytes = tensorpack_extent(((name, dtype.byte_count, (2, 2)),))
    budget = TensorPackResourceBudget(
        maximum_file_byte_count=file_bytes,
        maximum_tensor_count=count,
        maximum_total_payload_byte_count=payload_bytes,
    )
    return encode_tensor_records(
        (TensorRecord(name=name, dtype=dtype, shape=(2, 2), payload=values),), budget
    )


def _execution(dtype: str) -> JsonObject:
    # Explicit backend-free reference configuration, not an engine/route claim.
    return {
        "engine_id": "none",
        "backend_id": "none",
        "provider_id": "none",
        "configuration_id": "test_only_inference_output_loss",
        "target_id": "none",
        "device_id": "none",
        "master_dtype": "fp32",
        "compute_dtype": dtype,
        "accumulation_dtype": "fp32",
        "storage_dtype": dtype,
        "materialization_permission": "forbid",
    }


def _fixture(
    store: FileStore, dtype: str, count: int, *, sample_name: str = "sample"
) -> tuple[Path, Path, JsonObject]:
    original = load_json(
        Path(__file__).resolve().parents[4]
        / "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json",
        "loss-only test shape",
    )
    targets = tuple(
        _pack("target", TensorDType.FP32, struct.pack("<f", (index + 1) / 4) * 4)
        for index in range(4)
    )
    references: tuple[JsonObject, ...] = tuple(
        {"path": f"target_{index}", "byte_count": len(payload), "sha256": sha256_bytes(payload)}
        for index, payload in enumerate(targets)
    )
    profile: JsonObject = {
        "model_configuration": original["model_configuration"],
        "workload_configuration": original["workload_configuration"],
        "optimizer_configuration": None,
        "steps": [
            {
                "target": references[index % 4],
                "input": {
                    "path": f"input_{index % 4}",
                    "byte_count": len(
                        _pack("input", TensorDType.FP32, struct.pack("<f", (index % 4 + 1) / 8) * 4)
                    ),
                    "sha256": sha256_bytes(
                        _pack("input", TensorDType.FP32, struct.pack("<f", (index % 4 + 1) / 8) * 4)
                    ),
                },
            }
            for index in range(20)
        ],
    }
    bundle = store.create_directory(Path("work/cell"))
    sample = store.create_directory(Path("work/cell/samples") / sample_name / "outputs").parent
    payload = _pack(
        "output",
        TensorDType.BF16 if dtype == "bf16" else TensorDType.FP32,
        struct.pack("<H", 0x3FC0) * 4 if dtype == "bf16" else struct.pack("<f", 1.5) * 4,
    )
    store.create_once_bytes(sample / "outputs/output", payload)
    store.create_once_bytes(sample / "loss-target", targets[(count - 1) % 4])
    store.create_once_json(
        sample / "outputs/report.json",
        {
            "status": "success",
            "outputs": [
                {
                    "name": "output",
                    "path": "outputs/output",
                    "byte_count": str(len(payload)),
                    "sha256": sha256_bytes(payload),
                }
            ],
        },
    )
    return bundle, sample, profile


@pytest.mark.parametrize(
    "dtype, count, expected",
    (
        pytest.param("fp32", 7, 0.5625, id="fp32-last-target-two"),
        pytest.param("bf16", 7, 0.5625, id="bf16-last-target-two"),
        pytest.param("fp32", 10, 1.0, id="fp32-last-target-one"),
        pytest.param("bf16", 10, 1.0, id="bf16-last-target-one"),
    ),
)
def test_should_evaluate_actual_final_output_when_prefix_ends_within_cycle(
    tmp_path: Path, dtype: str, count: int, expected: float
) -> None:
    # Given: Real stored output1.5 and four distinct targets, not a prediction/gradient helper.
    with closing(FileStore(tmp_path / "store")) as store:
        bundle, sample, profile = _fixture(store, dtype, count)
        execution = _execution(dtype)

        # When: Retained ordinary output reaches the existing loss-only math after STOP.
        retain_final_output(store, bundle, sample, profile, execution)
        result = final_output_loss(bundle, sample, profile, execution, count)

        # Then: Loss is final-prefix only; both operands are authenticated and replayable.
        assert result["value"] == expected
        assert result["final_ordinal"] == count - 1
        assert result["timing_scope"] == "after_forward_clock_stop"
        assert (sample / "loss-output").read_bytes() == (sample / "outputs/output").read_bytes()
        assert result == final_output_loss(bundle, sample, profile, execution, count)


def test_should_preserve_typed_cause_when_target_member_is_wrong(tmp_path: Path) -> None:
    # Given: The retained target bytes are from the wrong member of the cycle.
    with closing(FileStore(tmp_path / "store")) as store:
        bundle, sample, profile = _fixture(store, "fp32", 7)
        retain_final_output(store, bundle, sample, profile, _execution("fp32"))
        (sample / "loss-target").write_bytes(
            _pack("target", TensorDType.FP32, struct.pack("<f", 0.25) * 4)
        )

        # When: Final loss authenticates target[(count-1)%K], rather than whichever file exists.
        with pytest.raises(BenchmarkError) as failure:
            final_output_loss(bundle, sample, profile, _execution("fp32"), 7)

        # Then: The underlying container/hash failure remains available and no scalar is fabricated.
        assert failure.value.code == "BENCH_INFERENCE_LOSS"
        assert failure.value.__cause__ is not None


def test_should_refuse_before_copy_when_output_exceeds_model_extent(tmp_path: Path) -> None:
    # Given: A report points to actual bytes larger than this admitted output shape permits.
    with closing(FileStore(tmp_path / "store")) as store:
        bundle, sample, profile = _fixture(store, "fp32", 7)
        payload = (sample / "outputs/output").read_bytes() + bytes(4096)
        (sample / "outputs/output").write_bytes(payload)
        report = load_json(sample / "outputs/report.json", "test report")
        output = require_object(require_array(report["outputs"], "outputs")[0], "output")
        output.update(byte_count=str(len(payload)), sha256=sha256_bytes(payload))
        (sample / "outputs/report.json").write_bytes(canonical_json_bytes(report))

        # When: Retention checks a model-derived bound, not a caller-supplied allocation limit.
        with pytest.raises(BenchmarkError, match="shape-derived extent"):
            retain_final_output(store, bundle, sample, profile, _execution("fp32"))

        # Then: No duplicate oversized retained output was created.
        assert not (sample / "loss-output").exists()
