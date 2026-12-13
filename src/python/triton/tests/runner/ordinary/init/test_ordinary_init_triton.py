"""Physical ordinary-init process tests; no CPU storage doubles or tolerance claims."""

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.tensorpack import TensorRecord, read_tensor_pack
from tests.random_number_generation.parameter_initialization_test_support import (
    CROSS_LANGUAGE_BITS,
    CROSS_LANGUAGE_GENERATION_ID,
)
from tests.runner.ordinary.init.ordinary_init_test_support import init_document
from tests.runtime.device_observation_test_support import require_observed_device

pytestmark = pytest.mark.rocm


def _execute_process(directory: Path, document: dict[str, object]) -> dict[str, bytes]:
    request_path = directory / "request.json"
    request_path.write_bytes(json.dumps(document).encode())
    report_path = directory / "outputs/report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_triton.runner",
            "init",
            "--request",
            str(request_path),
            "--report",
            str(report_path),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        timeout=150,
        check=False,
    )
    assert result.returncode == 0, (
        result.stdout,
        result.stderr,
        report_path.read_bytes() if report_path.exists() else None,
    )
    assert result.stdout == result.stderr == b""
    report = json.loads(report_path.read_bytes())
    assert report["status"] == "success" and report["verb"] == "init"
    assert (
        report["requested_execution"]
        == report["resolved_execution"]
        == document["requested_execution"]
    )
    assert report["inputs"] == document["inputs"]
    assert report["provenance"]["source_state_configuration_sha256"] is None
    payloads: dict[str, bytes] = {}
    for reference in report["outputs"]:
        payload = (directory / reference["path"]).read_bytes()
        assert str(len(payload)) == reference["byte_count"]
        assert hashlib.sha256(payload).hexdigest() == reference["sha256"]
        payloads[reference["name"]] = payload
    expected = cast(list[dict[str, str]], document["expected_outputs"])
    assert set(payloads) == {item["name"] for item in expected}
    return payloads


def _records(payload: bytes) -> tuple[TensorRecord, ...]:
    return read_tensor_pack(
        payload, hashlib.sha256(payload).hexdigest(), FORWARD_RESOURCE_BUDGET
    ).records


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(NumericDataType.FP32, id="fp32"),
        pytest.param(NumericDataType.BF16, id="bf16"),
    ],
)
class WhenOrdinaryInitExecutesOnTheObservedDevice:
    @pytest.mark.parametrize(
        "variant",
        [
            pytest.param(None, id="graph-only"),
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid"),
        ],
    )
    def should_publish_exact_parameter_known_answers_and_bound_initial_state(
        self,
        tmp_path: Path,
        dtype: NumericDataType,
        variant: OptimizerVariant | None,
    ) -> None:
        # Given: the actually observed device and a seed-zero ordinary initialization request
        require_observed_device()
        document = init_document(tmp_path, dtype=dtype, variant=variant)

        # When: a fresh executable process runs the real native initialization and serializer
        payloads = _execute_process(tmp_path, document)

        # Then: full parameter known answers and all lineage links are exact, without tolerances
        assert {
            record.name: tuple(word[0] for word in struct.iter_unpack("<I", record.payload))
            for record in _records(payloads["initial_parameters"])
        } == CROSS_LANGUAGE_BITS
        lineage = json.loads(payloads["initialization_record"])
        assert lineage["parameter_generation_id"] == CROSS_LANGUAGE_GENERATION_ID
        assert (
            lineage["parameter_tensorpack"]["sha256"]
            == hashlib.sha256(payloads["initial_parameters"]).hexdigest()
        )
        if variant is None:
            assert len(payloads) == 2 and lineage["initial_state_tensorpack_or_null"] is None
        else:
            assert len(payloads) == 5
            state = json.loads(payloads["initial_optimizer_state"])
            ledger = json.loads(payloads["initial_neuron_reset_ledger"])
            assert state["parameter_generation_id"] == CROSS_LANGUAGE_GENERATION_ID
            assert (
                state["state_tensorpack"]["sha256"]
                == hashlib.sha256(payloads["initial_optimizer_state_tensorpack"]).hexdigest()
            )
            assert (
                ledger["initialization_event_identity_sha256"]
                == hashlib.sha256(payloads["initialization_record"]).hexdigest()
            )
            assert (
                state["neuron_reset_generation_ledger"]["sha256"]
                == hashlib.sha256(payloads["initial_neuron_reset_ledger"]).hexdigest()
            )

    def should_materialize_the_exact_q8_zero_codes_at_the_blockwise_threshold(
        self,
        tmp_path: Path,
        dtype: NumericDataType,
    ) -> None:
        # Given: both dtype routes and 64-by-64 matrices at the 4096-element q8 threshold
        require_observed_device()
        document = init_document(
            tmp_path, dtype=dtype, variant=OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT
        )
        configuration = cast(dict[str, object], document["configuration"])
        cast(dict[str, object], configuration["model_configuration"]).update(
            model_width=64, intermediate_width=64
        )

        # When: the executable materializes actual device optimizer state and captures it
        payloads = _execute_process(tmp_path, document)

        # Then: OPT-STATE-001 signed-zero code127, unsigned-zero code0 and zero scales agree
        records = _records(payloads["initial_optimizer_state_tensorpack"])
        codes = [record for record in records if record.name.endswith(".moment_code")]
        scales = [record for record in records if record.name.endswith(".moment_scale")]
        assert len(codes) == len(scales) == 6
        for record in codes:
            assert record.payload == bytes([127 if ".first_moment." in record.name else 0]) * 4096
        assert all(record.payload == bytes(16 * 4) for record in scales)
