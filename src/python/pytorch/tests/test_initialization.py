import hashlib
import json
from functools import partial
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.configuration import (
    ModelConfiguration,
    decode_initialization_input,
    derive_optimizer_state_compatibility,
    initialization_input_bytes,
)
from kamerton_canonical.engine.initialization import initialize_parameters
from kamerton_canonical.engine.registry import parameter_fingerprint
from kamerton_canonical.runner.protocol.record_formats import (
    TRAIN_INPUT_FORMATS,
    TRAIN_OUTPUT_FORMATS,
)
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack
from kamerton_python_shared.host_capacity import MaterializationLimit
from kamerton_python_shared.runner.artifact_formats import (
    INIT_GRAPH_OUTPUT_FORMATS,
    INIT_TRAINING_OUTPUT_FORMATS,
    INITIALIZATION_FORMAT,
    INITIALIZATION_INPUT_BYTE_COUNT,
    OPTIMIZER_STATE_FORMAT,
    PROTOCOL_FORMAT,
    TENSORPACK_FORMAT,
    encode_initialization_input,
)
from kamerton_python_shared.training import ordinary_init
from kamerton_python_shared.training.ordinary_init import (
    InitializationPorts,
    prepare_initialization,
)
from public_request_support import initialization_document, run_command, select_cpu_precision

from kamerton_pytorch.artifacts import read_source
from kamerton_pytorch.command import _execute
from kamerton_pytorch.request_admission import admit_configuration


@pytest.mark.parametrize(
    ("mode", "seed"),
    (
        pytest.param("fp32", 1, id="fp32-seed-1"),
        pytest.param("bf16", 17, id="bf16-seed-17"),
    ),
)
def test_should_publish_the_reference_masters_when_initializing_on_cpu(
    tmp_path: Path, forward_request: ParsedRequest, mode: str, seed: int
) -> None:
    # Given: an independent reference network initialized from the exact seed bytes.
    document = initialization_document(tmp_path, forward_request, seed)
    select_cpu_precision(document, mode)
    payload = (tmp_path / "seed.json").read_bytes()
    authenticated = decode_initialization_input(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    masters = initialize_parameters(
        ModelConfiguration(**document["configuration"]["model_configuration"]), authenticated
    )
    expected = encode_tensorpack(
        TensorRecord(name=name, dtype=TensorDType.FP32, shape=value.shape, payload=value.tobytes())
        for name, value in masters.items()
    )
    # When: the ordinary public init command runs on the requested route.
    assert run_command(tmp_path, document) == 0
    # Then: the master bytes match the reference, and their record binds them to this seed.
    root = tmp_path / "outputs"
    report = json.loads((root / "report.json").read_bytes())
    assert report["resolved_execution"] == document["requested_execution"]
    assert {item["name"] for item in report["outputs"]} == {
        "initial_parameters",
        "initialization_record",
    }
    for item in report["outputs"]:
        published = (tmp_path / item["path"]).read_bytes()
        assert (str(len(published)), hashlib.sha256(published).hexdigest()) == (
            item["byte_count"],
            item["sha256"],
        )
    assert (root / "initial_parameters").read_bytes() == expected
    record = json.loads((root / "initialization_record").read_bytes())
    assert record["parameter_seed"] == f"0x{seed:016x}"
    assert record["parameter_generation_id"] == parameter_fingerprint(masters)
    assert record["parameter_tensorpack"]["sha256"] == hashlib.sha256(expected).hexdigest()
    assert record["initial_state_tensorpack_or_null"] is None


def test_should_refuse_init_when_the_bound_device_drops_a_master(
    tmp_path: Path, forward_request: ParsedRequest
) -> None:
    # Given: valid inputs, but a native adapter silently loses the final master.
    request = parse_request(rfc8785.dumps(initialization_document(tmp_path, forward_request, 1)))
    config, _ = admit_configuration(request, request.requested_execution, "init")
    # When: the family checks what the device actually bound.
    # Then: it cannot publish valid-looking seed bytes on behalf of that adapter.
    with pytest.raises(RuntimeError, match="native master weights differ"):
        prepare_initialization(
            request,
            config,
            InitializationPorts(
                read=partial(read_source, tmp_path),
                destination=lambda path: tmp_path / path,
                bind=lambda masters: masters[:-1],
                derive_compatibility=derive_optimizer_state_compatibility,
            ),
        )


@pytest.mark.parametrize(
    ("mutation", "expected_exit"),
    (
        pytest.param("seed-digest", 4, id="seed-digest"),
        pytest.param("invalid-seed", 4, id="invalid-seed"),
        pytest.param("alias-output", 2, id="alias-output"),
        pytest.param("missing-output", 2, id="missing-output"),
    ),
)
def test_should_publish_no_artifacts_when_init_input_or_output_is_invalid(
    tmp_path: Path, forward_request: ParsedRequest, mutation: str, expected_exit: int
) -> None:
    # Given: one invalid declaration in an otherwise valid ordinary init request.
    document = initialization_document(tmp_path, forward_request, 1)
    if mutation == "seed-digest":
        document["inputs"][0]["sha256"] = "0" * 64
    elif mutation == "invalid-seed":
        seed_file = tmp_path / "seed.json"
        payload = seed_file.read_bytes().replace(b"0x", b"0z")
        seed_file.write_bytes(payload)
        document["inputs"][0]["sha256"] = hashlib.sha256(payload).hexdigest()
    elif mutation == "alias-output":
        document["expected_outputs"][1]["path"] = document["expected_outputs"][0]["path"]
    else:
        document["expected_outputs"].pop()
    # When: the public command rejects the request.
    assert run_command(tmp_path, document) == expected_exit
    # Then: the report records failure without a partial set of weights or optimizer state.
    root = tmp_path / "outputs"
    assert {item.name for item in root.iterdir()} == {"report.json"}
    assert json.loads((root / "report.json").read_bytes())["outputs"] == []


def test_should_report_capacity_refusal_when_host_limit_cannot_hold_initial_weights(
    tmp_path: Path, forward_request: ParsedRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the reported host capacity cannot hold even this tiny model.
    monkeypatch.setattr(ordinary_init, "query_host_limit", lambda: MaterializationLimit(1, "test"))
    request = rfc8785.dumps(initialization_document(tmp_path, forward_request, 1))
    report_path = tmp_path / "outputs" / "report.json"
    # When: the ordinary command hits the real preallocation check.
    report = _execute("init", request, tmp_path / "request.json", report_path)
    # Then: the failure report is the only file published.
    assert report.exit_code == 1
    assert report.error is not None and "exceeds 1" in report.error.message
    assert set(report_path.parent.iterdir()) == {report_path}


def test_should_match_canonical_formats_and_seed_encoding_when_shared_table_is_checked() -> None:
    # Given: canonical format tables and seed-input encoder as the independent judge.
    seeds = (0, 1, 0xFFFF_FFFF_FFFF_FFFF)
    # When: the shared family format table and seed encoder are compared against canonical.
    encoded = tuple(encode_initialization_input(seed) for seed in seeds)
    expected = tuple(initialization_input_bytes(seed) for seed in seeds)
    # Then: every shared format tuple, init output map, and seed encoding matches canonical.
    assert TRAIN_INPUT_FORMATS["freeze_selection"] == PROTOCOL_FORMAT
    assert TRAIN_INPUT_FORMATS["parameters"] == TENSORPACK_FORMAT
    assert TRAIN_INPUT_FORMATS["optimizer_state"] == OPTIMIZER_STATE_FORMAT
    assert TRAIN_INPUT_FORMATS["initialization_record"] == INITIALIZATION_FORMAT
    assert {
        "initial_parameters": TRAIN_OUTPUT_FORMATS["next_parameters"],
        "initialization_record": TRAIN_INPUT_FORMATS["initialization_record"],
    } == INIT_GRAPH_OUTPUT_FORMATS
    assert {
        "initial_parameters": TRAIN_OUTPUT_FORMATS["next_parameters"],
        "initialization_record": TRAIN_INPUT_FORMATS["initialization_record"],
        "initial_optimizer_state": TRAIN_OUTPUT_FORMATS["next_optimizer_state"],
        "initial_optimizer_state_tensorpack": TRAIN_OUTPUT_FORMATS[
            "next_optimizer_state_tensorpack"
        ],
        "initial_neuron_reset_ledger": TRAIN_OUTPUT_FORMATS["next_neuron_reset_ledger"],
    } == INIT_TRAINING_OUTPUT_FORMATS
    assert encoded == expected
    assert all(len(payload) == INITIALIZATION_INPUT_BYTE_COUNT for payload in expected)
    with pytest.raises(ValueError, match="unsigned 64-bit integer"):
        encode_initialization_input(-1)
