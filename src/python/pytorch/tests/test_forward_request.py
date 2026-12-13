import hashlib
import json
from functools import partial
from pathlib import Path

import pytest
import rfc8785
import torch
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from public_request_support import run_command, select_cpu_precision

from kamerton_pytorch.artifacts import read_source
from kamerton_pytorch.forward_request import prepare_request
from kamerton_pytorch.publication import open_publication, publish_forward


def test_should_publish_authenticated_output_when_finishing_resident_forward(
    tmp_path: Path, forward_request: ParsedRequest
) -> None:
    # Given: an authenticated forward sequence with a three-pass limit.
    request = forward_request

    with prepare_request(
        request,
        request.requested_execution,
        torch.device("cpu"),
        partial(read_source, tmp_path),
        session_limit=3,
    ) as operation:
        # When: finishing after two passes.
        operation.run(2)
        output = operation.finish_session()
        assert output.shape == (1, 2)
        report_path = tmp_path / "out/report.json"
        transaction = open_publication("out", tmp_path, report_path)
        report = publish_forward(
            request, request.requested_execution, tmp_path, transaction, output
        )
        # Then: the report binds both the original request and the published bytes.
        assert report.exit_code == 0
        assert report.request_sha256 == request.request_sha256
        (published,) = report.outputs
        assert (
            hashlib.sha256((tmp_path / published.path).read_bytes()).hexdigest() == published.sha256
        )
        assert report_path.is_file()


@pytest.mark.parametrize("mode", ("fp32", "bf16"), ids=("fp32", "bf16"))
def test_should_match_resident_output_when_running_the_cli(
    tmp_path: Path, forward_request: ParsedRequest, mode: str
) -> None:
    # Given: identical inputs for the resident and one-shot commands.
    document = json.loads(forward_request.canonical_json)
    select_cpu_precision(document, mode)
    request = parse_request(rfc8785.dumps(document))
    with prepare_request(
        request,
        request.requested_execution,
        torch.device("cpu"),
        partial(read_source, tmp_path),
        session_limit=3,
    ) as operation:
        operation.run(3)
        transaction = open_publication("out", tmp_path, tmp_path / "out/report.json")
        publish_forward(
            request, request.requested_execution, tmp_path, transaction, operation.finish_session()
        )
    document = json.loads(request.canonical_json)
    document["output_directory"] = "cli"
    document["expected_outputs"][0]["path"] = "cli/output.tpk"
    # When: the ordinary command finishes with its own output directory.
    assert run_command(tmp_path, document) == 0
    # Then: the reported precision and final bytes agree.
    report = json.loads((tmp_path / "cli/report.json").read_bytes())
    assert report["resolved_execution"]["storage_dtype"] == mode
    assert (tmp_path / "cli/output.tpk").read_bytes() == (tmp_path / "out/output.tpk").read_bytes()


def test_should_publish_one_prediction_when_no_sequence_is_requested(
    tmp_path: Path, forward_request: ParsedRequest
) -> None:
    # Given: one input and no sequence control.
    document = json.loads(forward_request.canonical_json)
    roles = {item["name"]: item for item in document["inputs"]}
    document["inputs"] = [roles["parameters"], {**roles["step_00000000_input"], "name": "input"}]
    # When: running the single-input request.
    assert run_command(tmp_path, document) == 0
    # Then: exactly one named, authenticated prediction is returned.
    report = json.loads((tmp_path / "out/report.json").read_bytes())
    (output,) = report["outputs"]
    assert output["name"] == "output"
    assert output["sha256"] == hashlib.sha256((tmp_path / output["path"]).read_bytes()).hexdigest()


def test_should_name_the_unavailable_optimizer_when_training_is_requested(
    tmp_path: Path, forward_request: ParsedRequest
) -> None:
    # Given: a request naming the non-native 8-bit optimizer.
    document = json.loads(forward_request.canonical_json)
    document["verb"] = "train"
    document["output_directory"] = "unsupported"
    document["configuration"]["optimizer_configuration"] = {
        "optimizer_variant": "hybrid_blockwise_adamw8bit"
    }
    usage_error = 2
    # When: invoking training through the public command.
    assert run_command(tmp_path, document) == usage_error
    # Then: the failure names the unsupported optimizer and publishes no outputs.
    failure = json.loads((tmp_path / "unsupported/report.json").read_bytes())
    assert "hybrid_blockwise_adamw8bit" in failure["error"]["message"]
    assert failure["outputs"] == []


def test_should_report_corrupt_input_when_the_declared_digest_differs(
    tmp_path: Path, forward_request: ParsedRequest
) -> None:
    # Given: plausible control bytes with the wrong digest.
    control = tmp_path / "forward_sequence_control"
    control.write_bytes(control.read_bytes().replace(b"3", b"2"))
    format_error = 4
    # When: the command tries to authenticate the input.
    assert run_command(tmp_path, json.loads(forward_request.canonical_json)) == format_error
    # Then: a format error is recorded and no prediction appears.
    failure = json.loads((tmp_path / "out/report.json").read_bytes())
    assert failure["status"] == "io_or_format_error"
    assert failure["outputs"] == []
    assert not (tmp_path / "out/output.tpk").exists()
