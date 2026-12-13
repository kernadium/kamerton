"""Distinct input-file grammar is independent of the authenticated forward count."""

import hashlib
import json
import struct
from pathlib import Path
from typing import Never, cast

import pytest
from kamerton_canonical.runner.protocol.request_records import parse_request

from kamerton_triton import engine
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.runner._ordinary_admission import forward_sequence_sources
from kamerton_triton.runner._ordinary_errors import ForwardRequestError
from kamerton_triton.runner.graph import _forward_sequence, ordinary_forward
from kamerton_triton.runner.graph._forward_sequence import forward_count
from kamerton_triton.tensorpack import TensorRecord
from tests.runner.ordinary.forward.ordinary_forward_test_support import (
    put_artifact,
    put_forward_control,
    request_document,
)


def _sequence_document(directory: Path, count: int) -> dict[str, object]:
    document = request_document(directory)
    inputs = cast(list[dict[str, str]], document["inputs"])
    parameters = inputs[0]
    document["inputs"] = [
        parameters,
        put_forward_control(directory, count),
        *(
            {
                **put_artifact(
                    directory,
                    f"input-{ordinal}",
                    (
                        TensorRecord(
                            "input",
                            ElementDataType.FP32,
                            (2, 3),
                            struct.pack("<f", (ordinal + 1) * 0.25) * 6,
                        ),
                    ),
                ),
                "name": f"step_{ordinal:08d}_input",
            }
            for ordinal in range(min(count, 4))
        ),
    ]
    return document


@pytest.mark.parametrize(
    "fault, expected",
    [
        pytest.param("abc", 2, id="bad-decimal"),
        pytest.param("18446744073709551615", 2, id="per-role-over-budget"),
        pytest.param("1", 4, id="extent-mismatch"),
        pytest.param("content", 4, id="same-extent-wrong-content"),
    ],
)
def should_preserve_artifact_failure_when_declared_capacity_is_also_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, expected: int
) -> None:
    # Given: Real bounded inputs, with one malformed declaration or same-size content fault.
    document = _sequence_document(tmp_path, 7)
    parameters = cast(list[dict[str, str]], document["inputs"])[0]
    if fault == "content":
        parameters["sha256"] = "f" * 64
        monkeypatch.setattr(engine, "query_host_limit", lambda: None)
    else:
        parameters["byte_count"] = fault
        monkeypatch.setattr(
            engine, "query_host_limit", lambda: engine.MaterializationLimit(1, "TEST_ONLY:low")
        )
    # When: The real sequence preflight admits metadata before capacity and then authenticates.
    report = ordinary_forward.execute_ordinary_forward(
        json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
    )
    # Then: Usage/extent/authentication keep their existing typed classes, not allocation_failed.
    assert report.exit_code == expected
    raw = json.loads((tmp_path / "outputs/report.json").read_bytes())
    assert raw["error"]["reason_code"] != "allocation_failed"


def should_count_all_declared_k_input_bytes_when_capacity_is_checked_before_weight_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Four actual inputs whose combined declared transport extent exceeds a chosen limit.
    document = _sequence_document(tmp_path, 7)
    inputs = cast(list[dict[str, str]], document["inputs"])
    known = sum(
        int(source["byte_count"])
        for source in inputs
        if source["name"] != "forward_sequence_control"
    )
    monkeypatch.setattr(
        engine,
        "query_host_limit",
        lambda: engine.MaterializationLimit(known - 1, "TEST_ONLY:declared"),
    )

    def unexpected_load(*_args: object) -> Never:
        raise AssertionError("declared K-input bytes must be checked before weights are read")

    monkeypatch.setattr(_forward_sequence, "_authenticate_inputs", unexpected_load)
    # When: The ordinary request reaches its actual transport-capacity preflight.
    report = ordinary_forward.execute_ordinary_forward(
        json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
    )
    # Then: This is the typed capacity cause, not a later tensor/read failure.
    assert report.status == "failed" and report.exit_code == 1
    raw = json.loads((tmp_path / "outputs/report.json").read_bytes())
    assert raw["error"]["reason_code"] == "allocation_failed"
    assert "TEST_ONLY:declared" in raw["error"]["message"]


class WhenForwardInputsRepeatCyclically:
    @pytest.mark.parametrize(
        "count",
        (
            pytest.param(1, id="one-forward"),
            pytest.param(4, id="one-complete-cycle"),
            pytest.param(7, id="final-partial-cycle"),
            pytest.param(10, id="multiple-cycles-and-tail"),
        ),
    )
    def should_preserve_every_ordinal_and_the_actual_final_input(
        self, tmp_path: Path, count: int
    ) -> None:
        # Given: At most four distinct inputs, each declared once independently of count.
        document = _sequence_document(tmp_path, count)
        inputs = cast(list[dict[str, str]], document["inputs"])
        document["inputs"] = list(reversed(inputs))

        # When: admission orders roles rather than trusting envelope array order.
        sources = forward_sequence_sources(parse_request(json.dumps(document).encode()))

        # Then: The control alone determines actual cyclic work, not repeated input files.
        assert (
            forward_count(parse_request(json.dumps(document).encode()), tmp_path, len(sources))
            == count
        )
        assert len(sources) == min(count, 4)
        assert tuple(item.name for item in sources) == tuple(
            f"step_{ordinal:08d}_input" for ordinal in range(min(count, 4))
        )
        assert sources[(count - 1) % len(sources)].path == f"input-{(count - 1) % 4}.tpk"


class WhenForwardSequenceRolesAreMalformed:
    @pytest.mark.parametrize(
        "roles",
        (
            pytest.param(("step_00000001_input",), id="missing-zero"),
            pytest.param(("step_00000000_input", "step_00000002_input"), id="gap"),
            pytest.param(("step_00000000_input", "input"), id="mixed-single-and-sequence"),
            pytest.param(("step_00000000_target",), id="target-not-forward-input"),
            pytest.param(("step_0_input",), id="short-ordinal"),
        ),
    )
    def should_refuse_before_any_artifact_read(
        self, tmp_path: Path, roles: tuple[str, ...]
    ) -> None:
        # Given: authentic envelopes carry a role gap or an incompatible source role.
        document = _sequence_document(tmp_path, 1)
        inputs = cast(list[dict[str, str]], document["inputs"])
        document["inputs"] = [
            inputs[0],
            inputs[1],
            *({**inputs[2], "name": role} for role in roles),
        ]

        # When: grammar sees the invalid role inventory, before any artifact open.
        with pytest.raises(ForwardRequestError) as failure:
            forward_sequence_sources(parse_request(json.dumps(document).encode()))
        # Then: the engine's typed admission refusal preserves the specific forward cause.
        assert str(failure.value).startswith("forward")


class WhenForwardCountControlIsMalformed:
    def should_refuse_noncanonical_authenticated_control_before_any_payload_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: Valid JSON/schema/count and authentic SHA/extent, but a noncanonical leading space.
        document = _sequence_document(tmp_path, 7)
        control = cast(list[dict[str, str]], document["inputs"])[1]
        path = tmp_path / control["path"]
        payload = b" " + path.read_bytes()
        path.write_bytes(payload)
        control.update(byte_count=str(len(payload)), sha256=hashlib.sha256(payload).hexdigest())

        def unexpected_load(*_args: object) -> Never:
            raise AssertionError("canonical control admission must precede model/input loading")

        monkeypatch.setattr(_forward_sequence, "_authenticate_inputs", unexpected_load)
        # When: The real ordinary handler authenticates and admits the closed control bytes.
        report = ordinary_forward.execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: Canonicality itself refuses usage before any tensor/model authentication or load.
        assert report.status == "usage_or_configuration_error" and report.exit_code == 2
        assert report.outputs == ()
        raw = json.loads((tmp_path / "outputs/report.json").read_bytes())
        assert "forward control requires" in raw["error"]["message"]

    @pytest.mark.parametrize(
        "count, extra",
        (
            pytest.param(0, {}, id="zero-count"),
            pytest.param(True, {}, id="boolean-not-integer"),
            pytest.param(4.5, {}, id="fraction-not-integer"),
            pytest.param(4097, {}, id="count-over-admitted-domain"),
            pytest.param(1, {}, id="count-smaller-than-K"),
            pytest.param(7, {"unexpected": 1}, id="unknown-field"),
            pytest.param(7, {"schema": "foreign"}, id="wrong-schema"),
        ),
    )
    def should_refuse_before_model_or_input_load_when_closed_control_differs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        count: object,
        extra: dict[str, object],
    ) -> None:
        # Given: Four distinct declared inputs and an authenticated but invalid control.
        document = _sequence_document(tmp_path, 7)
        sources = cast(list[dict[str, str]], document["inputs"])
        sources[1] = put_forward_control(tmp_path, count, **extra)

        def unexpected_load(*_args: object) -> Never:
            raise AssertionError("invalid control must precede every model/input load")

        monkeypatch.setattr(_forward_sequence, "_authenticate_inputs", unexpected_load)
        # When: The real ordinary request handler reaches control admission.
        report = ordinary_forward.execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: Durable usage refusal, not a load failure or partial output.
        assert report.status == "usage_or_configuration_error" and report.exit_code == 2
        assert report.outputs == ()
        assert (tmp_path / "outputs/report.json").is_file()

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("missing", id="missing-control"),
            pytest.param("duplicate", id="duplicate-control"),
            pytest.param("expanded", id="N-tensor-expansion-repeats-identities"),
        ),
    )
    def should_refuse_before_loading_when_control_or_k_inventory_is_wrong(
        self, tmp_path: Path, mutation: str
    ) -> None:
        # Given: A complete sequence envelope with one planted control/inventory error.
        document = _sequence_document(tmp_path, 7)
        sources = cast(list[dict[str, str]], document["inputs"])
        if mutation == "missing":
            sources.pop(1)
        elif mutation == "duplicate":
            sources.append(sources[1])
        else:
            sources.append({**sources[2], "name": "step_00000004_input"})
        # When: Admission checks the actual role and identity inventory before I/O.
        with pytest.raises(ForwardRequestError) as failure:
            forward_sequence_sources(parse_request(json.dumps(document).encode()))
        # Then: No nonexistent input path is loaded to establish refusal.
        assert failure.value.status == "usage_or_configuration_error"
