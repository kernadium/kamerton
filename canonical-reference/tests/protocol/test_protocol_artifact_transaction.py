"""Canonical-owned byte publication, authentication and process-stream controls."""

import hashlib
import os
import struct
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.runner.optimizer_composition.optimizer_reset_records import (
    reset_slice_sha256,
)
from kamerton_canonical.runner.protocol import producer_records, update_records
from kamerton_canonical.runner.protocol import protocol_records as protocol
from kamerton_canonical.runner.protocol.request_records import (
    RequestArtifactReference,
    parse_request,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorRecord,
    encode_tensorpack,
    tensorpack_extent,
)
from tests.protocol.protocol_request_support import (
    _cache_report_document,
    _producer_reference,
    _producer_report_document,
    _request_document,
    _update_report_document,
)


def test_should_commit_artifacts_then_report_when_destinations_are_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two declared nested destinations and a retained link operation.
    transaction = protocol.OrdinaryArtifactTransaction("out", tmp_path, tmp_path / "out/report")
    artifact = transaction.destination("out/nested/data", tmp_path)
    linked: list[str] = []
    original = os.link

    def record_link(
        source: Path, destination: str, *, dst_dir_fd: int, follow_symlinks: bool
    ) -> None:
        linked.append(str(destination))
        original(source, destination, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "link", record_link)
    # When: immutable bytes are published once.
    transaction.publish({artifact: b"retained"}, b"report")
    # Then: the report commits last and both exact bytes survive.
    assert linked == ["data", "report"]
    assert artifact.read_bytes() == b"retained"
    assert transaction.report.read_bytes() == b"report"
    with pytest.raises(FileExistsError):
        transaction.publish({artifact: b"replacement"}, b"replacement")
    assert artifact.read_bytes() == b"retained"


@pytest.mark.parametrize(
    "fault",
    ("empty", "null", "outside", "root", "alias", "missing"),
    ids=("empty", "null", "outside", "root", "alias", "missing"),
)
def test_should_refuse_invalid_paths_before_publication_when_declarations_differ(
    tmp_path: Path, fault: str
) -> None:
    # Given: one path-policy defect without any publication.
    directory = "" if fault == "empty" else "out\x00" if fault == "null" else "out"
    report = tmp_path / (
        "report" if fault == "outside" else "out" if fault == "root" else "out/report"
    )
    # When: construction or destination selection is attempted.
    with pytest.raises(protocol.ArtifactTransactionError):
        transaction = protocol.OrdinaryArtifactTransaction(directory, tmp_path, report)
        transaction.destination("" if fault == "missing" else "out/report", tmp_path)
    # Then: no report was created.
    assert not report.is_file()


@pytest.mark.parametrize(
    "fault",
    ("duplicate", "escape", "empty", "mutable", "symlink"),
    ids=("duplicate", "escape", "empty", "mutable", "symlink"),
)
def test_should_leave_no_report_when_publication_input_is_invalid(
    tmp_path: Path, fault: str
) -> None:
    # Given: a declared transaction with one malformed publication input.
    transaction = protocol.OrdinaryArtifactTransaction("out", tmp_path, tmp_path / "out/report")
    artifact = transaction.report if fault == "duplicate" else tmp_path / "out/nested/data"
    if fault == "escape":
        artifact = tmp_path / "outside"
    if fault == "symlink":
        (tmp_path / "out").symlink_to(tmp_path, target_is_directory=True)
    payload: Any = (
        b"" if fault == "empty" else bytearray(b"data") if fault == "mutable" else b"data"
    )
    # When: the complete publication is attempted.
    with pytest.raises((protocol.ArtifactTransactionError, ValueError, OSError)):
        transaction.publish({artifact: payload}, b"report")
    # Then: no report has committed.
    assert not transaction.report.exists()


@pytest.mark.parametrize(
    "replacement", ("own", "foreign", "removed"), ids=("own", "foreign", "removed")
)
def test_should_rollback_only_owned_inodes_when_report_link_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    # Given: the report link will fail after the first artifact was linked.
    transaction = protocol.OrdinaryArtifactTransaction("out", tmp_path, tmp_path / "out/report")
    artifact = transaction.destination("out/data", tmp_path)
    original = os.link

    def fail_report(
        source: Path, destination: str, *, dst_dir_fd: int, follow_symlinks: bool
    ) -> None:
        if destination == "report":
            if replacement != "own":
                artifact.unlink()
            if replacement == "foreign":
                artifact.write_bytes(b"foreign")
            raise OSError("injected report-link failure")
        original(source, destination, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "link", fail_report)
    # When: a partial transaction fails.
    with pytest.raises(OSError, match="injected"):
        transaction.publish({artifact: b"data"}, b"report")
    # Then: only a genuinely foreign replacement remains.
    assert artifact.exists() == (replacement == "foreign")
    if replacement == "foreign":
        assert artifact.read_bytes() == b"foreign"
    assert not transaction.report.exists()


def test_should_refuse_changed_private_stage_when_readback_hash_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: private-stage readback differs from the supplied immutable bytes.
    transaction = protocol.OrdinaryArtifactTransaction("out", tmp_path, tmp_path / "out/report")
    monkeypatch.setattr(Path, "read_bytes", lambda _path: b"changed")
    # When: staging is verified before any final link.
    with pytest.raises(OSError, match="private stage did not verify"):
        transaction.publish({}, b"report")
    # Then: the report remains uncommitted.
    assert not transaction.report.exists()


@pytest.mark.parametrize(
    "fault",
    ("none", "count", "digest", "directory", "fifo"),
    ids=("none", "count", "digest", "directory", "fifo"),
)
def test_should_authenticate_only_declared_regular_bytes_when_reading_an_input(
    tmp_path: Path, fault: str
) -> None:
    # Given: an exact small input or a single length/digest/file-kind defect.
    path = tmp_path / "input"
    if fault == "directory":
        path.mkdir()
    elif fault == "fifo":
        os.mkfifo(path)
    else:
        path.write_bytes(b"data")
    count = 5 if fault == "count" else 4
    digest = "0" * 64 if fault == "digest" else hashlib.sha256(b"data").hexdigest()
    # When: the bounded reader authenticates the original bytes.
    if fault == "none":
        payload = protocol.read_authenticated_file(path, count, digest)
        # Exact retained bytes are returned.
        assert payload == b"data"
    else:
        with pytest.raises(OSError):
            protocol.read_authenticated_file(path, count, digest)
        # A regular file was never silently substituted for the selected path.
        assert path.exists()
    # Then: the input file kind remains unchanged and no publication occurred.
    assert path.exists()


@pytest.mark.parametrize("crash", (False, True), ids=("success", "crash"))
def test_should_restore_process_streams_when_captured_work_completes_or_escapes(
    capfd: pytest.CaptureFixture[str], crash: bool
) -> None:
    # Given: native descriptor writes inside a private capture.
    try:
        with protocol.capture_engine_streams():
            os.write(1, b"private stdout\n")
            os.write(2, b"private stderr\n")
            if crash:
                raise RuntimeError("injected")
    except RuntimeError:
        pass
    # When: ordinary writes resume after completion or failure.
    os.write(1, b"public\n")
    captured = capfd.readouterr()
    # Then: success is silent, while a crash retains diagnostics on stderr only.
    assert captured.out == "public\n"
    assert captured.err == ("private stdout\nprivate stderr\n" if crash else "")


def test_should_bind_reset_slice_bytes_when_only_protocol_identity_is_projected() -> None:
    # Given: immutable fp32 bytes and a caller-supplied name, not admitted reset material.
    payload = struct.pack("<f", 1.0)
    name = "blocks.00000000.up_projection.weight"
    # When: the moved format owner shapes the exact existing hash domain.
    observed = reset_slice_sha256(name, payload)
    # Then: the retained domain/dtype/extent/bytes bind, without sampling or numeric admission.
    expected = b"kamerton.neuron-reset-slice/v1\0" + name.encode() + b"\0fp32\x001\0" + payload
    assert observed == hashlib.sha256(expected).hexdigest()
    assert observed != reset_slice_sha256(name + ".changed", payload)
    with pytest.raises(TypeError):
        reset_slice_sha256(name, "not bytes")  # type: ignore[arg-type] # negative control: wrong byte representation


def test_should_match_exact_tensorpack_extent_when_a_local_wire_layout_is_supplied() -> None:
    # Given: two out-of-order records, including a scalar, without any engine inventory.
    records = (
        TensorRecord(name="z", dtype=TensorDType.FP32, shape=(), payload=struct.pack("<f", 1.0)),
        TensorRecord(name="a", dtype=TensorDType.UINT8, shape=(2,), payload=b"ab"),
    )
    # When: the moved pure wire projection accounts for fixed headers and aligned payloads.
    extent = tensorpack_extent((("z", 4, ()), ("a", 1, (2,))))
    # Then: actual codec bytes agree, while an unrepresentable wire extent is refused.
    assert extent == (len(encode_tensorpack(records)), 2, 6)
    with pytest.raises(ValueError, match="unsigned wire fields"):
        tensorpack_extent((("huge", 4, (1 << 64,)),))


class WhenOptionalLineageRecordsAreJoinedBeforePublication:
    def should_accept_declared_optional_lineage_and_target_wire_roles(self) -> None:
        # Given: a forward target/loss pair and optional parameter/reset lineage references
        document = _cache_report_document()
        document["inputs"].append(_producer_reference("target"))
        document["outputs"].append(_producer_reference("loss"))
        for role in ("parameter_state_report", "last_reset_event"):
            document["inputs"].append(
                dict(
                    _producer_reference(role),
                    contract_id=document["contract_id"],
                    media_type="application/json",
                )
            )
        request_document = _request_document()
        request_document["inputs"] = [document["outputs"][1]]
        request = parse_request(rfc8785.dumps(cast(Any, request_document)))
        # When: optional wire formats and their dependency are checked
        _, inputs, _ = producer_records.cache_producer_records(request, document)
        backward = _producer_report_document("backward")
        backward["inputs"].extend(
            item
            for item in document["inputs"]
            if item["name"] in ("parameter_state_report", "last_reset_event")
        )
        update_records.require_gradient_producer_roles(
            "backward",
            {item["name"]: RequestArtifactReference(**item) for item in backward["inputs"]},
            {item["name"]: RequestArtifactReference(**item) for item in backward["outputs"]},
        )
        update = _update_report_document()
        update["inputs"].extend(
            item
            for item in backward["inputs"]
            if item["name"] in ("parameter_state_report", "last_reset_event")
        )
        authority = update_records.update_authority(update)
        # Then: legal optional records are retained, without treating them as live-state proof
        assert {"target", "parameter_state_report", "last_reset_event"} <= set(inputs)
        assert {item.name for item in authority.inputs} == {
            item["name"] for item in update["inputs"]
        }
