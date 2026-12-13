"""Bounded process dispatch and inactive single-family artifact transaction source controls."""

import errno
import json
import os
from pathlib import Path

import numpy as np
import pytest

from kamerton_jax._internal import jax_backend, ordinary_runtime
from kamerton_jax.runner.__main__ import _MAXIMUM_REQUEST_BYTES, execute_ordinary_operation, main
from kamerton_jax.runner._ordinary_publication import OrdinaryPublication
from runner.test_current_ordinary_init import _document


class WhenOrdinaryProcessDispatchIsUsed:
    def should_commit_init_report_and_keep_streams_quiet_when_actual_source_executes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
    ) -> None:
        # Given: an exact request file and explicit CPU storage doubles at the physical boundary
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        monkeypatch.setattr(
            ordinary_runtime,
            "create_device_anchor",
            lambda: jax_backend.admit_host_array(np.empty((1,), dtype=np.float32)),
        )
        document = _document(tmp_path, "adamw32")
        source = tmp_path / "request.json"
        source.write_bytes(json.dumps(document).encode())
        report = tmp_path / "outputs/report.json"

        # When: the process entry executes real admitted initialization and report-last publication
        exit_code = main(["init", "--request", str(source), "--report", str(report)])

        # Then: complete state and report exist, with no protocol-stream noise
        assert exit_code == 0
        assert capfd.readouterr() == ("", "")
        assert json.loads(report.read_bytes())["status"] == "success"
        assert len(json.loads(report.read_bytes())["outputs"]) == 5


class WhenOrdinaryDispatchReachesUnfinishedRoutes:
    @pytest.mark.parametrize(
        "verb",
        (
            pytest.param("inspect", id="inspect"),
            pytest.param("selftest", id="selftest"),
        ),
    )
    def should_report_unfinished_route_when_known_verb_has_no_completed_source_executor(
        self, tmp_path: Path, verb: str
    ) -> None:
        # Given: one known current verb in an otherwise valid closed request envelope
        document = _document(tmp_path, None)
        document["verb"] = verb

        # When: source dispatch reaches an unfinished route
        report = execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: it never invents successful execution, capability predicates or evidence
        assert report.exit_code == 1 and not report.outputs
        assert report.error is not None and report.error.reason_code == "operation_not_implemented"
        assert report.error.reached_route == f"jax.{verb}"
        assert report.refusal is None and report.capabilities is None


class WhenOrdinaryCommandDisagreesWithTheRequest:
    def should_refuse_benchmark_before_opening_a_request(
        self, tmp_path: Path, capfd: pytest.CaptureFixture[str]
    ) -> None:
        # Given: the unsupported benchmark verb and deliberately nonexistent request bytes.
        report = tmp_path / "report.json"
        # When: the current command roster is checked before any input access.
        exit_code = main(["benchmark", "--request", "missing.json", "--report", str(report)])
        # Then: an unknown verb is a usage refusal, never a known-unimplemented route.
        assert exit_code == 2 and not report.exists()
        captured = capfd.readouterr()
        assert not captured.out and "usage:" in captured.err

    def should_reject_verb_mismatch_before_report_when_command_differs_from_request(
        self, tmp_path: Path, capfd: pytest.CaptureFixture[str]
    ) -> None:
        # Given: init request bytes passed to a different known command
        source = tmp_path / "request.json"
        source.write_bytes(json.dumps(_document(tmp_path, None)).encode())
        report = tmp_path / "outputs/report.json"

        # When: argv and the request envelope are compared before dispatch
        exit_code = main(["forward", "--request", str(source), "--report", str(report)])

        # Then: only stderr explains the usage error, and no report is fabricated
        assert exit_code == 2 and not report.exists()
        captured = capfd.readouterr()
        assert not captured.out and "differs from the command" in captured.err

    @pytest.mark.parametrize(
        ("case_name", "expected_error"),
        (
            pytest.param("symlink", os.strerror(errno.ELOOP), id="symlink-eloop"),
            pytest.param("fifo", "request is not a bounded regular file", id="fifo-nonregular"),
            pytest.param("oversize", "request is not a bounded regular file", id="oversize-cap"),
        ),
    )
    def should_refuse_unbounded_request_files_over_cli(
        self,
        tmp_path: Path,
        capfd: pytest.CaptureFixture[str],
        case_name: str,
        expected_error: str,
    ) -> None:
        # Given: a symlink, FIFO, or oversize request path paired with a valid verb.
        seed = tmp_path / "seed.json"
        seed.write_bytes(b"{}")
        source = tmp_path / f"{case_name}-request.json"
        if case_name == "symlink":
            source.symlink_to(seed)
        elif case_name == "fifo":
            os.mkfifo(source)
        else:
            with source.open("wb") as stream:
                stream.truncate(_MAXIMUM_REQUEST_BYTES + 1)
        report = tmp_path / "outputs/report.json"

        # When: the JAX process entry reads the request through the shared bounded reader.
        exit_code = main(["inspect", "--request", str(source), "--report", str(report)])
        captured = capfd.readouterr()

        # Then: the process exits 4 with the expected stderr diagnostic and no report.
        assert exit_code == 4 and captured.out == "" and not report.exists()
        assert expected_error in captured.err


class WhenTheRetainedArtifactTransactionIsShared:
    def should_preserve_existing_destination_when_create_once_publication_collides(
        self, tmp_path: Path
    ) -> None:
        # Given: an existing caller-owned artifact and a transaction targeting the same path
        output = tmp_path / "outputs"
        output.mkdir()
        occupied = output / "existing.bin"
        occupied.write_bytes(b"caller-owned")
        report = output / "report.json"
        publication = OrdinaryPublication("outputs", tmp_path, report)

        # When: report-last publication encounters the pre-existing destination
        with pytest.raises(FileExistsError):
            publication.publish({occupied: b"candidate"}, b"report")

        # Then: no existing bytes are overwritten, and no partial report publishes
        assert occupied.read_bytes() == b"caller-owned" and not report.exists()

    def should_refuse_symlink_output_directory_when_pinned_walk_cannot_admit_it(
        self, tmp_path: Path
    ) -> None:
        # Given: a declared output path that redirects through a symlink
        external = tmp_path / "external"
        external.mkdir()
        (tmp_path / "outputs").symlink_to(external, target_is_directory=True)
        report = tmp_path / "outputs/report.json"
        publication = OrdinaryPublication("outputs", tmp_path, report)

        # When: the shared mechanism walks pinned O_NOFOLLOW directory handles
        with pytest.raises(NotADirectoryError, match="outputs") as refused:
            publication.publish({}, b"report")

        # Then: the redirected directory receives no output or report
        assert refused.value.errno == errno.ENOTDIR
        assert not tuple(external.iterdir())
