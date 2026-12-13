"""New real-worker carrier/terminal controls; fake ordinary math is not numerical evidence."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_object,
)
from kamerton_benchmark.runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH
from kamerton_benchmark.supervision.session_evidence import EXCHANGE_INDEX
from ordinary_session_test_support import SOURCE_BINDING, session_fixture

_ENV_STRING_BYTES = 128 << 10
_NONFINITE_EXIT = 3


def test_should_execute_when_retained_projection_exceeds_env_string_limit(
    tmp_path: Path,
) -> None:
    # Given: a >128KiB full projection, not an oversized environment variable or split claim.
    projection: JsonObject = {
        **SOURCE_BINDING,
        "source_input_paths": [f"src/test-only/{index:04d}/" + "x" * 80 for index in range(1700)],
    }
    assert len(canonical_json_bytes(projection)) > _ENV_STRING_BYTES
    with session_fixture(tmp_path, "good", source_binding=projection) as (
        worker,
        declaration,
        directory,
    ):
        # When: the real worker authenticates the FileStore artifact and passes only its small ref.
        with worker.ordinary_session(declaration) as session:
            assert (
                require_object(session.ready["acknowledgement"], "ready acknowledgement")[
                    "source_binding"
                ]
                == projection
            )
            session.run(declaration.work_limit)
            terminal = session.finish()
        # Then: the fake native reader independently read/hash-checked that artifact before READY.
        assert (
            require_object(terminal["ordinary_completion"], "ordinary completion")["status"]
            == "succeeded"
        )
        assert (directory / SOURCE_BINDING_ARTIFACT_PATH).read_bytes() == canonical_json_bytes(
            projection
        )


def test_should_half_close_input_when_waiting_for_finish_ack(
    tmp_path: Path,
) -> None:
    # Given: the fake native FINISH handler refuses to publish or acknowledge until stdin EOF.
    with session_fixture(tmp_path, "finish_eof") as (worker, declaration, directory):
        with worker.ordinary_session(declaration) as session:
            session.run(declaration.work_limit)
            # When: FINISH is written, then input is half-closed while outputs drain.
            terminal = session.finish()
        # Then: final report/ACK/exit completed without an extra wire or accepting trailing input.
        assert (
            require_object(terminal["ordinary_completion"], "ordinary completion")["exit_code"] == 0
        )
        assert (directory / "outputs/report.json").is_file()


@pytest.mark.parametrize(
    "corruption",
    ["bytes", "symlink", "missing", "work_count"],
    ids=["case-0-bytes", "case-1-symlink", "case-2-missing", "case-3-work-count"],
)
def test_should_refuse_launch_when_source_artifact_or_prefix_is_invalid(
    tmp_path: Path,
    corruption: str,
) -> None:
    # Given: an otherwise admitted real-worker ordinary request and exact source artifact ref.
    with session_fixture(tmp_path, "good") as (worker, declaration, directory):
        attempted = declaration
        path = directory / SOURCE_BINDING_ARTIFACT_PATH
        code = "BENCH_ENGINE_SOURCE"
        if corruption == "bytes":
            path.write_bytes(path.read_bytes() + b" ")
        elif corruption in {"symlink", "missing"}:
            saved = directory / "test-only-original-source.json"
            path.rename(saved)
            if corruption == "symlink":
                path.symlink_to(saved.name)
            code = "BENCH_FILE_READ"
        else:
            attempted = replace(declaration, work_limit=1)
            code = "BENCH_SESSION_WORK"
        # When: the exact intended prelaunch guard refuses, not an unrelated READY error.
        # Then: the assertion checks this exact declared outcome.
        with pytest.raises(BenchmarkError) as caught:
            worker.ordinary_session(attempted)
        assert caught.value.code == code
        assert not (directory / EXCHANGE_INDEX).exists()
        assert not any((directory / "outputs").iterdir())


def test_should_retain_failed_completion_when_mid_session_run_exits_three(
    tmp_path: Path,
) -> None:
    # Given: a planted exit3 on the second actual RUN, after the first update was acknowledged.
    with session_fixture(tmp_path, "fail") as (worker, declaration, directory):
        session = worker.ordinary_session(declaration)
        session.run(1)
        # When: the second actual RUN fails after one acknowledged update.
        with pytest.raises(BenchmarkError):
            session.run(1)
        # Then: the same ordinary records-only failure consumer has actual terminal evidence.
        response = load_json(
            directory / "worker-response.json", "failed completion", canonical=True
        )
        assert response["exit_code"] == _NONFINITE_EXIT and response["status"] == "failed"
        assert response["duration_ns"] is None
        assert (
            response["descendant_cleanup_status"] == "linux_subreaper_procfs_no_survivor_observed"
        )
        assert "memory_observation" in response
        assert not (directory / "outputs/report.json").exists()
