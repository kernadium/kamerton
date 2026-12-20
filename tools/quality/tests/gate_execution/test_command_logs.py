"""Side-by-side registered commands keep separate bounded logs beside the forwarded streams."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Mapping
from io import FileIO
from pathlib import Path

import pytest
from kamerton_quality import execution_resources, gate_registry, resource_classification
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_quality.gate_execution import GateRow
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.language_verification import capture, model

pytestmark = pytest.mark.timing

_WRITER = "import os,sys; os.write(1, sys.argv[1].encode()); os.write(2, sys.argv[2].encode())"
_WRITES = 50
_WRITE_BYTES = 997
_PAYLOAD_BYTES = _WRITES * _WRITE_BYTES
_CHILD_STATUS = 5
# Each child announces itself, then waits for its sibling, so passing proves real overlap.
_SIBLING = f"""
import os, sys, time
from pathlib import Path
Path(sys.argv[1]).touch()
deadline = time.monotonic() + 10
while not Path(sys.argv[2]).exists():
    if time.monotonic() > deadline:
        raise SystemExit(9)
    time.sleep(0.01)
for _ in range({_WRITES}):
    os.write(1, sys.argv[3].encode() * {_WRITE_BYTES})
    time.sleep(0.001)
"""
_RETENTION = """
import os, sys
from pathlib import Path
scratch = Path(os.environ['TMPDIR'])
bank = scratch / 'build/rust_optimized-qualification' / sys.argv[1] / 'optimizer'
if sys.argv[2] == 'produce':
    bank.parent.mkdir(parents=True, exist_ok=True)
    bank.mkdir()
    (bank / 'members').write_bytes(b'current invocation')
else:
    assert (bank / 'members').read_bytes() == b'current invocation'
print(scratch)
"""
_SCRATCH_LOCATOR = "import os; print(os.environ.get('TMPDIR', '<absent>'))"


def _component(identifier: str, path: str, *commands: tuple[str, ...]) -> QualityComponent:
    return QualityComponent(
        identifier, "interpreted", Path(path), {"format": commands}, SourceBudgets(450, 80, 300, 10)
    )


def _sibling(ready: Path, other: Path, letter: str) -> tuple[str, ...]:
    return (sys.executable, "-c", _SIBLING, str(ready), str(other), letter)


def _retention_component() -> QualityComponent:
    """Synthetic producer/readers exercise dispatcher ownership, not numerical qualification."""
    return QualityComponent(
        "rust_optimized",
        "compiled",
        Path("src/rust/optimized"),
        {
            "format": ((sys.executable, "-c", _SCRATCH_LOCATOR),),
            "test": tuple(
                (sys.executable, "-c", _RETENTION, profile, action)
                for profile in ("debug", "release")
                for action in ("produce", "read")
            ),
        },
        SourceBudgets(450, 80, 300, 10),
    )


@pytest.mark.parametrize("ambient_scratch", (False, True), ids=("absent", "caller-owned"))
def test_should_isolate_qualification_retention_when_ordinary_registered_rows_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ambient_scratch: bool
) -> None:
    # Given: old caller-owned evidence and ordered Debug/Release producer/readers.
    caller = tmp_path / "caller-scratch"
    prior = caller / "build/rust_optimized-qualification/debug/optimizer/members"
    prior.parent.mkdir(parents=True)
    prior.write_bytes(b"prior immutable invocation")
    monkeypatch.delenv("TMPDIR", raising=False)
    if ambient_scratch:
        monkeypatch.setenv("TMPDIR", str(caller))
    ambient = str(caller) if ambient_scratch else "<absent>"
    other = QualityComponent(
        "rust_educational",
        "compiled",
        Path("src/rust/educational"),
        {"test": ((sys.executable, "-c", _SCRATCH_LOCATOR),)},
        SourceBudgets(450, 80, 300, 10),
    )
    scratch_paths = []
    # When: two real ordinary dispatcher invocations execute synthetic retention bodies.
    for run in ("first-run", "second-run"):
        logs = tmp_path / run
        logs.mkdir()
        assert gate_registry.run_registered_gates(
            tmp_path,
            (_retention_component(), other),
            recording=gate_registry.GateRecording(logs),
        )
        scratch = (logs / "rust-optimized-tmp").resolve()
        for index in range(4):
            assert (logs / f"rust_optimized.test.{index}.stdout.log").read_text() == f"{scratch}\n"
        for name in ("rust_optimized.format.0", "rust_educational.test.0"):
            assert (logs / f"{name}.stdout.log").read_text() == f"{ambient}\n"
        for profile in ("debug", "release"):
            bank = scratch / "build/rust_optimized-qualification" / profile / "optimizer"
            assert (bank / "members").read_bytes() == b"current invocation"
        scratch_paths.append(scratch)
    # Then: invocations differ, row ordering/shared captures work, and stale banks still refuse.
    assert scratch_paths[0] != scratch_paths[1]
    retained = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError):
        gate_registry.run_registered_gates(
            tmp_path,
            (_retention_component(), other),
            recording=gate_registry.GateRecording(tmp_path / "first-run"),
        )
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == retained
    assert list(caller.rglob("members")) == [prior]
    assert prior.read_bytes() == b"prior immutable invocation"
    assert os.environ.get("TMPDIR", "<absent>") == ambient


def test_should_copy_each_stream_to_its_own_log_when_a_log_stem_is_given(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: A real child writing distinct bytes to standard output and standard error.
    stem = tmp_path / "quality_tools.format.0"
    # When: The forwarding launcher runs it with a per-command log stem.
    status = execution_resources.run_forwarded(
        (sys.executable, "-c", _WRITER, "out-bytes", "error-bytes"),
        cwd=tmp_path,
        env=os.environ,
        log_stem=stem,
    )
    # Then: The forwarded streams are unchanged and each stream has its own exact copy.
    assert status == 0
    assert capfd.readouterr() == ("out-bytes", "error-bytes")
    assert (tmp_path / "quality_tools.format.0.stdout.log").read_bytes() == b"out-bytes"
    assert (tmp_path / "quality_tools.format.0.stderr.log").read_bytes() == b"error-bytes"


def test_should_bound_command_log_when_output_exceeds_the_log_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: A ten-byte log bound and a child printing one hundred bytes.
    monkeypatch.setattr(execution_resources, "_COMMAND_LOG_BYTES", 10)
    stem = tmp_path / "quality_tools.test.0"
    # When: The forwarding launcher copies the output.
    status = execution_resources.run_forwarded(
        (sys.executable, "-c", _WRITER, "x" * 100, ""), cwd=tmp_path, env=os.environ, log_stem=stem
    )
    # Then: The log keeps the bound and says so; the forwarded stream keeps every byte.
    assert status == 0
    assert capfd.readouterr().out == "x" * 100
    log = (tmp_path / "quality_tools.test.0.stdout.log").read_bytes()
    assert log == b"x" * 10 + execution_resources._TRUNCATION_NOTE


def test_should_refuse_to_launch_when_a_command_log_already_exists(tmp_path: Path) -> None:
    # Given: A stale log at the stem and a child that would leave a marker when launched.
    stem = tmp_path / "quality_tools.lint.0"
    (tmp_path / "quality_tools.lint.0.stdout.log").write_bytes(b"older attempt")
    marker = tmp_path / "launched"
    # When: The forwarding launcher prepares fresh logs.
    with pytest.raises(FileExistsError):
        execution_resources.run_forwarded(
            (sys.executable, "-c", "import sys; open(sys.argv[1], 'x').close()", str(marker)),
            cwd=tmp_path,
            env=os.environ,
            log_stem=stem,
        )
    # Then: Older output is never overwritten and the child never starts.
    assert (tmp_path / "quality_tools.lint.0.stdout.log").read_bytes() == b"older attempt"
    assert not marker.exists()


def test_should_keep_logs_separate_when_side_by_side_commands_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: Two families whose real children only finish if they run at the same time.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    logs = tmp_path / "command-logs"
    logs.mkdir()
    first, second = tmp_path / "first.ready", tmp_path / "second.ready"
    components = (
        _component("canonical_reference", "canonical-reference", _sibling(first, second, "A")),
        _component("quality_tools", "tools/quality", _sibling(second, first, "B")),
    )
    observed: list[tuple[str, Mapping[str, object]]] = []

    def observe(row: GateRow, result: Mapping[str, object]) -> None:
        observed.append((row.component.component_id, result))

    # When: The registered executor runs them side by side with per-command logs.
    passed = gate_registry.run_registered_gates(
        tmp_path, components, recording=gate_registry.GateRecording(logs, observe)
    )
    # Then: Each log holds only its own command's bytes and results keep registry order.
    assert passed
    assert (logs / "canonical_reference.format.0.stdout.log").read_bytes() == b"A" * _PAYLOAD_BYTES
    assert (logs / "quality_tools.format.0.stdout.log").read_bytes() == b"B" * _PAYLOAD_BYTES
    assert [identifier for identifier, _result in observed] == [
        "canonical_reference",
        "quality_tools",
    ]
    forwarded = capfd.readouterr().out
    children, results = forwarded[: forwarded.index("{")], forwarded[forwarded.index("{") :]
    assert set(children) == {"A", "B"}
    assert children.count("A") == children.count("B") == _PAYLOAD_BYTES
    assert [json.loads(line)["component_id"] for line in results.splitlines()] == [
        "canonical_reference",
        "quality_tools",
    ]


def _recorded_gate_runs(monkeypatch: pytest.MonkeyPatch) -> list[gate_registry.GateRecording]:
    """Each registered-gate call's recording, with the gates themselves stubbed to pass."""
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    calls: list[gate_registry.GateRecording] = []

    def run(*_args: object, recording: gate_registry.GateRecording) -> bool:
        calls.append(recording)
        return True

    monkeypatch.setattr(gate_registry, "run_registered_gates", run)
    return calls


def test_should_give_each_language_attempt_a_fresh_log_folder_when_ordinary_gates_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: One language attempt directory and a recorded registered-gate call.
    component = _component("python_triton", "src/python/triton", ("format",))
    language = model.Language("python", (component,))
    calls = _recorded_gate_runs(monkeypatch)
    # When: The ordinary language runner starts.
    passed, error = capture.run_ordinary(tmp_path, language, "base", tmp_path / "ordinary.jsonl")
    # Then: Its commands log into a new folder beside the language's result records.
    assert passed and error is None
    assert [call.log_directory for call in calls] == [tmp_path / "command-logs"]
    assert (tmp_path / "command-logs").is_dir()


def test_should_fail_language_when_its_command_log_folder_already_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A language attempt directory that already holds a command-log folder.
    (tmp_path / "command-logs").mkdir()
    component = _component("python_triton", "src/python/triton", ("format",))
    language = model.Language("python", (component,))
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(
        gate_registry, "run_registered_gates", lambda *_args, **_kwargs: pytest.fail("ran")
    )
    # When: The ordinary language runner starts.
    passed, error = capture.run_ordinary(tmp_path, language, "base", tmp_path / "ordinary.jsonl")
    # Then: The language fails locally instead of mixing logs from two attempts.
    assert not passed
    assert error is not None and error.startswith("FileExistsError")


def test_should_log_beside_the_covered_run_when_the_ordinary_pass_follows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The language's covered run already created the shared log folder and logged there.
    logs = tmp_path / "command-logs"
    logs.mkdir()
    (logs / "python_triton_tests.stdout.log").write_bytes(b"covered-run")
    component = _component("python_triton", "src/python/triton", ("format",))
    language = model.Language("python", (component,))
    covered = gate_registry.CoveredTests({}, None, lambda: None)
    calls = _recorded_gate_runs(monkeypatch)
    # When: The ordinary pass runs with that covered run as its proof.
    passed, error = capture.run_ordinary(
        tmp_path, language, "base", tmp_path / "ordinary.jsonl", covered
    )
    # Then: It logs into the same folder and keeps the covered run's log.
    assert passed and error is None
    assert [(call.log_directory, call.covered) for call in calls] == [(logs, covered)]
    assert (logs / "python_triton_tests.stdout.log").read_bytes() == b"covered-run"


def test_should_keep_two_logs_when_standard_output_is_redirected_to_standard_error(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: the front door's redirection, where standard output shares standard error's file.
    stem = tmp_path / "rust_burn.build.0"
    # When: a child writes to both of its streams.
    with contextlib.redirect_stdout(sys.stderr):
        status = execution_resources.run_forwarded(
            (sys.executable, "-c", _WRITER, "out-bytes", "error-bytes"),
            cwd=tmp_path,
            env=os.environ,
            log_stem=stem,
        )
    # Then: both streams reach standard error and each still has its own log.
    assert status == 0
    assert capfd.readouterr() == ("", "out-byteserror-bytes")
    assert (tmp_path / "rust_burn.build.0.stdout.log").read_bytes() == b"out-bytes"
    assert (tmp_path / "rust_burn.build.0.stderr.log").read_bytes() == b"error-bytes"


@pytest.mark.parametrize(
    "disk",
    (pytest.param("/dev/full", id="full-disk"), pytest.param(None, id="writable-disk")),
)
def test_should_forward_each_chunk_before_copying_it_when_a_command_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    disk: str | None,
) -> None:
    # Given: logs on a full disk (/dev/full refuses every write with ENOSPC) or a writable one,
    # and a spy on every write the forwarder makes.
    log_descriptors: set[int] = set()
    real_open, real_write = execution_resources._open_log, execution_resources._write_all

    def open_log(path: Path) -> FileIO:
        log = real_open(path) if disk is None else FileIO(disk, "w")
        log_descriptors.add(log.fileno())
        return log

    writes: list[tuple[str, bytes]] = []

    def write_all(descriptor: int, data: bytes) -> None:
        writes.append(("log" if descriptor in log_descriptors else "forwarded", bytes(data)))
        real_write(descriptor, data)

    monkeypatch.setattr(execution_resources, "_open_log", open_log)
    monkeypatch.setattr(execution_resources, "_write_all", write_all)
    # When: a child writes to both streams and exits with its own status.
    status = execution_resources.run_forwarded(
        (sys.executable, "-c", f"{_WRITER}; raise SystemExit({_CHILD_STATUS})", "kept", "also"),
        cwd=tmp_path,
        env=os.environ,
        log_stem=tmp_path / "quality_tools.test.0",
    )
    # Then: every copy follows the forwarded write of the same chunk, so a failing log never
    # costs output, and the child finished normally with every byte forwarded.
    assert status == _CHILD_STATUS
    copies = [index for index, (target, _data) in enumerate(writes) if target == "log"]
    assert copies
    for index in copies:
        assert index > 0 and writes[index - 1] == ("forwarded", writes[index][1])
    forwarded = capfd.readouterr()
    assert forwarded.out == "kept" and forwarded.err.startswith("also")


def test_should_name_each_incomplete_log_when_its_disk_refuses_a_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: every per-command log opened on a full disk.
    monkeypatch.setattr(execution_resources, "_open_log", lambda _path: FileIO("/dev/full", "w"))
    stem = tmp_path / "quality_tools.test.0"
    # When: the real forwarder runs a child that writes to both streams.
    status = execution_resources.run_forwarded(
        (sys.executable, "-c", _WRITER, "kept", "also"), cwd=tmp_path, env=os.environ, log_stem=stem
    )
    # Then: the command still passes, and standard error names each incomplete log and why.
    assert status == 0
    forwarded = capfd.readouterr()
    assert forwarded.out == "kept"
    full = "OSError: [Errno 28] No space left on device"
    assert forwarded.err == "also" + "".join(
        f"command log {stem}.{stream}.log is incomplete: {full}\n"
        for stream in ("stderr", "stdout")
    )


def test_should_name_no_log_when_every_copy_is_complete(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: logs on a writable disk.
    stem = tmp_path / "quality_tools.test.0"
    # When: the forwarder runs a child that writes to both streams.
    status = execution_resources.run_forwarded(
        (sys.executable, "-c", _WRITER, "kept", "also"), cwd=tmp_path, env=os.environ, log_stem=stem
    )
    # Then: standard error carries only the child's own bytes.
    assert status == 0 and capfd.readouterr() == ("kept", "also")


def test_should_log_into_a_fresh_folder_when_a_caller_names_none(tmp_path: Path) -> None:
    # Given: a registered command run without an explicit recording.
    component = _component("quality_tools", "tools/quality", (sys.executable, "-c", "print(1)"))
    # When: the registered executor runs it.
    assert gate_registry.run_registered_gates(tmp_path, (component,))
    # Then: its output is still copied into a new per-invocation folder.
    (folder,) = (tmp_path / "build/quality/command-logs").iterdir()
    assert folder.name.startswith("gates-")
    assert (folder / "quality_tools.format.0.stdout.log").read_text() == "1\n"


def test_should_send_standard_output_to_the_target_when_a_route_names_one(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: an export whose standard output is a raw report file.
    raw = tmp_path / "raw.json"
    # When: the forwarder runs it with that stdout target and a log stem.
    with raw.open("xb") as target:
        status = execution_resources.run_forwarded(
            (sys.executable, "-c", _WRITER, "{}", "export note"),
            cwd=tmp_path,
            env=os.environ,
            log_stem=tmp_path / "cpp_coverage_export",
            route=execution_resources.StreamRoute(stdout_target=target),
        )
    # Then: the report gets standard output; only standard error is forwarded and logged.
    assert status == 0 and raw.read_bytes() == b"{}"
    assert capfd.readouterr() == ("", "export note")
    assert (tmp_path / "cpp_coverage_export.stderr.log").read_bytes() == b"export note"
    assert not (tmp_path / "cpp_coverage_export.stdout.log").exists()
