"""Real POSIX shell custody controls; no engine math or benchmark timing."""

from __future__ import annotations

import errno
import fcntl
import os
import shlex
import sys
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_memory import validate_memory
from kamerton_benchmark.machine.measurement_memory_observer import MemorySampler
from kamerton_benchmark.runtime.runtime_identity import capture_launch_host
from kamerton_benchmark.streams import verify_stream_record
from kamerton_benchmark.supervision.process_supervision import UtilizationSampler
from kamerton_benchmark.supervision.shell_launch import ShellLaunch, authenticated_shell_launch
from kamerton_benchmark.supervision.worker import (
    EngineInvocation,
    LaunchBinding,
    LaunchObservation,
    WorkerClient,
    _run_engine,
)

_DESCRIPTOR_QUERY = """
import fcntl
import os
for name in os.listdir("/proc/self/fd"):
    try:
        descriptor = int(name)
        target = os.readlink("/proc/self/fd/" + name)
        if descriptor > 2:
            print(target, fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE)
    except OSError:
        pass
"""


def shell_fixture(root: Path) -> tuple[Path, bytes]:
    """A real $0 launcher with a dirname-equivalent expansion and exact-byte marker."""
    entry = root / "build/bin/launcher"
    entry.parent.mkdir(parents=True)
    payload = (
        "#!/bin/sh\n"
        'if [ -n "${BASH_VERSION-}" ]; then\n'
        '  case ":$SHELLOPTS:" in *:posix:*) ;; *) exit 17 ;; esac\n'
        "fi\n"
        'printf "VERIFIED\\n%s\\n%s\\n" "$0" "${0%/*}"\nprintf "%s\\n" "$@"\n'
    ).encode("ascii")
    entry.write_bytes(payload)
    entry.chmod(0o755)
    return entry, payload


def run_shell(
    root: Path,
    entry: Path,
    descriptor: int,
    shell: ShellLaunch,
    memory: MemorySampler | None = None,
) -> bytes:
    """Use the existing supervisor/guard, not a replacement command runner."""
    work = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        stdout, stderr, outcome, cleanup, exit_code = _run_engine(
            descriptor,
            work,
            work,
            EngineInvocation("capabilities", str(entry), 5000),
            LaunchObservation(UtilizationSampler(enabled=False), (str(entry),), shell, memory),
        )
        assert (stderr, outcome, cleanup, exit_code) == (
            b"",
            "completed",
            "linux_subreaper_procfs_no_survivor_observed",
            0,
        )
        return stdout
    finally:
        os.close(work)


def test_should_confirm_memory_exec_floor_when_a_sealed_shell_launcher_runs(tmp_path: Path) -> None:
    # Given: an actual sealed launcher and a memory observer without a live procfs fallback.
    entry, payload = shell_fixture(tmp_path)
    descriptor = os.open(entry, os.O_RDONLY | os.O_CLOEXEC)
    sampler = MemorySampler(
        proc_root=tmp_path / "no-proc", sys_root=tmp_path / "no-sys", observe_graphics=False
    )
    try:
        with authenticated_shell_launch(
            descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
        ) as shell:
            assert shell is not None
            # When: the existing shell launch path shares the ready/floor/exec-close status fd.
            stdout = run_shell(tmp_path, entry, descriptor, shell, sampler)
    finally:
        os.close(descriptor)
    # Then: the launch succeeds and the root's memory decision uses its confirmed floor.
    document = sampler.finish()
    validate_memory(document)
    reading = require_object(document["process_high_water"], "HWM")
    assert stdout.startswith(b"VERIFIED\n") and reading["attempt_count"] == 1
    assert reading["reason"] != "guard_exec_floor_unavailable"


def test_should_preserve_shipping_shell_arguments_when_worker_client_executes_launcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an actual executable POSIX launcher and its bound shell digest.
    entry, payload = shell_fixture(tmp_path)
    monkeypatch.setenv("PATH", "")
    (tmp_path / "probe/outputs").mkdir(parents=True)
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        # When: the real worker controller and child guard execute this shipping path.
        with WorkerClient.for_route(
            descriptor,
            sha256_bytes(payload),
            tmp_path,
            LaunchBinding("julia", (str(entry),), None, capture_launch_host(Path("/bin/sh"))),
        ) as worker:
            response = worker.execute("probe", 5, "capabilities", measure=False)
        # Then: source custody, POSIX mode, $0, dirname, $@ and untimed cleanup all survive.
        assert (response["status"], response["exit_code"], response["duration_ns"]) == (
            "succeeded",
            0,
            None,
        )
        assert verify_stream_record(tmp_path / "probe", response["stderr"], "stderr") == b""
        stdout = require_object(response["stdout"], "stdout")
        assert "base64" not in stdout
        assert verify_stream_record(tmp_path / "probe", stdout, "stdout").decode().splitlines() == [
            "VERIFIED",
            str(entry),
            str(entry.parent),
            "capabilities",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ]
        assert (
            response["descendant_cleanup_status"] == "linux_subreaper_procfs_no_survivor_observed"
        )
    finally:
        os.close(descriptor)


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param(None, id="absent-prefix"),
        pytest.param(("launcher", "-O0"), id="extra-prefix-argument"),
    ],
)
def test_should_refuse_shell_when_guard_prefix_is_not_exact_shipping_path(
    tmp_path: Path,
    prefix: tuple[str, ...] | None,
) -> None:
    # Given: a sealed real launcher with an absent or multi-argument shipping prefix.
    entry, payload = shell_fixture(tmp_path)
    descriptor = os.open(entry, os.O_RDONLY)
    work = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with authenticated_shell_launch(
            descriptor,
            sha256_bytes(payload),
            capture_launch_host(Path("/bin/sh")),
        ) as shell:
            assert shell is not None
            # When: the existing worker path joins the shell snapshot to the guard prefix.
            with pytest.raises(
                BenchmarkError, match="POSIX launcher requires its exact path prefix"
            ) as failure:
                _run_engine(
                    descriptor,
                    work,
                    work,
                    EngineInvocation("capabilities", str(entry), 5000),
                    LaunchObservation(UtilizationSampler(enabled=False), prefix, shell),
                )
            # Then: the prefix-specific refusal fires before spawning an engine.
            assert failure.value.code == "BENCH_ENGINE_LAUNCH"
    finally:
        os.close(work)
        os.close(descriptor)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("unchanged", id="shipping-path"),
        pytest.param("replace", id="replaced-path"),
        pytest.param("write", id="in-place-write"),
    ],
)
def test_should_source_verified_bytes_when_shipping_path_or_inode_is_rewritten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    # Given: a real POSIX launcher and the exact digest of the bytes that will be sealed.
    entry, payload = shell_fixture(tmp_path)
    monkeypatch.setenv("PATH", "")
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        with authenticated_shell_launch(
            descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
        ) as shell:
            assert shell is not None
            if mutation == "replace":
                entry.rename(entry.with_name("original"))
                entry.write_bytes(b"#!/bin/sh\nprintf 'REPLACEMENT\\n'\n")
            elif mutation == "write":
                entry.write_bytes(b"#!/bin/sh\nprintf 'IN_PLACE\\n'\n")
            # When: the existing guard sources only the sealed snapshot, never the changed pathname.
            stdout = run_shell(tmp_path, entry, descriptor, shell)
            # Then: shipping $0, dirname and $@ survive while verified bytes remain immutable.
            assert stdout.decode().splitlines() == [
                "VERIFIED",
                str(entry),
                str(entry.parent),
                "capabilities",
                "--request",
                "request.json",
                "--report",
                "outputs/report.json",
            ]
    finally:
        os.close(descriptor)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("unsealed", id="unsealed-snapshot"),
        pytest.param("writable", id="writable-snapshot-descriptor"),
    ],
)
def test_should_refuse_guard_when_snapshot_is_not_sealed_and_readonly(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: an otherwise authenticated shell launch with one invalid snapshot-fd property.
    entry, payload = shell_fixture(tmp_path)
    descriptor = os.open(entry, os.O_RDONLY)
    work = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    invalid = os.memfd_create("invalid-snapshot", os.MFD_ALLOW_SEALING)
    try:
        os.write(invalid, payload)
        if mutation == "unsealed":
            readonly = os.open(f"/proc/self/fd/{invalid}", os.O_RDONLY)
            os.close(invalid)
            invalid = readonly
        else:
            seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
            fcntl.fcntl(invalid, fcntl.F_ADD_SEALS, seals)
        with authenticated_shell_launch(
            descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
        ) as shell:
            assert shell is not None
            # When: the existing exec guard receives the invalid descriptor.
            stdout, _stderr, outcome, _cleanup, exit_code = _run_engine(
                descriptor,
                work,
                work,
                EngineInvocation("capabilities", str(entry), 5000),
                LaunchObservation(
                    UtilizationSampler(enabled=False),
                    (str(entry),),
                    ShellLaunch(invalid, shell.interpreter),
                ),
            )
            # Then: no script is sourced and the guard refuses with its existing exit code.
            assert (stdout, outcome, exit_code) == (b"", "completed", 127)
    finally:
        os.close(invalid)
        os.close(work)
        os.close(descriptor)


def test_should_refuse_launch_when_authenticated_shell_digest_changes(tmp_path: Path) -> None:
    # Given: a recognized launcher and a changed bound interpreter identity.
    entry, payload = shell_fixture(tmp_path)
    descriptor = os.open(entry, os.O_RDONLY)
    identity = capture_launch_host(Path("/bin/sh")) | {"sha256": "e" * 64}
    try:
        # When: the helper authenticates the actual resolved shell before any guard starts.
        with (
            pytest.raises(BenchmarkError, match="bound shell interpreter changed") as failure,
            authenticated_shell_launch(descriptor, sha256_bytes(payload), identity),
        ):
            pytest.fail("changed interpreter admitted")
        # Then: /bin/sh cannot select another unbound interpreter.
        assert failure.value.code == "BENCH_ENGINE_LAUNCH"
    finally:
        os.close(descriptor)


def test_should_refuse_snapshot_when_original_launcher_is_not_executable(tmp_path: Path) -> None:
    # Given: the correct script bytes but revoked executable permission on their original inode.
    entry, payload = shell_fixture(tmp_path)
    entry.chmod(0o644)
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        # When: snapshot preparation preserves the existing executable permission requirement.
        with (
            pytest.raises(
                BenchmarkError, match="launcher is not a singly-linked executable file"
            ) as failure,
            authenticated_shell_launch(
                descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
            ),
        ):
            pytest.fail("non-executable script admitted")
        # Then: sourcing is not a permission bypass.
        assert failure.value.code == "BENCH_ENGINE_LAUNCH"
    finally:
        os.close(descriptor)


def test_should_retain_only_readonly_snapshot_when_launcher_execs_descendant(
    tmp_path: Path,
) -> None:
    # Given: a shell launcher that execs a stand-in interpreter to enumerate inherited fds.
    entry, _payload = shell_fixture(tmp_path)
    code = _DESCRIPTOR_QUERY
    payload = ('#!/bin/sh\nexec "' + sys.executable + '" -c ' + shlex.quote(code) + "\n").encode()
    entry.write_bytes(payload)
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        with authenticated_shell_launch(
            descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
        ) as shell:
            assert shell is not None
            writable = os.open(f"/proc/self/fd/{shell.snapshot}", os.O_RDWR)
            try:
                with pytest.raises(OSError) as failure:
                    os.write(writable, b"changed")
                assert failure.value.errno == errno.EPERM
            finally:
                os.close(writable)
            # When: the same guard executes the launcher and its descendant.
            stdout = run_shell(tmp_path, entry, descriptor, shell)
            # Then: only one sealed, read-only script fd survives; source/shell/work fds do not.
            lines = stdout.decode().splitlines()
            assert len(lines) == 1
            assert lines[0] == "/memfd:kamerton-verified-launcher (deleted) " + str(os.O_RDONLY)
    finally:
        os.close(descriptor)


@pytest.mark.parametrize(
    "mutation,message",
    [
        pytest.param("header", "bound shell differs from executable form", id="non-posix-header"),
        pytest.param(
            "digest",
            "POSIX launcher requires authenticated shell",
            id="missing-authenticated-digest",
        ),
        pytest.param(
            "bytes", "exact launcher snapshot differs from bound bytes", id="write-before-snapshot"
        ),
        pytest.param(
            "links",
            "launcher is not a singly-linked executable file",
            id="multiply-linked-launcher",
        ),
    ],
)
def test_should_refuse_snapshot_when_launcher_custody_is_invalid(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    # Given: a bound shell and one invalid script-form, byte or inode custody condition.
    entry, payload = shell_fixture(tmp_path)
    digest = sha256_bytes(payload) if mutation != "digest" else None
    if mutation == "header":
        entry.write_bytes(payload.replace(b"#!/bin/sh", b"#!/bin/bash"))
    elif mutation == "bytes":
        entry.write_bytes(payload + b"printf 'UNVERIFIED\\n'\n")
    elif mutation == "links":
        entry.with_name("other").hardlink_to(entry)
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        # When: preparation authenticates the snapshot before executing any shell.
        with (
            pytest.raises(BenchmarkError, match=message) as failure,
            authenticated_shell_launch(descriptor, digest, capture_launch_host(Path("/bin/sh"))),
        ):
            pytest.fail("invalid script custody admitted")
        # Then: malformed or changed inputs cannot enter the sealed execution path.
        assert failure.value.code == "BENCH_ENGINE_LAUNCH"
    finally:
        os.close(descriptor)
