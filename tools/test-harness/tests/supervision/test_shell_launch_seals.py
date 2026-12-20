"""Memory-seal enforcement when Python omits Linux fcntl seal or memfd attributes."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, sha256_bytes
from kamerton_benchmark.runtime.runtime_identity import capture_launch_host
from kamerton_benchmark.supervision import shell_launch, worker_guard
from kamerton_benchmark.supervision.shell_launch import authenticated_shell_launch

from .test_benchmark_shell_launch import run_shell, shell_fixture

_LINUX_F_ADD_SEALS = 1033
_LINUX_F_GET_SEALS = 1034
_LINUX_F_SEAL_SEAL = 1
_LINUX_F_SEAL_SHRINK = 2
_LINUX_F_SEAL_GROW = 4
_LINUX_F_SEAL_WRITE = 8
_ALL_REQUIRED_SEALS = (
    _LINUX_F_SEAL_SEAL | _LINUX_F_SEAL_SHRINK | _LINUX_F_SEAL_GROW | _LINUX_F_SEAL_WRITE
)
_LINUX_MFD_CLOEXEC = 1
_LINUX_MFD_ALLOW_SEALING = 2
_LINUX_X86_64_SYS_MEMFD_CREATE = 319
_GUARD_SCRIPT = Path(worker_guard.__file__).resolve()


def _raw_linux_memfd_create(
    name: str,
    flags: int,
    *,
    cdll: Callable[..., ctypes.CDLL] = ctypes.CDLL,
) -> int:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        pytest.skip("raw memfd_create syscall test helper requires Linux x86_64")
    libc = cdll(None, use_errno=True)
    libc.syscall.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_uint]
    libc.syscall.restype = ctypes.c_long
    descriptor = int(libc.syscall(_LINUX_X86_64_SYS_MEMFD_CREATE, name.encode("utf-8"), flags))
    if descriptor < 0:
        error_code = ctypes.get_errno()
        raise OSError(error_code, os.strerror(error_code))
    return descriptor


def _portable_memfd_create(
    name: str,
    flags: int,
    *,
    cdll: Callable[..., ctypes.CDLL] = ctypes.CDLL,
) -> int:
    create = getattr(os, "memfd_create", None)
    if create is not None:
        return int(create(name, flags))
    return _raw_linux_memfd_create(name, flags, cdll=cdll)


def _assert_kernel_seals_enforced(snapshot_fd: int, payload_length: int) -> None:
    observed_seals = fcntl.fcntl(snapshot_fd, _LINUX_F_GET_SEALS)
    assert observed_seals & _ALL_REQUIRED_SEALS == _ALL_REQUIRED_SEALS
    writable = os.open(f"/proc/self/fd/{snapshot_fd}", os.O_RDWR)
    try:
        with pytest.raises(OSError) as write_failure:
            os.write(writable, b"mutated")
        assert write_failure.value.errno == errno.EPERM
        with pytest.raises(OSError) as grow_failure:
            os.ftruncate(writable, payload_length + 32)
        assert grow_failure.value.errno == errno.EPERM
        with pytest.raises(OSError) as shrink_failure:
            os.ftruncate(writable, 1)
        assert shrink_failure.value.errno == errno.EPERM
        with pytest.raises(OSError) as seal_failure:
            fcntl.fcntl(writable, _LINUX_F_ADD_SEALS, _LINUX_F_SEAL_SEAL)
        assert seal_failure.value.errno == errno.EPERM
    finally:
        os.close(writable)


def test_should_enforce_kernel_seals_when_fcntl_seal_attributes_are_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real POSIX launcher and an fcntl module missing Linux seal attributes.
    entry, payload = shell_fixture(tmp_path)
    for attribute in ("F_ADD_SEALS", "F_SEAL_WRITE", "F_SEAL_GROW", "F_SEAL_SHRINK", "F_SEAL_SEAL"):
        monkeypatch.delattr(fcntl, attribute, raising=False)
    monkeypatch.setattr(shell_launch, "_SEALS", shell_launch._compute_seal_mask())
    assert shell_launch._SEALS == _ALL_REQUIRED_SEALS
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        # When: authenticated_shell_launch seals the launcher without fcntl seal attributes.
        with authenticated_shell_launch(
            descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
        ) as shell:
            assert shell is not None
            # Then: the kernel enforces write, grow, shrink and seal immutability and launch works.
            _assert_kernel_seals_enforced(shell.snapshot, len(payload))
            stdout = run_shell(tmp_path, entry, descriptor, shell)
            assert stdout.startswith(b"VERIFIED\n")
    finally:
        os.close(descriptor)


def test_should_enforce_kernel_seals_when_memfd_create_attribute_is_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real POSIX launcher and an os module missing memfd_create and MFD flags.
    entry, payload = shell_fixture(tmp_path)
    for attribute in ("memfd_create", "MFD_CLOEXEC", "MFD_ALLOW_SEALING"):
        monkeypatch.delattr(os, attribute, raising=False)
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        # When: authenticated_shell_launch creates and seals the snapshot via Linux syscall.
        with authenticated_shell_launch(
            descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
        ) as shell:
            assert shell is not None
            # Then: the descriptor is close-on-exec, sealed against write/grow/shrink and launches.
            assert bool(fcntl.fcntl(shell.snapshot, fcntl.F_GETFD) & fcntl.FD_CLOEXEC)
            _assert_kernel_seals_enforced(shell.snapshot, len(payload))
            stdout = run_shell(tmp_path, entry, descriptor, shell)
            assert stdout.startswith(b"VERIFIED\n")
    finally:
        os.close(descriptor)


def test_should_use_stdlib_path_and_propagate_kernel_refusal_when_attributes_are_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: explicit stdlib memfd and seal attributes (portable even on minimal interpreters).
    entry, payload = shell_fixture(tmp_path)
    observed_calls: list[tuple[str, int]] = []
    native_create = getattr(os, "memfd_create", None)
    real_cdll = ctypes.CDLL

    def recording_memfd_create(name: str, flags: int) -> int:
        observed_calls.append((name, flags))
        if native_create is not None:
            return int(native_create(name, flags))
        return _raw_linux_memfd_create(name, flags, cdll=real_cdll)

    def forbidden_cdll(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("ctypes fallback must not execute when os.memfd_create is present")

    monkeypatch.setattr(os, "MFD_CLOEXEC", _LINUX_MFD_CLOEXEC, raising=False)
    monkeypatch.setattr(os, "MFD_ALLOW_SEALING", _LINUX_MFD_ALLOW_SEALING, raising=False)
    monkeypatch.setattr(os, "memfd_create", recording_memfd_create, raising=False)
    monkeypatch.setattr(fcntl, "F_ADD_SEALS", _LINUX_F_ADD_SEALS, raising=False)
    monkeypatch.setattr(shell_launch, "_SEALS", _ALL_REQUIRED_SEALS)
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        # When: authenticated_shell_launch runs with all stdlib attributes available.
        with monkeypatch.context() as scoped_patch:
            scoped_patch.setattr(ctypes, "CDLL", forbidden_cdll)
            with authenticated_shell_launch(
                descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
            ) as shell:
                assert shell is not None
                _assert_kernel_seals_enforced(shell.snapshot, len(payload))
        # Then: stdlib memfd_create runs directly without ctypes, and kernel ENOSYS is not masked.
        assert observed_calls == [
            ("kamerton-verified-launcher", _LINUX_MFD_CLOEXEC | _LINUX_MFD_ALLOW_SEALING)
        ]

        def refusing_memfd_create(name: str, flags: int) -> int:
            del name, flags
            raise OSError(errno.ENOSYS, "Function not implemented")

        monkeypatch.setattr(os, "memfd_create", refusing_memfd_create, raising=False)
        with (
            pytest.raises(OSError) as failure,
            authenticated_shell_launch(
                descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
            ),
        ):
            pytest.fail("kernel ENOSYS refusal must propagate without fallback")
        assert failure.value.errno == errno.ENOSYS
    finally:
        os.close(descriptor)


@pytest.mark.parametrize(
    ("snapshot_kind", "expected_code"),
    [
        pytest.param("sealed-readonly", 0, id="sealed-readonly-snapshot-launches"),
        pytest.param("unsealed-readonly", 127, id="unsealed-readonly-snapshot-refused"),
        pytest.param("sealed-writable", 127, id="sealed-writable-snapshot-refused"),
    ],
)
def test_should_verify_snapshot_in_guard_script_subprocess_when_fcntl_attributes_are_absent(
    tmp_path: Path,
    snapshot_kind: str,
    expected_code: int,
) -> None:
    # Given: a standalone worker_guard.py subprocess whose sitecustomize proves fcntl was stripped.
    entry, payload = shell_fixture(tmp_path)
    hook_dir = tmp_path / "strip_fcntl"
    hook_dir.mkdir()
    proof_path = tmp_path / "stripped-proof.json"
    (hook_dir / "sitecustomize.py").write_text(
        "import fcntl, json, os\n"
        "from pathlib import Path\n"
        "names = ('F_GET_SEALS', 'F_SEAL_WRITE', 'F_SEAL_GROW', 'F_SEAL_SHRINK', 'F_SEAL_SEAL')\n"
        "for name in names:\n"
        "    if hasattr(fcntl, name):\n"
        "        delattr(fcntl, name)\n"
        "Path(os.environ['KAMERTON_STRIP_PROOF']).write_text(\n"
        "    json.dumps({'remaining': [name for name in names if hasattr(fcntl, name)]}),\n"
        "    encoding='utf-8',\n"
        ")\n",
        encoding="utf-8",
    )
    descriptor = os.open(entry, os.O_RDONLY)
    interpreter = os.open(Path("/bin/sh").resolve(strict=True), os.O_RDONLY)
    writable = _portable_memfd_create(
        "guard-subprocess-snapshot", _LINUX_MFD_CLOEXEC | _LINUX_MFD_ALLOW_SEALING
    )
    snapshot = -1
    try:
        os.write(writable, payload)
        if snapshot_kind != "unsealed-readonly":
            fcntl.fcntl(writable, _LINUX_F_ADD_SEALS, _ALL_REQUIRED_SEALS)
        if snapshot_kind == "sealed-writable":
            snapshot = os.dup(writable)
        else:
            snapshot = os.open(f"/proc/self/fd/{writable}", os.O_RDONLY)
        os.close(writable)
        writable = -1
        for inherited in (descriptor, snapshot, interpreter):
            os.set_inheritable(inherited, True)
        # When: the real worker_guard.py script executes by absolute path in a child interpreter.
        result = subprocess.run(
            [
                sys.executable,
                os.fspath(_GUARD_SCRIPT),
                str(descriptor),
                "capabilities",
                str(entry),
                json.dumps([str(entry)]),
                json.dumps([snapshot, interpreter]),
            ],
            cwd=tmp_path,
            env={
                "PATH": "",
                "PYTHONPATH": str(hook_dir),
                "KAMERTON_STRIP_PROOF": str(proof_path),
            },
            pass_fds=(descriptor, snapshot, interpreter),
            capture_output=True,
            timeout=15,
            check=False,
        )
        # Then: sitecustomize actually stripped all five fcntl names, and only sealed-readonly ran.
        assert json.loads(proof_path.read_text(encoding="utf-8")) == {"remaining": []}
        assert result.returncode == expected_code
        if expected_code == 0:
            assert result.stdout.startswith(b"VERIFIED\n")
        else:
            assert result.stdout == b""
    finally:
        for open_fd in (writable, snapshot, interpreter, descriptor):
            if open_fd >= 0:
                os.close(open_fd)


def test_should_refuse_missing_attributes_when_platform_is_not_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a non-Linux platform where fcntl seal and memfd attributes are absent.
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delattr(fcntl, "F_ADD_SEALS", raising=False)
    monkeypatch.delattr(os, "memfd_create", raising=False)
    monkeypatch.setattr(os, "MFD_CLOEXEC", _LINUX_MFD_CLOEXEC, raising=False)
    monkeypatch.setattr(os, "MFD_ALLOW_SEALING", _LINUX_MFD_ALLOW_SEALING, raising=False)
    # When: Linux-only fallback helpers are invoked outside Linux.
    # Then: both helpers refuse with BENCH_ENGINE_LAUNCH rather than guessing constants.
    with pytest.raises(BenchmarkError, match=r"fcntl seal attributes are unavailable"):
        shell_launch._add_seals_linux(0)
    with pytest.raises(BenchmarkError, match=r"memfd_create is unavailable"):
        shell_launch._create_sealable_memfd_linux("non-linux")
    monkeypatch.delattr(os, "MFD_CLOEXEC", raising=False)
    with pytest.raises(BenchmarkError, match=r"memfd_create is unavailable"):
        shell_launch._create_sealable_memfd_linux("non-linux-flags")


def test_should_compute_valid_mask_without_fallback_when_only_seal_member_is_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: F_ADD_SEALS is present, only F_SEAL_WRITE is missing from fcntl.
    entry, payload = shell_fixture(tmp_path)
    monkeypatch.setattr(fcntl, "F_ADD_SEALS", _LINUX_F_ADD_SEALS, raising=False)
    monkeypatch.delattr(fcntl, "F_SEAL_WRITE", raising=False)
    recomputed = shell_launch._compute_seal_mask()
    assert recomputed == _ALL_REQUIRED_SEALS
    monkeypatch.setattr(shell_launch, "_SEALS", recomputed)
    real_fcntl = fcntl.fcntl
    seal_calls: list[tuple[int, object]] = []

    def recording_fcntl(fd: int, op: int, arg: int = 0) -> int:
        if op == _LINUX_F_ADD_SEALS:
            seal_calls.append((op, arg))
        return int(real_fcntl(fd, op, arg))

    def forbidden_fallback(_descriptor: int) -> None:
        raise AssertionError("_add_seals_linux must not run when F_ADD_SEALS and mask exist")

    monkeypatch.setattr(fcntl, "fcntl", recording_fcntl)
    monkeypatch.setattr(shell_launch, "_add_seals_linux", forbidden_fallback)
    descriptor = os.open(entry, os.O_RDONLY)
    try:
        # When: authenticated_shell_launch seals the launcher with F_ADD_SEALS present.
        with authenticated_shell_launch(
            descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
        ) as shell:
            assert shell is not None
            # Then: fcntl runs once with the valid integer mask (never None), and seals hold.
            assert seal_calls == [(_LINUX_F_ADD_SEALS, _ALL_REQUIRED_SEALS)]
            _assert_kernel_seals_enforced(shell.snapshot, len(payload))

        # And a genuine TypeError from fcntl.fcntl propagates instead of invoking fallback.
        def failing_fcntl(_fd: int, _op: int, _arg: object = 0) -> int:
            raise TypeError("unexpected fcntl argument error")

        monkeypatch.setattr(fcntl, "fcntl", failing_fcntl)
        with (
            pytest.raises(TypeError, match="unexpected fcntl argument error"),
            authenticated_shell_launch(
                descriptor, sha256_bytes(payload), capture_launch_host(Path("/bin/sh"))
            ),
        ):
            pytest.fail("real TypeError from fcntl.fcntl must propagate")
    finally:
        os.close(descriptor)

    # And on non-Linux with F_SEAL_WRITE absent and F_ADD_SEALS present, _compute_seal_mask is None
    # and _sealed_snapshot refuses without passing None to fcntl.
    monkeypatch.setattr(sys, "platform", "darwin")
    assert shell_launch._compute_seal_mask() is None


def test_should_not_recurse_in_raw_memfd_helper_when_os_memfd_create_was_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: os.memfd_create is absent before a test installs a patched os.memfd_create.
    monkeypatch.delattr(os, "memfd_create", raising=False)
    calls = 0

    def wrapped(name: str, flags: int) -> int:
        nonlocal calls
        calls += 1
        return _raw_linux_memfd_create(name, flags)

    monkeypatch.setattr(os, "memfd_create", wrapped, raising=False)
    # When: the wrapped creator runs.
    descriptor = os.memfd_create(
        "non-recursive-test", _LINUX_MFD_CLOEXEC | _LINUX_MFD_ALLOW_SEALING
    )
    try:
        # Then: it invokes the raw syscall helper directly once without recursing.
        assert calls == 1
        assert descriptor >= 0
    finally:
        os.close(descriptor)
