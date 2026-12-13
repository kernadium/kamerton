"""OS math (glibc/libm), C++ runtime, and system OpenBLAS versions in machine identity."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.machine.machine_identity import observe_machine_identity
from kamerton_benchmark.machine.os_libraries import default_library_dirs, observe_os_libraries
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)

from . import session_repo_support
from .time_budget.test_time_budget_report import _session_raw

measured_bundle = session_repo_support.measured_bundle
_ROOT = Path(__file__).resolve().parents[4]
_COMMIT = "c0" * 20
_TWO_OPENBLAS_ENTRIES = 2


def test_should_record_host_os_libraries_when_machine_identity_is_observed_without_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a closed PATH environment with zero external tools reachable on PATH.
    monkeypatch.setenv("PATH", "")
    # When: observe_machine_identity inspects this Linux host.
    machine = observe_machine_identity(None)
    # Then: OS math library (glibc/libm), libstdc++, libc++ status, and system OpenBLAS are present.
    os_libs = require_object(machine["os_libraries"], "os_libraries")
    c_math = require_object(os_libs["c_math"], "c_math")
    assert c_math["status"] == "observed"
    assert c_math["implementation"] == "glibc"
    assert isinstance(c_math["version"], str) and c_math["version"]
    cpp_runtime = require_object(os_libs["cpp_runtime"], "cpp_runtime")
    libstdcxx = require_object(cpp_runtime["libstdcxx"], "libstdcxx")
    assert libstdcxx["status"] == "observed"
    assert isinstance(libstdcxx["version"], str) and libstdcxx["version"]
    assert isinstance(libstdcxx["max_abi_tag"], str)
    assert libstdcxx["max_abi_tag"].startswith("GLIBCXX_")
    libcxx = require_object(cpp_runtime["libcxx"], "libcxx")
    assert libcxx["status"] in {"observed", "absent"}
    system_openblas = require_object(os_libs["system_openblas"], "system_openblas")
    assert system_openblas["status"] in {"observed", "absent"}
    assert isinstance(system_openblas["libraries"], list)


def test_should_observe_and_deduplicate_libraries_when_synthetic_dirs_provide_them(
    tmp_path: Path,
) -> None:
    # Given: two library roots with symlinks pointing at the same targets, plus Debian subdirs.
    usr_lib = tmp_path / "usr/lib64"
    alias_lib = tmp_path / "lib64"
    debian_blas = tmp_path / "usr/lib/x86_64-linux-gnu/openblas-pthread"
    usr_lib.mkdir(parents=True)
    debian_blas.mkdir(parents=True)
    alias_lib.symlink_to(usr_lib, target_is_directory=True)

    (usr_lib / "libm.so.6").write_bytes(b"\x7fELFstub-libm")
    (usr_lib / "libm.so").write_bytes(b"/* GNU ld script */\nGROUP ( /lib64/libm.so.6 )\n")
    stdcxx_real = usr_lib / "libstdc++.so.6.0.36"
    stdcxx_real.write_bytes(b"\x7fELF...GLIBCXX_3.4.30\x00GLIBCXX_3.4.36\x00")
    (usr_lib / "libstdc++.so.6").symlink_to(stdcxx_real.name)
    cxx_real = usr_lib / "libc++.so.1.0"
    cxx_real.write_bytes(b"\x7fELFstub-libcxx")
    (usr_lib / "libc++.so.1").symlink_to(cxx_real.name)
    fedora_blas = usr_lib / "libopenblaso-r0.3.29.so"
    fedora_blas.write_bytes(b"\x7fELFstub-openblas")
    (usr_lib / "libopenblaso.so.0").symlink_to(fedora_blas.name)
    (debian_blas / "libopenblas.so.0").write_bytes(b"\x7fELF...OpenBLAS 0.3.28\x00")

    # When: observe_os_libraries inspects those roots with an explicit glibc confstr string.
    observed = observe_os_libraries(
        library_dirs=(alias_lib, usr_lib, tmp_path / "usr/lib/x86_64-linux-gnu"),
        gnu_libc_version="glibc 2.43",
    )

    # Then: every library is recorded once with its resolved realpath and exact version.
    assert observed["c_math"] == {
        "status": "observed",
        "implementation": "glibc",
        "version": "2.43",
        "libm_path": str(usr_lib / "libm.so.6"),
    }
    cpp_runtime = require_object(observed["cpp_runtime"], "cpp_runtime")
    assert cpp_runtime["libstdcxx"] == {
        "status": "observed",
        "version": "6.0.36",
        "max_abi_tag": "GLIBCXX_3.4.36",
        "path": str(stdcxx_real),
    }
    assert cpp_runtime["libcxx"] == {
        "status": "observed",
        "version": "1.0",
        "path": str(cxx_real),
    }
    openblas = require_object(observed["system_openblas"], "system_openblas")
    assert openblas["status"] == "observed"
    entries = require_array(openblas["libraries"], "openblas libraries")
    assert len(entries) == _TWO_OPENBLAS_ENTRIES
    by_name = {str(require_object(item, "entry")["name"]): item for item in entries}
    assert by_name["libopenblaso-r0.3.29.so"] == {
        "name": "libopenblaso-r0.3.29.so",
        "version": "0.3.29",
        "path": str(fedora_blas),
    }
    assert by_name["libopenblas.so.0"] == {
        "name": "libopenblas.so.0",
        "version": "0.3.28",
        "path": str(debian_blas / "libopenblas.so.0"),
    }


def test_should_report_honest_absent_and_unavailable_status_when_libraries_are_missing(
    tmp_path: Path,
) -> None:
    # Given: an empty library root and a root containing unversioned shared libraries.
    empty = tmp_path / "empty"
    empty.mkdir()
    unversioned = tmp_path / "unversioned"
    unversioned.mkdir()
    (unversioned / "libm.so.6").write_bytes(b"\x7fELF")
    (unversioned / "libstdc++.so.6").write_bytes(b"\x7fELF")
    (unversioned / "libc++.so.1").write_bytes(b"\x7fELF")
    # When: observe_os_libraries inspects both roots without glibc confstr.
    absent = observe_os_libraries(library_dirs=(empty,), gnu_libc_version="")
    unavailable = observe_os_libraries(library_dirs=(unversioned,), gnu_libc_version="")
    # Then: absent libraries report absent, and unversioned files report unavailable honestly.
    assert absent == {
        "c_math": {
            "status": "absent",
            "implementation": None,
            "version": None,
            "libm_path": None,
        },
        "cpp_runtime": {
            "libstdcxx": {
                "status": "absent",
                "version": None,
                "max_abi_tag": None,
                "path": None,
            },
            "libcxx": {"status": "absent", "version": None, "path": None},
        },
        "system_openblas": {"status": "absent", "libraries": []},
    }
    assert require_object(unavailable["c_math"], "c_math")["status"] == "unavailable"
    cpp_runtime = require_object(unavailable["cpp_runtime"], "cpp_runtime")
    assert require_object(cpp_runtime["libstdcxx"], "libstdcxx")["status"] == "unavailable"
    assert require_object(cpp_runtime["libcxx"], "libcxx")["status"] == "unavailable"


@pytest.mark.parametrize(
    ("multiarch", "machine"),
    (
        pytest.param("aarch64-linux-gnu", "aarch64", id="debian-arm64-multiarch"),
        pytest.param("", "arm64", id="machine-alias-without-sysconfig-multiarch"),
    ),
)
def test_should_discover_non_x86_multiarch_libraries_when_arm64_layout_is_used(
    tmp_path: Path, multiarch: str, machine: str
) -> None:
    # Given: a Debian arm64 directory layout with zero x86_64 or /lib64 libraries.
    arm_lib = tmp_path / "usr/lib/aarch64-linux-gnu"
    arm_blas = arm_lib / "openblas-pthread"
    arm_blas.mkdir(parents=True)
    (arm_lib / "libm.so.6").write_bytes(b"\x7fELFstub-arm64-libm")
    stdcxx_real = arm_lib / "libstdc++.so.6.0.33"
    stdcxx_real.write_bytes(b"\x7fELF...GLIBCXX_3.4.33\x00")
    (arm_lib / "libstdc++.so.6").symlink_to(stdcxx_real.name)
    cxx_real = arm_lib / "libc++.so.1.0"
    cxx_real.write_bytes(b"\x7fELFstub-arm64-libcxx")
    (arm_lib / "libc++.so.1").symlink_to(cxx_real.name)
    (arm_blas / "libopenblas.so.0").write_bytes(b"\x7fELF...OpenBLAS 0.3.28\x00")
    # When: observe_os_libraries derives default directories for the arm64 host.
    observed = observe_os_libraries(
        root=tmp_path,
        multiarch=multiarch,
        machine=machine,
        gnu_libc_version="glibc 2.39",
    )
    # Then: all arm64 math, C++ runtime, and system OpenBLAS libraries are observed cleanly.
    assert observed["c_math"] == {
        "status": "observed",
        "implementation": "glibc",
        "version": "2.39",
        "libm_path": str(arm_lib / "libm.so.6"),
    }
    cpp_runtime = require_object(observed["cpp_runtime"], "cpp_runtime")
    assert cpp_runtime["libstdcxx"] == {
        "status": "observed",
        "version": "6.0.33",
        "max_abi_tag": "GLIBCXX_3.4.33",
        "path": str(stdcxx_real),
    }
    assert cpp_runtime["libcxx"] == {
        "status": "observed",
        "version": "1.0",
        "path": str(cxx_real),
    }
    openblas = require_object(observed["system_openblas"], "system_openblas")
    assert openblas["status"] == "observed"
    assert openblas["libraries"] == [
        {
            "name": "libopenblas.so.0",
            "version": "0.3.28",
            "path": str(arm_blas / "libopenblas.so.0"),
        }
    ]


def test_should_discover_ld_so_conf_dirs_when_non_x86_host_declares_them(
    tmp_path: Path,
) -> None:
    # Given: a custom riscv64 library directory declared only via /etc/ld.so.conf.d/*.conf.
    conf_dir = tmp_path / "etc/ld.so.conf.d"
    conf_dir.mkdir(parents=True)
    (tmp_path / "etc/ld.so.conf").write_text("include ld.so.conf.d/*.conf\n", encoding="utf-8")
    (conf_dir / "riscv64.conf").write_text("/fixture/riscv64-libs\n", encoding="utf-8")
    custom_dir = tmp_path / "fixture/riscv64-libs"
    custom_dir.mkdir(parents=True)
    stdcxx = custom_dir / "libstdc++.so.6.0.34"
    stdcxx.write_bytes(b"\x7fELF...GLIBCXX_3.4.34\x00")
    # When: default_library_dirs and observe_os_libraries inspect the root without multiarch hints.
    dirs, complete = default_library_dirs(root=tmp_path, multiarch="", machine="")
    observed = observe_os_libraries(
        root=tmp_path, multiarch="", machine="", gnu_libc_version="glibc 2.40"
    )
    # Then: the ld.so.conf directory is searched and libstdc++ is observed honestly.
    assert complete is True
    assert custom_dir in dirs
    cpp_runtime = require_object(observed["cpp_runtime"], "cpp_runtime")
    assert cpp_runtime["libstdcxx"] == {
        "status": "observed",
        "version": "6.0.34",
        "max_abi_tag": "GLIBCXX_3.4.34",
        "path": str(stdcxx),
    }


def test_should_report_unavailable_when_platform_library_search_is_incomplete(
    tmp_path: Path, measured_bundle: Path
) -> None:
    # Given: an empty root with no multiarch triplet, no machine name, and no /etc/ld.so.conf.
    # When: observe_os_libraries runs under incomplete platform search metadata.
    observed = observe_os_libraries(root=tmp_path, multiarch="", machine="", gnu_libc_version="")
    # Then: missing libraries report unavailable (never falsely absent) and pass schema validation.
    assert require_object(observed["c_math"], "c_math")["status"] == "unavailable"
    cpp_runtime = require_object(observed["cpp_runtime"], "cpp_runtime")
    assert require_object(cpp_runtime["libstdcxx"], "libstdcxx")["status"] == "unavailable"
    assert require_object(cpp_runtime["libcxx"], "libcxx")["status"] == "unavailable"
    assert require_object(observed["system_openblas"], "system_openblas")["status"] == "unavailable"

    raw = _session_raw(measured_bundle, "scored")
    binding = require_object(raw["binding"], "binding")
    start = require_object(raw["session_start"], "session start")
    machine = observe_machine_identity(None)
    machine["os_libraries"] = observed
    start["machine"] = machine
    start["source_checkout"] = {
        "schema": "kamerton.source-checkout/v1",
        "status": "observed",
        "commit": _COMMIT,
        "consumed_tree": str(binding["source_tree"]),
        "reason": None,
    }
    report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)


def _mutate_os_libraries(report: JsonObject, fault: str) -> None:
    machine = require_object(report["machine"], "machine")
    os_libs = require_object(machine["os_libraries"], "os_libraries")
    if fault == "unknown-os-lib-field":
        os_libs["invented"] = True
    elif fault == "bad-status":
        require_object(os_libs["c_math"], "c_math")["status"] = "guessed"
    elif fault == "missing-openblas":
        os_libs.pop("system_openblas")
    elif fault == "relative-path":
        require_object(os_libs["c_math"], "c_math")["libm_path"] = "relative/libm.so.6"


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param(None, id="intact-live-observation"),
        pytest.param("unknown-os-lib-field", id="unknown-os-lib-field"),
        pytest.param("bad-status", id="bad-status"),
        pytest.param("missing-openblas", id="missing-openblas"),
        pytest.param("relative-path", id="relative-path"),
    ),
)
def test_should_validate_os_libraries_in_machine_record_when_public_schema_runs(
    measured_bundle: Path, fault: str | None
) -> None:
    # Given: a real scored report carrying live observe_machine_identity output with os_libraries.
    raw = _session_raw(measured_bundle, "scored")
    binding = require_object(raw["binding"], "binding")
    start = require_object(raw["session_start"], "session start")
    start["machine"] = observe_machine_identity(None)
    start["source_checkout"] = {
        "schema": "kamerton.source-checkout/v1",
        "status": "observed",
        "commit": _COMMIT,
        "consumed_tree": str(binding["source_tree"]),
        "reason": None,
    }
    report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    if fault is not None:
        _mutate_os_libraries(report, fault)
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }
    # When: the closed public command envelope schema validates the report.
    # Then: intact live os_libraries passes and every planted schema fault fails closed.
    if fault is None:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    else:
        with pytest.raises(BenchmarkError, match="validation failed") as refusal:
            validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
        assert refusal.value.code == "BENCH_PUBLIC_SCHEMA"
