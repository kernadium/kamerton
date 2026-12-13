"""Real descriptor execution and synthetic venv custody, not engine qualification."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    descriptor_identity,
    parse_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.runtime.interpreted_runtime import (
    capture_runtime_identity,
    runtime_query_argv,
    verify_interpreted_binding,
    verify_runtime_identity,
)
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery

from registered_runtimes.test_interpreted_runtime import runtime_binding, runtime_control


@pytest.fixture
def virtual_interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Runtime installations are outside the independent synthetic source repository.
    directory = tmp_path_factory.mktemp("interpreted-runtime") / "venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(directory)
    return directory / "bin/python"


def test_should_preserve_selected_query_path_when_interpreter_is_a_venv_alias(
    tmp_path: Path, virtual_interpreter: Path
) -> None:
    # Given: a selected venv alias whose physical interpreter has a different prefix.
    query = RuntimeQuery(tmp_path, virtual_interpreter, "python_triton", {})
    # When: the existing route-owned package/producer query constructs its launch.
    argv = runtime_query_argv(query)
    # Then: Python locates the selected venv config instead of querying the base installation.
    assert argv[-3] == str(virtual_interpreter)
    assert argv[-3] != str(virtual_interpreter.resolve())


def test_should_preserve_venv_prefix_when_guard_executes_authenticated_physical_descriptor(
    tmp_path: Path, virtual_interpreter: Path
) -> None:
    # Given: a real standard-library venv, with no installed engine or invented qualification.
    producer, packages = runtime_control(tmp_path)
    identity = capture_runtime_identity(tmp_path, virtual_interpreter, producer, packages)
    binding = runtime_binding(identity)
    verify_interpreted_binding(binding, identity)
    # When: the unchanged worker guard executes that inode with the selected logical argv[0].
    facts = descriptor_prefix(virtual_interpreter, identity)
    # Then: the fd-bound interpreter really uses the selected venv, not the physical host prefix.
    assert facts["prefix"] == str(virtual_interpreter.parent.parent)
    assert facts["base"] != facts["prefix"]
    assert require_object(identity["launch"], "launch")["path"] != str(
        virtual_interpreter.resolve()
    )


def descriptor_prefix(virtual_interpreter: Path, identity: JsonObject) -> JsonObject:
    """Execute the existing guard against a real interpreter, without an engine transaction."""
    physical = virtual_interpreter.resolve(strict=True)
    descriptor = os.open(physical, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        assert (
            descriptor_identity(descriptor)[1]
            == require_object(identity["executable"], "binary")["sha256"]
        )
        prefix = [
            str(virtual_interpreter),
            "-c",
            "import json,site,sys; print(json.dumps({'prefix':sys.prefix,"
            "'base':sys.base_prefix,'site_prefixes':site.PREFIXES}))",
        ]
        code = (
            "from kamerton_benchmark.supervision.worker_guard import launch_engine; "
            + f"launch_engine({descriptor},'registered_build','control',{prefix!r})"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], pass_fds=(descriptor,), capture_output=True, check=False
        )
    finally:
        os.close(descriptor)
    assert result.returncode == 0, result.stderr
    return parse_json_bytes(result.stdout, "actual Python prefix")


def test_should_refuse_alongside_mutation_when_real_python_selects_that_config(
    tmp_path: Path, virtual_interpreter: Path
) -> None:
    # Given: both supported config locations exist, with a real venv and synthetic package facts.
    producer, packages = runtime_control(tmp_path)
    alongside = virtual_interpreter.parent / "pyvenv.cfg"
    alongside.write_bytes(
        (virtual_interpreter.parent.parent / "pyvenv.cfg")
        .read_bytes()
        .replace(b"include-system-site-packages = false", b"include-system-site-packages = true")
    )
    expected = capture_runtime_identity(tmp_path, virtual_interpreter, producer, packages)
    # When: actual descriptor execution selects the alongside config, then its bytes change.
    facts = descriptor_prefix(virtual_interpreter, expected)
    assert facts["base"] in require_array(facts["site_prefixes"], "actual site prefixes")
    alongside.write_bytes(alongside.read_bytes() + b"# mutated alongside config\n")
    actual = capture_runtime_identity(tmp_path, virtual_interpreter, producer, packages)
    # Then: the runtime tuple must detect mutation of the configuration Python really loaded.
    with pytest.raises(BenchmarkError, match="tuple changed"):
        verify_runtime_identity(expected, actual)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("config", id="changed-venv-config"),
        pytest.param("interpreter", id="retargeted-interpreter-symlink"),
    ],
)
def test_should_refuse_recheck_when_selected_venv_config_or_binary_alias_changes(
    tmp_path: Path, virtual_interpreter: Path, fault: str
) -> None:
    # Given: an authenticated real binary/config with explicitly synthetic package/source facts.
    producer, packages = runtime_control(tmp_path)
    expected = capture_runtime_identity(tmp_path, virtual_interpreter, producer, packages)
    # When: config bytes change or the logical interpreter is retargeted to another physical file.
    if fault == "config":
        configuration = virtual_interpreter.parent.parent / "pyvenv.cfg"
        configuration.write_bytes(configuration.read_bytes() + b"# tampered\n")
    else:
        other = virtual_interpreter.parent.parent / "other-python"
        shutil.copy2(virtual_interpreter.resolve(), other)
        virtual_interpreter.unlink()
        virtual_interpreter.symlink_to(other)
    actual = capture_runtime_identity(tmp_path, virtual_interpreter, producer, packages)
    # Then: even a same-byte replacement executable is not the retained runtime tuple.
    with pytest.raises(BenchmarkError, match="tuple changed"):
        verify_runtime_identity(expected, actual)


def test_should_replay_retained_config_when_original_venv_is_no_longer_present(
    tmp_path: Path, virtual_interpreter: Path
) -> None:
    # Given: captured venv config bytes and a joined synthetic package/source record.
    producer, packages = runtime_control(tmp_path)
    identity: JsonObject = capture_runtime_identity(
        tmp_path, virtual_interpreter, producer, packages
    )
    binding = runtime_binding(identity)
    # When: original host paths disappear, without changing any retained evidence.
    virtual_interpreter.unlink()
    (virtual_interpreter.parent.parent / "pyvenv.cfg").unlink()
    # Then: hardware-free binding verifies retained bytes and never consults a future installation.
    verify_interpreted_binding(binding, identity)
    candidates = require_array(require_object(identity["launch"], "launch")["pyvenv_cfg"], "cfg")
    assert [require_object(candidate, "config")["path"] for candidate in candidates] == [
        str(virtual_interpreter.parent / "pyvenv.cfg"),
        str(virtual_interpreter.parent.parent / "pyvenv.cfg"),
    ]
    assert require_object(candidates[0], "alongside")["contents"] is None
    assert require_object(candidates[1], "parent")["contents"] is not None


def test_should_refuse_replay_when_absent_alongside_candidate_is_omitted(
    tmp_path: Path, virtual_interpreter: Path
) -> None:
    # Given: both locations were observed, including absence beside the executable.
    producer, packages = runtime_control(tmp_path)
    identity = capture_runtime_identity(tmp_path, virtual_interpreter, producer, packages)
    binding = runtime_binding(identity)
    configurations = require_array(
        require_object(identity["launch"], "launch")["pyvenv_cfg"], "cfg"
    )
    # When: a retained record drops that absence instead of authenticating both candidates.
    configurations.pop(0)
    # Then: hardware-free replay cannot use a partial config search identity.
    with pytest.raises(BenchmarkError, match="both virtual environment candidates required"):
        verify_interpreted_binding(binding, identity)
