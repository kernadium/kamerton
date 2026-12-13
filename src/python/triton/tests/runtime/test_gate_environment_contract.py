"""Given/When/Then contract: python_triton's gate environment matches lock, gates and runtime.

``src/python/triton/python-triton-gate-environment.json`` records every environment variable read
by the pinned PyTorch and Triton wheels and whether the registered ``python_triton`` test gates
unset, set or keep it. This contract proves:

1. The committed file is exact RFC 8785 canonical JSON with valid schema, reasons and entries.
2. Its ``pinned`` versions agree with ``requirements/python_triton-rocm-runtime.lock.txt``.
3. Every ``unset`` variable (other than ``PYTHONPATH``) and every ``set`` variable agrees 100%
   with both ``spec/quality-gates.json`` ``python_triton`` test commands and the generated
   ``tools/native-commands.md`` reference, including ``TRITON_HIP_USE_COEXEC_SCHEDULER``,
   ``ALLOW_LHS_TMEM_LAYOUT_CONVERSION`` and ``PYTORCH_TUNABLEOP_CUBLASLT_REQUESTED_ALGO_COUNT``.
4. Under the pinned ROCm runtime (no GPU execution), every ``torch/...:LINE`` and
   ``triton/...:LINE`` citation, every shared-library string citation and the exact
   ``triton._C.libtriton.get_cache_invalidating_env_vars()`` set match the installed wheels.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import shlex
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, cast

import pytest
import rfc8785

from tests.runtime.hardware_debt_test_support import PROJECT
from tests.runtime.runtime_lock_test_support import (
    REPOSITORY_ROOT,
    RUNTIME_LOCK_PATH,
    parse_runtime_lock,
)

_GATE_ENV_PATH: Final = PROJECT / "python-triton-gate-environment.json"
_QUALITY_GATES_PATH: Final = REPOSITORY_ROOT / "spec/quality-gates.json"
_NATIVE_COMMANDS_PATH: Final = REPOSITORY_ROOT / "tools/native-commands.md"
_SCHEMA: Final = "kamerton.python-triton-gate-environment/v1"
_DISPOSITIONS: Final = frozenset({"kept", "set", "unset"})
_FILE_LINE_RE: Final = re.compile(r"^((?:torch|triton)/[^:]+):(\d+)\Z")
_NOTE_FILE_LINE_RE: Final = re.compile(r"((?:torch|triton)/[A-Za-z0-9_./-]+:\d+)")
_KNOB_ENV_RE: Final = re.compile(
    r"""env_(?:bool|opt_bool|str|opt_str|int|class|str_callable_default)\(\s*["']([A-Z][A-Z0-9_]+)["']"""
)
_PRESERVED_RUNTIME_ENV: Final = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "HOME",
        "PATH",
        "ROCR_VISIBLE_DEVICES",
        "TMPDIR",
        "TRITON_CACHE_DIR",
    }
)
_SHARED_LIBRARY_PATHS: Final[Mapping[str, str]] = {
    "libamdhip64.so.7": "_rocm_sdk_core/lib/libamdhip64.so.7",
    "libc10.so": "torch/lib/libc10.so",
    "libc10_hip.so": "torch/lib/libc10_hip.so",
    "libhsa-runtime64.so.1": "_rocm_sdk_core/lib/libhsa-runtime64.so.1",
    "libtorch_cpu.so": "torch/lib/libtorch_cpu.so",
    "libtorch_hip.so": "torch/lib/libtorch_hip.so",
    "libtorch_python.so": "torch/lib/libtorch_python.so",
    "libtriton.so": "triton/_C/libtriton.so",
}
_REQUIRED_UNSETS: Final = frozenset(
    {
        "ALLOW_LHS_TMEM_LAYOUT_CONVERSION",
        "PYTORCH_TUNABLEOP_CUBLASLT_REQUESTED_ALGO_COUNT",
        "TRITON_HIP_USE_COEXEC_SCHEDULER",
    }
)


def _load_gate_environment() -> tuple[bytes, dict[str, object]]:
    raw = _GATE_ENV_PATH.read_bytes()
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    return raw, cast(dict[str, object], parsed)


def _variables(document: Mapping[str, object]) -> Mapping[str, Mapping[str, str]]:
    raw_variables = document["variables"]
    assert isinstance(raw_variables, dict)
    return cast(Mapping[str, Mapping[str, str]], raw_variables)


def _python_triton_test_commands() -> list[list[str]]:
    registry = json.loads(_QUALITY_GATES_PATH.read_bytes())
    component = next(
        row for row in registry["components"] if row["component_id"] == "python_triton"
    )
    commands = component["gates"]["test"]
    assert isinstance(commands, list)
    return cast(list[list[str]], commands)


def _env_unsets_and_sets(command: list[str]) -> tuple[list[str], dict[str, str]]:
    assert command[0] == "env"
    unsets: list[str] = []
    sets: dict[str, str] = {}
    index = 1
    while index < len(command):
        token = command[index]
        if token == "-u":
            unsets.append(command[index + 1])
            index += 2
            continue
        if "=" in token and not token.startswith("-"):
            name, value = token.split("=", 1)
            sets[name] = value
            index += 1
            continue
        break
    return unsets, sets


def _native_commands_triton_test_lines() -> list[str]:
    text = _NATIVE_COMMANDS_PATH.read_text(encoding="utf-8")
    section_match = re.search(
        r"^## python_triton\n.*?^test:\n\n```sh\n(.*?)\n```",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert section_match is not None
    return section_match.group(1).splitlines()


def _site_packages_root() -> Path:
    triton_module = importlib.import_module("triton")
    module_file = getattr(triton_module, "__file__", None)
    assert isinstance(module_file, str)
    return Path(module_file).resolve().parents[1]


def _verify_file_line_citation(
    site_packages: Path,
    variable: str,
    evidence: str,
    cache: dict[str, list[str]],
) -> None:
    match = _FILE_LINE_RE.fullmatch(evidence)
    assert match is not None
    relative, line_number = match.group(1), int(match.group(2))
    lines = cache.get(relative)
    if lines is None:
        source_path = site_packages / relative
        assert source_path.is_file(), f"missing cited file {relative} for {variable}"
        lines = source_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        cache[relative] = lines
    assert 1 <= line_number <= len(lines), f"line out of range: {variable} -> {evidence}"
    line = lines[line_number - 1]
    assert f'"{variable}"' in line or f"'{variable}'" in line, (
        f"citation mismatch for {variable} at {evidence}: {line.strip()!r}"
    )


def _probe_cache_invalidating_env_vars(candidates: list[str]) -> set[str]:
    libtriton = importlib.import_module("triton._C.libtriton")
    get_vars = cast(Callable[[], dict[str, str]], libtriton.get_cache_invalidating_env_vars)
    probe_names = [name for name in candidates if name not in _PRESERVED_RUNTIME_ENV]
    saved = {name: os.environ.get(name) for name in probe_names}
    discovered: set[str] = set()
    try:
        for start in range(0, len(probe_names), 250):
            batch = probe_names[start : start + 250]
            for name in batch:
                os.environ[name] = "1"
            discovered.update(get_vars().keys())
            for name in batch:
                original = saved[name]
                if original is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = original
    finally:
        for name, original in saved.items():
            if original is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = original
    return discovered - _PRESERVED_RUNTIME_ENV


class WhenTheCommittedGateEnvironmentIsRead:
    def should_be_exact_rfc8785_canonical_json_with_valid_schema_and_entries(
        self,
    ) -> None:
        # Given: the committed python_triton gate-environment census file
        raw, document = _load_gate_environment()
        reasons = document["reasons"]
        assert isinstance(reasons, dict)
        variables = _variables(document)

        # When: its canonical serialization, schema and variable rows are checked
        canonical = rfc8785.dumps(json.loads(raw))

        # Then: it is exact RFC 8785 JSON with valid schema and entries
        assert raw == canonical
        assert document["schema"] == _SCHEMA
        assert document["gate"] == {
            "component_id": "python_triton",
            "gate": "test",
            "registry": "spec/quality-gates.json",
        }
        assert len(variables) > 0
        for name, entry in variables.items():
            assert entry["disposition"] in _DISPOSITIONS, name
            assert entry["reason"] in reasons, name
            assert entry["evidence"], name

    def should_pin_the_same_torch_and_triton_versions_as_the_runtime_lock(self) -> None:
        # Given: the committed gate environment and the ROCm runtime lock
        _, document = _load_gate_environment()
        pins = parse_runtime_lock(RUNTIME_LOCK_PATH.read_text(encoding="utf-8"))

        # When: their pinned torch and triton versions are compared
        pinned = document["pinned"]

        # Then: both declarations name the exact same wheels
        assert pinned == {
            "torch": pins["torch"].version,
            "triton": pins["triton"].version,
        }

    def should_match_quality_gates_and_native_commands_one_hundred_percent(self) -> None:
        # Given: the gate environment census, quality-gates registry and generated native commands
        _, document = _load_gate_environment()
        variables = _variables(document)
        test_commands = _python_triton_test_commands()
        native_lines = _native_commands_triton_test_lines()

        # When: every python_triton test command's unset/set lists and rendered lines are extracted
        expected_unsets = sorted(
            name
            for name, entry in variables.items()
            if entry["disposition"] == "unset" and name != "PYTHONPATH"
        )
        expected_sets = sorted(
            name for name, entry in variables.items() if entry["disposition"] == "set"
        )
        env_commands = [command for command in test_commands if command[0] == "env"]

        # Then: both env test rows match the census 100% and match tools/native-commands.md
        assert len(env_commands) == 2
        assert set(expected_unsets) >= _REQUIRED_UNSETS
        for command in env_commands:
            unsets, sets = _env_unsets_and_sets(command)
            assert unsets == sorted(set(unsets))
            assert unsets == expected_unsets
            assert all(name in sets for name in expected_sets)
            assert sets["TRITON_CACHE_DIR"] == "build/coverage/python_triton/triton-cache"
        assert native_lines == [shlex.join(command) for command in test_commands]
        for required in _REQUIRED_UNSETS:
            assert all(f"-u {required}" in line for line in native_lines[1:])


def _verify_binary_citation(
    site_packages: Path,
    variable: str,
    library_name: str,
    cache: dict[str, bytes],
) -> None:
    payload = cache.get(library_name)
    if payload is None:
        library_path = site_packages / _SHARED_LIBRARY_PATHS[library_name]
        assert library_path.is_file(), f"missing library {library_path}"
        payload = library_path.read_bytes()
        cache[library_name] = payload
    assert variable.encode("ascii") in payload, f"{variable} missing from {library_name}"


class WhenThePinnedRuntimeIsAuditedAgainstTheGateEnvironment:
    @pytest.mark.rocm
    def should_verify_every_source_line_and_binary_citation_against_installed_wheels(
        self,
    ) -> None:
        # Given: the installed pinned torch/triton wheels and the committed gate environment
        site_packages = _site_packages_root()
        _, document = _load_gate_environment()
        variables = _variables(document)

        # When: installed metadata, every file:line citation and every .so string are verified
        assert document["pinned"] == {
            "torch": importlib.metadata.version("torch"),
            "triton": importlib.metadata.version("triton"),
        }
        source_cache: dict[str, list[str]] = {}
        library_cache: dict[str, bytes] = {}
        file_line_count = 0
        binary_count = 0
        for name, entry in sorted(variables.items()):
            evidence = entry["evidence"]
            if _FILE_LINE_RE.fullmatch(evidence):
                _verify_file_line_citation(site_packages, name, evidence, source_cache)
                file_line_count += 1
            elif evidence.endswith(" string"):
                _verify_binary_citation(
                    site_packages, name, evidence.removesuffix(" string"), library_cache
                )
                binary_count += 1
            for note_citation in _NOTE_FILE_LINE_RE.findall(entry.get("note", "")):
                _verify_file_line_citation(site_packages, name, note_citation, source_cache)

        # Then: every source-line and shared-library citation resolved against the installed wheels
        assert file_line_count > 500
        assert binary_count > 100

    @pytest.mark.rocm
    def should_unset_every_cache_invalidating_variable_reported_by_libtriton(self) -> None:
        # Given: the installed libtriton, triton/knobs.py declarations and committed census
        site_packages = _site_packages_root()
        _, document = _load_gate_environment()
        variables = _variables(document)
        knobs_text = (site_packages / "triton/knobs.py").read_text(encoding="utf-8")
        knobs_vars = set(_KNOB_ENV_RE.findall(knobs_text))
        candidates = sorted(set(variables) | knobs_vars)

        # When: libtriton reports which candidate environment variables invalidate its cache
        observed = _probe_cache_invalidating_env_vars(candidates)
        declared_cache_keys = {
            name for name, entry in variables.items() if entry["reason"] == "cache-key"
        }
        declared_unsets = {
            name for name, entry in variables.items() if entry["disposition"] == "unset"
        }

        # Then: every cache-invalidating env var is unset and every cache-key entry is real
        assert "TRITON_HIP_USE_COEXEC_SCHEDULER" in observed
        assert "ALLOW_LHS_TMEM_LAYOUT_CONVERSION" in observed
        assert observed <= declared_unsets
        assert declared_cache_keys <= observed
        assert knobs_vars <= set(variables)
