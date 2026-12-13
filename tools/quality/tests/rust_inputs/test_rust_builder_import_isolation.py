"""Rust source-input builder stays decoupled from quality and foreign-family modules."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from kamerton_quality.gate_registry import validate_quality_registry
from kamerton_smoke.input_ownership import input_consumers
from kamerton_smoke.shared_code_map import shared_code_rule

_ROOT = Path(__file__).resolve().parents[4]
_RUST_ENGINES = ("rust_burn", "rust_cubecl", "rust_educational", "rust_optimized")


def _fresh_python_env() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "CMAKE_PREFIX_PATH"}
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        str(_ROOT / folder)
        for folder in (
            "tools/quality/src",
            "tools/test-harness/src",
            "canonical-reference/src",
            "canonical-reference",
        )
    )
    return env


def test_should_exclude_quality_and_foreign_family_modules_when_rust_source_build_runs() -> None:
    # Given: a fresh interpreter importing the Rust source builder and its direct build leaves.
    probe = (
        "import json; from pathlib import Path; "
        "import kamerton_build.adapters.rust_source_build; "
        "import kamerton_build.command_runner; "
        "import kamerton_build.adapters.rust_native_inputs; "
        "from kamerton_build.adapters import rust_source_inputs; "
        f"print(json.dumps(sorted(rust_source_inputs._python_inputs(Path({str(_ROOT)!r})))))"
    )
    # When: the loaded project Python module closure is projected for all four Rust engines.
    completed = subprocess.run(
        (sys.executable, "-c", probe),
        cwd=_ROOT,
        env=_fresh_python_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    paths = tuple(json.loads(completed.stdout))
    components = validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    # Then: every imported project module is valid for all Rust engines with zero quality imports.
    assert {
        "tools/quality/src/kamerton_build/adapters/rust_native_inputs.py",
        "tools/quality/src/kamerton_build/adapters/rust_source_build.py",
        "tools/quality/src/kamerton_build/command_runner.py",
        "tools/quality/src/kamerton_build/rocm_environment.py",
    } <= set(paths)
    assert not any(path.startswith("tools/quality/src/kamerton_quality/") for path in paths)
    for path in paths:
        rule = shared_code_rule(path)
        assert rule is None or rule.family == "rust", (path, rule)
        consumers = input_consumers(path, components)
        for engine in _RUST_ENGINES:
            assert engine in consumers, (engine, path, sorted(consumers))


def test_should_bind_cpu_rust_inputs_without_loading_quality_when_executed_in_isolation() -> None:
    # Given: a fresh interpreter executing the Rust native-input resolver for CPU Rust engines.
    probe = (
        "import json; from pathlib import Path; "
        "from kamerton_build.adapters import rust_native_inputs, rust_source_inputs; "
        f"root = Path({str(_ROOT)!r}); "
        "edu = rust_native_inputs.registered_native_inputs("
        "root, {}, selected_engines=frozenset({'rust_educational'})); "
        "opt = rust_native_inputs.registered_native_inputs("
        "root, {}, selected_engines=frozenset({'rust_optimized'})); "
        "paths = sorted(rust_source_inputs._python_inputs(root)); "
        "print(json.dumps({'edu': edu, 'opt': opt, 'paths': paths}))"
    )
    # When: CPU Rust engines resolve prerequisites directly through the build-layer leaf.
    completed = subprocess.run(
        (sys.executable, "-c", probe),
        cwd=_ROOT,
        env=_fresh_python_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    # Then: no extra prerequisites are added and no quality or foreign-family module is imported.
    assert completed.returncode == 0, completed.stdout + completed.stderr
    observed = json.loads(completed.stdout)
    assert observed["edu"] == {}
    assert observed["opt"] == {}
    assert not any(
        path.startswith("tools/quality/src/kamerton_quality/") for path in observed["paths"]
    )
    assert all(
        (rule := shared_code_rule(path)) is None or rule.family == "rust"
        for path in observed["paths"]
    )
