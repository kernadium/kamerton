"""Edge behavior tests for the strict quality and engine registries."""

from __future__ import annotations

import json
import sys
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from kamerton_build.adapters import rust_source_build
from kamerton_quality import fail_fast, gate_registry
from kamerton_quality.gate_registry import (
    APPROVED_BUDGETS,
    PRE_PUSH,
    GateCommands,
    QualityComponent,
    RegistryError,
    SourceBudgets,
    active_component_gates,
    load_engine_ids,
    load_quality_components,
    run_registered_gates,
    validate_quality_registry,
)
from kamerton_quality.package_layouts.python_comparison_anchors import (
    declared_comparison_anchor_ids,
)

from tools.quality.tests.source_organization.source_budget_test_support import (
    quality_document as _quality_document,
)


def _write_json(path: Path, document: object) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _first_component(document: dict[str, object]) -> dict[str, object]:
    components = document["components"]
    assert isinstance(components, list)
    component = components[0]
    assert isinstance(component, dict)
    return component


def test_should_reject_registry_when_gate_key_is_duplicated(tmp_path: Path) -> None:
    # Given: raw registry JSON containing the same gate key twice
    encoded = json.dumps(_quality_document())
    test_gate = '"test": [["python", "-V"]]'
    path = tmp_path / "quality.json"
    path.write_text(encoded.replace(test_gate, f"{test_gate}, {test_gate}", 1), encoding="utf-8")

    # When: the strict registry loader reads the ambiguous gate object
    with pytest.raises(RegistryError, match="duplicate JSON key: test"):
        # Then: duplicate gates fail before component semantics are interpreted
        load_quality_components(path, tmp_path)


def _replace_required_gates(document: dict[str, object]) -> None:
    document["required_interpreted_gates"] = ["test"]


def _replace_required_compiled_gates(document: dict[str, object]) -> None:
    document["required_compiled_gates"] = ["test"]


def _remove_components(document: dict[str, object]) -> None:
    document["components"] = []


def _replace_component_with_scalar(document: dict[str, object]) -> None:
    document["components"] = ["quality"]


def _replace_kind(document: dict[str, object]) -> None:
    _first_component(document)["kind"] = "generated"


def _replace_gates_with_scalar(document: dict[str, object]) -> None:
    _first_component(document)["gates"] = "pytest"


def _replace_budget_with_scalar(document: dict[str, object]) -> None:
    _first_component(document)["source_budgets"] = "large"


def _replace_budget_with_nonpositive(document: dict[str, object]) -> None:
    budgets = _first_component(document)["source_budgets"]
    assert isinstance(budgets, dict)
    budgets["mccabe"] = 0


@pytest.mark.parametrize(
    ("mutate", "message"),
    (
        (_replace_required_gates, "required interpreted gates are incomplete"),
        (_replace_required_compiled_gates, "required compiled gates are incomplete"),
        (_remove_components, "at least one component"),
        (_replace_component_with_scalar, "must be an object"),
        (_replace_kind, "not admitted"),
        (_replace_gates_with_scalar, "gates must be an object"),
        (_replace_budget_with_scalar, "source_budgets must be an object"),
        (_replace_budget_with_nonpositive, "must be a positive integer"),
    ),
    ids=(
        "required-gates",
        "required-compiled-gates",
        "empty-components",
        "component-shape",
        "component-kind",
        "gate-shape",
        "budget-shape",
        "budget-value",
    ),
)
def test_should_reject_registry_when_quality_contract_is_incomplete(
    tmp_path: Path,
    mutate: Callable[[dict[str, object]], None],
    message: str,
) -> None:
    # Given: A quality registry with one required contract field mutated.
    document = _quality_document()
    mutate(document)
    path = _write_json(tmp_path / "quality.json", document)
    # When: Quality components are loaded from the incomplete registry.
    with pytest.raises(RegistryError, match=message):
        # Then: Validation rejects the incomplete quality contract.
        load_quality_components(path, tmp_path)


def test_should_reject_registry_when_component_identifiers_are_unsorted(tmp_path: Path) -> None:
    # Given: A quality registry whose component identifiers are out of order.
    document = _quality_document()
    component = _first_component(document)
    second = dict(component)
    second["component_id"] = "alpha"
    document["components"] = [component, second]
    path = _write_json(tmp_path / "quality.json", document)
    # When: Quality components are loaded from the unsorted registry.
    with pytest.raises(RegistryError, match="unique sorted identifiers"):
        # Then: Validation rejects the unsorted identifier sequence.
        load_quality_components(path, tmp_path)


def test_should_reject_missing_components_when_registry_bytes_are_well_formed(
    tmp_path: Path,
) -> None:
    # Given: a well-formed registry missing the required shared components, with no engines.
    path = _write_json(tmp_path / "quality.json", _quality_document())
    (tmp_path / "spec").mkdir()
    _write_json(tmp_path / "spec/engines.json", {"engines": []})
    # When: the actual current registry census checks the complete non-engine scope.
    with pytest.raises(RegistryError, match="component or engine census differs"):
        # Then: missing maintained tools fail without comparing a static byte pin.
        validate_quality_registry(path, tmp_path)


def test_should_accept_registry_when_approved_bytes_and_budgets_match() -> None:
    # Given: The repository's approved quality registry and source budgets.
    repository_root = Path(__file__).resolve().parents[4]
    path = repository_root / "spec/quality-gates.json"
    # When: The complete quality registry is validated.
    components = validate_quality_registry(path, repository_root)
    # Then: All approved components load in canonical (sorted) order: the four non-engine
    # components plus exactly one per registered engine, each addressed by its component id so
    # that registering the next engine does not shift the assertions below.
    component_ids = [component.component_id for component in components]
    engine_ids = load_engine_ids(repository_root / "spec/engines.json")
    assert component_ids == sorted(component_ids)
    assert set(component_ids) == {
        "benchmark_tui",
        "canonical_reference",
        "docs_site",
        "hardware_limits_native",
        "quality_tools",
        "smoke_harness",
        *engine_ids,
        *declared_comparison_anchor_ids(repository_root, engine_ids),
    }
    by_id = {component.component_id: component for component in components}
    canonical = by_id["canonical_reference"]
    docs_site = by_id["docs_site"]
    python_triton = by_id["python_triton"]
    quality_tools = by_id["quality_tools"]
    smoke_harness = by_id["smoke_harness"]
    assert docs_site.kind == "interpreted"
    assert docs_site.path == Path("tools/docs-site")
    assert set(docs_site.gates) == {"duplication", "format", "lint", "test", "typecheck"}
    assert docs_site.gates["test"][0][0] == "env"
    assert docs_site.gates["test"][0][-1] == "tools/quality/tests/docs_site"
    assert any("kamerton_quality.docs_site" in command for command in docs_site.gates["test"])
    assert any("node" in command for command in docs_site.gates["test"])
    assert len(quality_tools.gates["test"]) == len(
        ("not timing", "timing", "package_verify")
    ) and quality_tools.gates["test"][2][-5:] == (
        ".venv/bin/python",
        "-m",
        "kamerton_build.package_verify",
        "--repository-root",
        ".",
    )
    assert quality_tools.gates["test"][0][-3:] == ("-m", "not timing", "tools/quality/tests")
    assert "xdist" in quality_tools.gates["test"][0]
    assert quality_tools.gates["test"][1][-3:] == ("-m", "timing", "tools/quality/tests")
    assert "xdist" not in quality_tools.gates["test"][1]
    assert python_triton.kind == "interpreted"
    assert set(python_triton.gates) == {"duplication", "format", "lint", "test", "typecheck"}
    assert python_triton.gates["test"][0] == (
        "rm",
        "-rf",
        "--",
        "build/coverage/python_triton/triton-cache",
    )
    assert python_triton.gates["test"][1][-1] == "src/python/triton/tests"
    assert (
        "TRITON_CACHE_DIR=build/coverage/python_triton/triton-cache"
        in python_triton.gates["test"][1]
    )
    assert "PYTHONDONTWRITEBYTECODE=1" in python_triton.gates["test"][1]
    assert canonical.gates["format"][0][:2] == (".venv/bin/python", "-m")
    assert canonical.gates["lint"][0][:2] == (".venv/bin/python", "-m")
    assert canonical.gates["test"][0][:3] == ("env", "-u", "ATEN_CPU_CAPABILITY")
    assert canonical.gates["typecheck"][0][0] == "env"
    assert ".venv/bin/python" in canonical.gates["test"][0]
    assert ".venv/bin/python" in canonical.gates["typecheck"][0]
    assert quality_tools.gates["test"][0][0] == "env"
    assert smoke_harness.gates["test"][0][0] == "env"
    assert "--no-cache" in canonical.gates["format"][0]
    assert "--no-cache" in canonical.gates["lint"][0]
    assert "--cache-dir=/dev/null" in canonical.gates["typecheck"][0]
    for component in (quality_tools, smoke_harness):
        assert "--no-cache" in component.gates["format"][0]
        assert "--no-cache" in component.gates["lint"][0]
        assert "--cache-dir=/dev/null" in component.gates["typecheck"][0]
    assert "canonical-reference/tests" in canonical.gates["test"][0]
    assert "canonical-reference/witnesses" in canonical.gates["test"][0]
    assert all(not argument.startswith("pythonpath=") for argument in canonical.gates["test"][0])
    _assert_compiled_family_gates(by_id)
    assert all(component.source_budgets == APPROVED_BUDGETS for component in components)


def _assert_compiled_family_gates(by_id: Mapping[str, QualityComponent]) -> None:
    dotnet_educational = by_id["dotnet_educational"]
    dotnet_optimized = by_id["dotnet_optimized"]
    rust = by_id["rust_educational"]
    assert dotnet_educational.kind == "compiled"
    assert dotnet_optimized.kind == "compiled"
    for component in (dotnet_educational, dotnet_optimized):
        assert set(component.gates) == gate_registry.REQUIRED_COMPILED_GATES
        assert component.gates["duplication"] == (gate_registry.DUPLICATION_COMMAND,)
        assert all(
            commands[0][0] == "dotnet"
            for name, commands in component.gates.items()
            if name != "duplication"
        )
    assert tuple(command[2] for command in dotnet_educational.gates["build"]) == (
        "src/dotnet/Kamerton.slnx",
    )
    assert tuple(command[2] for command in dotnet_optimized.gates["build"]) == (
        "src/dotnet/Kamerton.slnx",
    )
    assert tuple(command[2] for command in dotnet_educational.gates["test"]) == (
        "src/dotnet/Kamerton.Educational.Tests/Kamerton.Educational.Tests.csproj",
        "src/dotnet/Kamerton.DataTypes.Tests/Kamerton.DataTypes.Tests.csproj",
        "src/dotnet/Kamerton.RandomNumberGeneration.Tests/Kamerton.RandomNumberGeneration.Tests.csproj",
        "src/dotnet/Kamerton.TensorPack.Tests/Kamerton.TensorPack.Tests.csproj",
    )
    assert dotnet_optimized.gates["test"][0][:3] == (
        "dotnet",
        "test",
        "src/dotnet/Kamerton.Optimized.Tests/Kamerton.Optimized.Tests.csproj",
    )
    assert rust.kind == "compiled"
    assert {gate_id: len(commands) for gate_id, commands in rust.gates.items()} == {
        "build": 4,
        "duplication": 1,
        "format": 2,
        "lint": 3,
        "test": 10,
        "typecheck": 2,
    }
    assert rust.gates["duplication"] == (gate_registry.DUPLICATION_COMMAND,)
    # The one pytest row runs the tests that need the Rust family's prepared fixture tools.
    pytest_rows = [command for command in rust.gates["test"] if "pytest" in command]
    assert len(pytest_rows) == 1
    assert "rust_toolchain" in pytest_rows[0]
    native = [
        [command for command in commands if command not in pytest_rows]
        for name, commands in rust.gates.items()
        if name != "duplication"
    ]
    target_dirs = {
        "CARGO_TARGET_DIR=build/rust",
        "CARGO_TARGET_DIR=build/rust-release-test",
        "CARGO_TARGET_DIR=build/wasm-educational",
    }
    rust_channel = (
        "+"
        + tomllib.loads(
            (Path(__file__).resolve().parents[4] / "src/rust/rust-toolchain.toml").read_text()
        )["toolchain"]["channel"]
    )
    assert all(
        (rust_channel in command and command[0] == "env" and command[1] in target_dirs)
        or command[0] in {"cargo", "node"}
        for commands in native
        for command in commands
    )


def test_should_report_false_when_registered_gate_exits_nonzero(tmp_path: Path) -> None:
    # Given: A registered gate command that exits with a nonzero status.
    commands: dict[str, GateCommands] = dict.fromkeys(
        ("format", "lint", "test", "typecheck"),
        ((sys.executable, "-c", "raise SystemExit(7)"),),
    )
    component = QualityComponent(
        "smoke_harness",
        "interpreted",
        Path(),
        commands,
        SourceBudgets(450, 80, 300, 10),
    )
    # When: The component's registered gates execute.
    passed = run_registered_gates(tmp_path, (component,))
    # Then: Aggregate gate execution reports failure.
    assert not passed


def test_should_report_true_when_all_registered_gates_exit_zero(tmp_path: Path) -> None:
    # Given: Registered gates that validate the sanitized import-path environment.
    assertion = (
        "import os; raise SystemExit("
        "os.environ.get('PYTHONPATH') != "
        "'canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src' "
        "or os.environ.get('MYPYPATH') != 'canonical-reference/src:canonical-reference')"
    )
    commands: dict[str, GateCommands] = dict.fromkeys(
        ("format", "lint", "test", "typecheck"), ((sys.executable, "-c", assertion),)
    )
    component = QualityComponent(
        "smoke_harness",
        "interpreted",
        Path(),
        commands,
        SourceBudgets(450, 80, 300, 10),
    )
    # When: All registered component gates execute successfully.
    passed = run_registered_gates(tmp_path, (component,))
    # Then: Aggregate gate execution reports success.
    assert passed


def test_should_bind_explicit_native_inputs_when_env_wrapped_cargo_gate_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: env-wrapped Cargo check is a typecheck, not an engine-producing build recipe.
    observed: list[tuple[object, dict[str, str]]] = []

    def run(command: object, **kwargs: object) -> int:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        observed.append((command, environment))
        return 0

    monkeypatch.setattr(gate_registry, "run_forwarded", run)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    commands = {
        "typecheck": (("env", "CARGO_TARGET_DIR=build/native", "cargo", "check"),),
        "test": ((sys.executable, "-V"),),
    }
    component = QualityComponent(
        "rust_cubecl", "compiled", Path(), commands, SourceBudgets(450, 80, 300, 10)
    )
    inputs = {
        "XDG_DATA_HOME": "/image/llvm-data",
        "KAMERTON_LLVM_BUNDLE_CACHE": "/image/llvm-cache",
    }
    # When: the existing executor receives the same explicit inputs as coverage.
    passed = run_registered_gates(tmp_path, (component,), inputs)
    # Then: only the Cargo leg receives them, including when argv[0] is env.
    assert passed
    expected_launch_count = 2
    assert len(observed) == expected_launch_count
    for command, environment in observed:
        assert isinstance(command, tuple)
        if "cargo" in command:
            assert command == commands["typecheck"][0]
            assert environment["XDG_DATA_HOME"] == "/image/llvm-data"
            assert environment["KAMERTON_LLVM_BUNDLE_CACHE"] == "/image/llvm-cache"
        else:
            assert command == commands["test"][0]
            assert "XDG_DATA_HOME" not in environment


def test_should_execute_commands_in_order_when_multiple_are_declared(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: one gate with two independently invocable literal commands
    commands: dict[str, GateCommands] = dict.fromkeys(
        ("format", "lint", "typecheck"), ((sys.executable, "-c", "pass"),)
    )
    commands["test"] = (
        (sys.executable, "-c", "pass", "first"),
        (sys.executable, "-c", "pass", "second"),
    )
    component = QualityComponent(
        "smoke_harness",
        "interpreted",
        Path(),
        commands,
        SourceBudgets(450, 80, 300, 10),
    )

    # When: all registered commands execute
    assert run_registered_gates(tmp_path, (component,))
    observations = [json.loads(line) for line in capfd.readouterr().out.splitlines()]

    # Then: the multi-command gate preserves its declared inner-array order and identity
    test_observations = [row for row in observations if row["gate_id"] == "test"]
    assert test_observations == [
        {
            "argv": [sys.executable, "-c", "pass", "first"],
            "command_index": 0,
            "component_id": "smoke_harness",
            "expected_exit": 0,
            "gate_id": "test",
            "observed_exit": 0,
        },
        {
            "argv": [sys.executable, "-c", "pass", "second"],
            "command_index": 1,
            "component_id": "smoke_harness",
            "expected_exit": 0,
            "gate_id": "test",
            "observed_exit": 0,
        },
    ]


def test_should_continue_commands_when_one_gate_command_fails(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a gate whose first command fails and second command succeeds
    commands: dict[str, GateCommands] = dict.fromkeys(
        ("format", "lint", "typecheck"), ((sys.executable, "-c", "pass"),)
    )
    commands["test"] = (
        (sys.executable, "-c", "raise SystemExit(7)"),
        (sys.executable, "-c", "pass"),
    )
    component = QualityComponent(
        "smoke_harness",
        "interpreted",
        Path(),
        commands,
        SourceBudgets(450, 80, 300, 10),
    )

    # When: aggregate execution evaluates the complete gate
    assert not run_registered_gates(tmp_path, (component,))
    observations = [json.loads(line) for line in capfd.readouterr().out.splitlines()]

    # Then: both commands ran and the aggregate retained the first failure
    test_observations = [row for row in observations if row["gate_id"] == "test"]
    assert [row["observed_exit"] for row in test_observations] == [7, 0]


@pytest.mark.parametrize(
    ("pre_push_gates", "expected_error"),
    (
        pytest.param({}, "pre_push_gates must be a non-empty object", id="empty-object"),
        pytest.param({"unknown": [["true"]]}, "is not an admitted gate", id="unknown-gate"),
        pytest.param(
            {"test": [["python3", "-V"]]},
            "duplicates a train gate command",
            id="duplicates-train-command",
        ),
    ),
)
def test_should_reject_pre_push_gates_when_declaration_is_invalid(
    tmp_path: Path, pre_push_gates: object, expected_error: str
) -> None:
    # Given: a quality registry component with an invalid pre_push_gates payload
    document = _quality_document()
    component = _first_component(document)
    gates = component["gates"]
    assert isinstance(gates, dict)
    gates["test"] = [["python3", "-V"]]
    component["pre_push_gates"] = pre_push_gates
    registry_path = _write_json(tmp_path / "quality-gates.json", document)
    # When: load_quality_components parses the invalid registry.
    # Then: load_quality_components fails closed with RegistryError.
    with pytest.raises(RegistryError, match=expected_error):
        load_quality_components(registry_path, tmp_path)


def test_should_run_pre_push_gates_when_comparison_ref_is_pre_push(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: one component declaring a train test command and a pre_push_gates test command
    train_cmd = (sys.executable, "-c", "pass", "train")
    pre_push_cmd = (sys.executable, "-c", "pass", "pre-push")
    commands: dict[str, GateCommands] = dict.fromkeys(
        ("format", "lint", "typecheck"), ((sys.executable, "-c", "pass"),)
    )
    commands["test"] = (train_cmd,)
    component = QualityComponent(
        "smoke_harness",
        "interpreted",
        Path(),
        commands,
        SourceBudgets(450, 80, 300, 10),
        pre_push_gates={"test": (pre_push_cmd,)},
    )
    # When: executed once for a branch comparison and once for PRE_PUSH
    expected_train_rows = len(commands)
    expected_release_rows = expected_train_rows + 1
    assert fail_fast.component_row_count((component,), pre_push=False) == expected_train_rows
    assert fail_fast.component_row_count((component,), pre_push=True) == expected_release_rows
    assert active_component_gates(component, pre_push=True)["test"] == (train_cmd, pre_push_cmd)
    assert run_registered_gates(tmp_path, (component,), comparison_ref="main")
    train_rows = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    assert run_registered_gates(tmp_path, (component,), comparison_ref=PRE_PUSH)
    release_rows = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    # Then: train skips pre_push_gates while PRE_PUSH runs both in order
    assert [row["argv"] for row in train_rows if row["gate_id"] == "test"] == [list(train_cmd)]
    assert [row["argv"] for row in release_rows if row["gate_id"] == "test"] == [
        list(train_cmd),
        list(pre_push_cmd),
    ]


def test_should_retain_debug_and_release_train_tests_when_rust_crate_allows_unsafe() -> None:
    # Given: all Rust manifests in the workspace and vendored cubecl-hip-sys, plus the live registry
    root = Path(__file__).resolve().parents[4]
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    rust_train_tests = [
        argv
        for component in components
        if component.component_id.startswith("rust_")
        for argv in component.gates["test"]
    ]
    manifests = [*sorted((root / "src/rust").glob("*/Cargo.toml"))]
    manifests.extend(sorted((root / "vendor").glob("cubecl-hip-sys-*/Cargo.toml")))
    unsafe_crates: list[str] = []
    for manifest in manifests:
        parsed = tomllib.loads(manifest.read_text(encoding="utf-8"))
        lints = parsed.get("lints", {}).get("rust", {})
        if isinstance(lints, dict) and lints.get("unsafe_code") == "allow":
            unsafe_crates.append(str(parsed["package"]["name"]))
    # When: registered Rust train tests and pre_push_gates recipes are checked.
    # Then: every unsafe-admitted Rust crate keeps debug and release train rows, and pre_push binds.
    assert unsafe_crates
    for crate_name in unsafe_crates:
        matching = [
            argv
            for argv in rust_train_tests
            if (
                ("-p" in argv and crate_name in argv)
                or (crate_name == "kamerton-wasm" and "src/rust/wasm/Cargo.toml" in argv)
            )
            and "--doc" not in argv
        ]
        assert any("--release" not in argv for argv in matching), f"{crate_name} missing debug row"
        assert any("--release" in argv for argv in matching), f"{crate_name} missing release row"
    burn = next(row for row in components if row.component_id == "rust_burn")
    wrapped = rust_source_build.bound_build_argv(
        root, "rust_burn", list(burn.pre_push_gates["test"][0]), gate="test"
    )
    assert wrapped[-3:] == ["rust_burn", "test", "3"]
