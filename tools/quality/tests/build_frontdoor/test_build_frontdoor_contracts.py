"""Planted registry/lock/bootstrap refusals, without native builds or downloads."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from kamerton_benchmark.cli import _create_parser
from kamerton_build import cli, execution, locks, shared_tools
from kamerton_build.adapters import load
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import bootstrap
from kamerton_quality.gate_registry import load_engine_ids
from kamerton_quality.source_ownership.source_ownership import (
    check_tool_ownership,
    load_source_ownership,
)

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository

_USAGE = 2


def test_should_keep_native_usage_exit_when_structured_benchmark_help_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the actual native parser and an unknown benchmark command.
    repository(tmp_path)
    # When: structured help reaches native argument admission.
    code = cli.main(["bench", "--json", "--repository-root", str(tmp_path), "unknown", "--help"])
    # Then: native invalid input stays exit2, not a missing-prerequisite classification.
    envelope = json.loads(capsys.readouterr().out)
    assert code == _USAGE and "invalid choice" in envelope["errors"][0]["message"]


@pytest.mark.parametrize(
    "selected_host",
    [
        pytest.param(False, id="inspection-host"),
        pytest.param(True, id="selected-host-no-recursion"),
    ],
)
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(ImportError("missing dependency"), id="dependency"),
        pytest.param(SyntaxError("inspection Python is too old"), id="syntax"),
    ],
)
def test_should_reenter_quality_host_for_help_when_inspection_cannot_import_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    selected_host: bool,
    failure: Exception,
) -> None:
    # Given: the inspection interpreter cannot import the actual native benchmark parser.
    repository(tmp_path)
    original = importlib.import_module
    dispatched: list[Path] = []

    def unavailable(name: str) -> object:
        if name == "kamerton_benchmark.cli":
            raise failure
        return original(name)

    def child(registry: Registry, _argv: list[str]) -> dict[str, str]:
        dispatched.append(registry.root)
        return {"help": _create_parser().format_help()}

    monkeypatch.setattr(importlib, "import_module", unavailable)
    monkeypatch.setattr(execution, "dispatch_quality_host", child)
    if selected_host:
        monkeypatch.setattr("sys.prefix", str(tmp_path / ".venv"))
        monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", tmp_path.resolve())
    # When: public structured benchmark help uses the compatible host or reports its absence.
    code = cli.main(["bench", "--json", "--help", "--repository-root", str(tmp_path)])
    envelope = json.loads(capsys.readouterr().out)
    # Then: inspection failure never becomes a traceback or infinite child-reentry loop.
    assert code == (3 if selected_host else 0)
    assert dispatched == ([] if selected_host else [tmp_path])
    if not selected_host:
        assert "kamerton-benchmark" in envelope["data"]["help"]


def test_should_refuse_invalid_child_help_when_reentry_returns_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: an incompatible inspection import and a malformed child help field.
    repository(tmp_path)
    original = importlib.import_module

    def unavailable(name: str) -> object:
        if name == "kamerton_benchmark.cli":
            raise ImportError("missing dependency")
        return original(name)

    monkeypatch.setattr(importlib, "import_module", unavailable)
    monkeypatch.setattr(execution, "dispatch_quality_host", lambda *_args: {"help": None})
    # When: the actual help route validates the child result.
    code = cli.main(["bench", "--json", "--help", "--repository-root", str(tmp_path)])
    # Then: malformed help is a named failed-child error, never fake successful help text.
    envelope = json.loads(capsys.readouterr().out)
    assert code == 1 and "help output is invalid" in envelope["errors"][0]["message"]


@pytest.mark.parametrize(
    "mutation,message",
    [
        pytest.param("command", "nonempty literal argv", id="empty-command"),
        pytest.param("command-type", "nonempty literal argv", id="argv-is-not-array"),
        pytest.param("fields", "development fields", id="development-field"),
        pytest.param("route", "route scope", id="unknown-route"),
        pytest.param("family", "Unknown adapter family", id="unknown-family"),
        pytest.param("census", "engine census", id="missing-engine"),
        pytest.param("duplicate", "Duplicate component", id="duplicate-component"),
        pytest.param("unknown-shared", "Unknown shared", id="unknown-component"),
        pytest.param("missing-shared", "Shared component census", id="omitted-native-helper"),
        pytest.param("shared-gpu-free-false", "true or absent", id="shared-proven-gpu-free-false"),
        pytest.param(
            "engine-top-level-gpu-free",
            "inside development",
            id="engine-top-level-proven-gpu-free",
        ),
    ],
)
def test_should_refuse_registry_contract_when_each_planted_defect_is_loaded(
    tmp_path: Path, mutation: str, message: str
) -> None:
    # Given: a valid actual registry, with only one exact contract defect planted.
    repository(tmp_path)
    path = tmp_path / "spec/quality-gates.json"
    document = json.loads(path.read_text())
    row = next(
        item for item in document["components"] if item["component_id"] == "rust_educational"
    )
    if mutation == "command":
        row["gates"]["build"] = [[]]
    elif mutation == "command-type":
        row["gates"]["build"] = ["not-an-argv-array"]
    elif mutation in {"fields", "route", "family"}:
        row["development"]["unexpected" if mutation == "fields" else mutation] = "unknown"
    elif mutation == "census":
        document["components"].remove(row)
    elif mutation == "duplicate":
        document["components"].append(row)
    elif mutation == "unknown-shared":
        document["frontdoor"]["shared_components"].append("unknown-component")
    elif mutation == "shared-gpu-free-false":
        shared = next(
            item for item in document["components"] if item["component_id"] == "quality_tools"
        )
        shared["proven_gpu_free"] = False
    elif mutation == "engine-top-level-gpu-free":
        row["proven_gpu_free"] = True
    else:
        document["frontdoor"]["shared_components"].remove("hardware_limits_native")
    path.write_text(json.dumps(document))
    # When: the real stdlib loader admits that registry.
    with pytest.raises(BuildError, match=message) as caught:
        Registry.load(tmp_path)
    # Then: the defect is an input refusal, not an empty successful selection.
    assert caught.value.code == _USAGE
    assert len(Registry.load(ROOT).select(None, None)) > 0


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("unhashed", id="unhashed"),
        pytest.param("duplicate", id="duplicate"),
        pytest.param("direct", id="malformed-direct-wheel"),
    ],
)
def test_should_refuse_invalid_hash_inventory_when_lock_parser_is_used(
    tmp_path: Path, mutation: str
) -> None:
    # Given: one valid pinned artifact plus an independently malformed lock.
    valid = "native-package==1.0 \\\n    --hash=sha256:" + "a" * 64 + "\n"
    text = {
        "unhashed": "native-package==1.0\n",
        "duplicate": valid * 2,
        "direct": "native-package @ https://example.invalid/invalid.whl \\\n    --hash=sha256:"
        + "a" * 64
        + "\n",
    }[mutation]
    path = tmp_path / "runtime.lock.txt"
    path.write_text(text)
    # When: actual hash-lock parsing sees the planted bytes.
    with pytest.raises(BuildError) as caught:
        locks.versions(path)
    # Then: rejection is typed, while the independently valid control remains readable.
    assert caught.value.code == _USAGE
    path.write_text(valid)
    assert locks.versions(path) == {"native-package": "1.0"}


def test_should_reject_unknown_adapter_when_no_language_owner_exists() -> None:
    # Given: an unregistered language family.
    # When: the actual adapter loader is asked to dispatch it.
    with pytest.raises(BuildError, match="No native adapter") as caught:
        load("unknown-family")
    # Then: an unknown owner fails input admission, while a registered owner exists.
    assert caught.value.code == _USAGE
    assert callable(load("rust").setup_commands)


def test_should_refuse_substituted_cpp_host_when_actual_registered_command_changes() -> None:
    # Given: the actual first CMake build command, not an invented CMake option.
    registry = Registry.load(ROOT)
    original = registry.select(None, "cpp_hip")[0]["gates"]["build"][0]
    changed = ["curl", *original[1:]]
    # When: only its executable identity is replaced.
    with pytest.raises(ValueError, match="CMake, CTest"):
        load("cpp").validate(changed, registry.version("cpp"))
    # Then: the exact original registered host is admitted.
    load("cpp").validate(original, registry.version("cpp"))


@pytest.mark.parametrize(
    "entry",
    [pytest.param("cargo", id="missing-cargo-pin"), pytest.param("rustup", id="rustup-run-pin")],
)
def test_should_detect_pin_drift_when_each_real_native_rust_shape_changes(entry: str) -> None:
    # Given: actual Cargo and rustup-run commands, not invented compiler argv.
    registry = Registry.load(ROOT)
    engine = "rust_educational" if entry == "cargo" else "rust_cubecl"
    commands = [
        command for group in registry.select(None, engine)[0]["gates"].values() for command in group
    ]
    original = next(command for command in commands if entry in command)
    changed = list(original)
    if entry == "cargo":
        changed.remove("+" + registry.version("rust"))
    else:
        changed[2] = "0.0.0-planted"
    # When: the adapter authenticates the changed pin before execution.
    with pytest.raises(ValueError, match="pin differs"):
        load("rust").validate(changed, registry.version("rust"))
    # Then: each original shape still passes its native pin check.
    load("rust").validate(original, registry.version("rust"))


@pytest.mark.parametrize(
    "family", [pytest.param("dotnet", id="dotnet"), pytest.param("mojo", id="mojo")]
)
def test_should_refuse_short_setup_argv_when_native_project_operand_is_missing(
    tmp_path: Path, family: str
) -> None:
    # Given: a registered native row with its required project/Makefile operand removed.
    registry = repository(tmp_path)
    row = dict(registry.select(family, None)[0])
    row["gates"] = {"build": [["dotnet", "build"] if family == "dotnet" else ["make", "-f"]]}
    # When: setup derives the native dependency preparation command.
    with pytest.raises(BuildError, match="repair registered argv") as caught:
        load(family).setup_commands(row, registry)
    # Then: the defect is invalid input, not an uncaught IndexError or failed child.
    assert caught.value.code == _USAGE
    assert not (tmp_path / "build").exists()


def test_should_select_only_requested_sdk_when_bootstrap_uses_native_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: all engine rows, but only one requested SDK and a captured install seam.
    repository(tmp_path)
    selected: list[str] = []
    monkeypatch.setattr(
        bootstrap, "_bootstrap_engine", lambda _root, engine, _versions: selected.append(engine)
    )
    # When: bootstrap selects its SDK closure.
    bootstrap._bootstrap_python_engines(tmp_path, {}, ("python_iree",))
    # Then: unselected JAX is not installed.
    assert selected == ["python_iree"]


@pytest.mark.parametrize(
    ("engine", "stage_options"),
    [
        pytest.param("rust_educational", ["--include-rust"], id="rust"),
        pytest.param("python_iree", [], id="iree"),
    ],
)
def test_should_keep_downloads_in_setup_when_native_recipe_is_dispatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str, stage_options: list[str]
) -> None:
    # Given: synthetic command execution, not actual package installation.
    registry = repository(tmp_path)
    observed: list[tuple[list[str], bool]] = []
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)

    def capture(_root: Path, argv: list[str], *, setup: bool = False) -> int:
        observed.append((argv, setup))
        return 0

    monkeypatch.setattr(execution, "run_command", capture)
    # When: the selected setup recipe is dispatched.
    report = execution.setup(registry, registry.select(None, engine))
    # Then: setup alone enables downloads and the SDK choice is explicit, and it ends by
    # recording the test tool hosts that closed test children use (the Rust hosts too, for Rust)
    assert all(enabled for _argv, enabled in observed)
    assert "--quality-only" in observed[0][0]
    assert observed[-1][0] == [*execution.STAGE_TEST_TOOLS, *stage_options]
    assert report["download_boundary"] == "setup" and report["release_evidence"] is False
    if engine == "python_iree":
        assert observed[0][0][-2:] == ["--engine", "python_iree"]
        assert "python_jax" not in observed[0][0]
    else:
        assert "--engine" not in observed[0][0]
        assert all("--offline" not in argv for argv, _enabled in observed[1:])


def test_should_refuse_failed_setup_when_native_child_returns_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a failing captured child, never an executed installer.
    registry = repository(tmp_path)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "run_command", lambda *_args, **_kwargs: 17)
    # When: setup sees the child failure.
    with pytest.raises(BuildError) as caught:
        execution.setup(registry, registry.select(None, "rust_educational"))
    # Then: failure cannot be converted into ready/cache evidence.
    assert caught.value.code == 1


def test_should_reject_unknown_sdk_when_setup_selection_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a valid rooted registry and an unregistered selected SDK.
    repository(tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(
        bootstrap, "_bootstrap_engine", lambda _root, engine, _versions: calls.append(engine)
    )
    # When: both public bootstrap selection helpers receive that unknown identity.
    with pytest.raises(RuntimeError, match="selected SDK setup is unavailable"):
        bootstrap._bootstrap_python_engines(tmp_path, {}, ("unknown-sdk",))
    with pytest.raises(RuntimeError, match="unknown selected SDK"):
        bootstrap.bootstrap(tmp_path, engines=("unknown-sdk",))
    # Then: neither path installs any selected or default SDK.
    assert calls == []
    assert not (tmp_path / ".venv").exists()


def test_should_reject_symlinked_engine_registry_when_selecting_sdk_runtimes(
    tmp_path: Path,
) -> None:
    # Given: a valid rooted registry whose engine census has been redirected.
    repository(tmp_path)
    path = tmp_path / "spec/engines.json"
    retained = tmp_path / "retained-engines.json"
    path.rename(retained)
    path.symlink_to(retained)
    # When: bootstrap selects its SDK closure.
    with pytest.raises(RuntimeError, match="engine registry must be a regular file"):
        bootstrap._bootstrap_python_engines(tmp_path, {})
    # Then: the exact retained bytes survive without any setup outputs.
    assert retained.read_bytes() == (ROOT / "spec/engines.json").read_bytes()
    assert not (tmp_path / "build").exists()


def test_should_import_bootstrap_when_the_registry_has_a_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an independently failing registry loader.
    calls: list[Path] = []

    def broken(root: Path) -> Registry:
        calls.append(root)
        raise BuildError("planted registry failure", 2)

    monkeypatch.setattr(Registry, "load", broken)
    # When: a real importer reloads bootstrap.
    importlib.reload(bootstrap)
    # Then: unrelated importers survive; explicit SDK selection still reports the defect.
    assert calls == []
    with pytest.raises(RuntimeError, match="planted registry failure"):
        bootstrap._engine_runtime_locks(ROOT)
    assert calls == [ROOT]


def test_should_use_selected_checkout_lock_when_sdk_metadata_is_requested(tmp_path: Path) -> None:
    # Given: an actual selection whose authoritative native lock is in this checkout.
    repository(tmp_path)
    path = tmp_path / "spec/quality-gates.json"
    document = json.loads(path.read_text())
    row = next(item for item in document["components"] if item["component_id"] == "python_jax")
    row["development"]["runtime_lock"] = "requirements/selected.lock.txt"
    path.write_text(json.dumps(document))
    lock = tmp_path / row["development"]["runtime_lock"]
    lock.parent.mkdir()
    lock.write_text("selected-package==7.0 \\\n    --hash=sha256:" + "b" * 64 + "\n")
    # When: SDK admission parses the requested checkout rather than its import location.
    versions = bootstrap._engine_versions(tmp_path, "python_jax", {})
    # Then: exact native lock bytes, not a duplicate expected-version table, determine inventory.
    assert versions == {"selected-package": "7.0"}
    assert bootstrap._runtime_locator("python_jax") == "build/quality/python_jax/runtime"


def test_should_check_installed_inventory_independently_when_native_lock_pin_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a well-formed changed lock and a genuinely different installed version observation.
    lock = tmp_path / "runtime.lock.txt"
    lock.write_text("native-package==2.0 \\\n    --hash=sha256:" + "c" * 64 + "\n")
    expected = bootstrap.engine_locked_versions(lock, "selected-sdk")
    monkeypatch.setattr(
        bootstrap, "_probe", lambda *_args: '[{"name":"native-package","version":"1.0"}]'
    )
    # When: the existing independent installed-inventory admission runs.
    with pytest.raises(RuntimeError, match="installed distribution inventory differs"):
        bootstrap._verify_inventory(tmp_path / "python", tmp_path, expected)
    # Then: authoritative parsing is not falsely called version validation against itself.
    assert expected == {"native-package": "2.0"}


def test_should_reject_unowned_tool_source_when_real_ownership_checker_runs(
    tmp_path: Path,
) -> None:
    # Given: exact registry bytes and an explicitly owned front-door source.
    repository(tmp_path)
    engines = load_engine_ids(ROOT / "spec/engines.json")
    entries = load_source_ownership(ROOT / "spec/source-ownership.json", engines)
    source = tmp_path / "tools/quality/src/kamerton_build/cli.py"
    source.parent.mkdir(parents=True)
    source.write_text('"""owned source"""\n')
    check_tool_ownership(tmp_path, entries)
    # When: an extra unowned source is planted.
    source = tmp_path / "tools/quality/src/unowned_package/source.py"
    source.parent.mkdir()
    source.write_text('"""unowned source"""\n')
    # Then: the actual unknown path remains a hard ownership failure.
    with pytest.raises(ValueError, match="OWN105") as failure:
        check_tool_ownership(tmp_path, entries)
    assert "tools/quality/src/unowned_package/source.py" in str(failure.value)
    assert "spec/source-ownership.json" in str(failure.value)
