"""Bootstrap installs in the shared place and the readers that authenticate their locators."""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_build import execution, native_rows, shared_tools
from kamerton_build.adapters import julia
from kamerton_build.registry import BuildError
from kamerton_quality import bootstrap, gate_registry
from kamerton_quality.development import development_runtime
from kamerton_quality.duplication_rules import duplication_tools
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets

from tools.quality.tests.build_frontdoor.build_frontdoor_support import repository
from tools.quality.tests.shared_tools.shared_tools_support import (
    ROOT,
    copy_julia_setup_inputs,
    copy_python_pins,
    install_fixture,
    quality_environment,
    use_fixture_shared_root,
)


def test_should_keep_the_recorded_label_when_the_environment_is_a_shared_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: `.venv` as a locator into the shared place, holding a real interpreter link.
    root = tmp_path / "work"
    root.mkdir()
    quality_environment(monkeypatch, root, Path(sys.executable))
    # When: version observation labels the registered interpreter.
    label, selected = development_runtime._python_host(root, root, ".venv/bin/python")
    # Then: the key stays the repository path, so recorded versions are unchanged.
    assert label == ".venv/bin/python"
    assert selected.parent == (root / ".venv").readlink() / "bin"


def test_should_refuse_duplication_tools_when_they_sit_inside_the_work_folder(
    tmp_path: Path,
) -> None:
    # Given: an older in-folder copy of the duplication tools.
    (tmp_path / duplication_tools.TOOLS_ROOT).mkdir(parents=True)
    (tmp_path / "requirements").mkdir()
    shutil.copytree(
        ROOT / "requirements/duplication-tools", tmp_path / "requirements/duplication-tools"
    )
    # When: a scan selects its tools.
    with pytest.raises(shared_tools.SharedToolError, match="not a shared-tools locator"):
        # Then: it refuses instead of running tools from a copied work folder.
        duplication_tools.selected_tools(tmp_path)


def test_should_install_duplication_tools_once_when_bootstrap_runs_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the checkout's tool locks, a fixture shared place, counted install steps and a
    # stand-in Java and Node host, so a closed PATH (as in the coverage run) cannot decide it.
    root = tmp_path / "work"
    (root / "requirements").mkdir(parents=True)
    shutil.copytree(
        ROOT / "requirements/duplication-tools", root / "requirements/duplication-tools"
    )
    use_fixture_shared_root(monkeypatch, root)
    monkeypatch.setattr(
        "kamerton_quality.duplication_rules.duplication_tools.shutil.which",
        lambda _name: sys.executable,
    )
    installed: list[Path] = []
    monkeypatch.setattr(
        duplication_tools, "_install_pmd", lambda _root, folder: installed.append(folder)
    )
    monkeypatch.setattr(duplication_tools, "_install_jscpd", lambda _root, _folder: None)
    monkeypatch.setattr(duplication_tools, "_verified_tools", lambda _root, _folder: None)
    # When: the bootstrap runs twice.
    duplication_tools.bootstrap_tools(root)
    duplication_tools.bootstrap_tools(root)
    # Then: one install, with its Java receipt, reached through the work folder's locator.
    locator = root / duplication_tools.TOOLS_ROOT
    assert installed == [locator.readlink()]
    receipt = json.loads((locator / "java-host.json").read_text())
    assert receipt["schema"] == "duplication-java-host/v1"


def test_should_install_julia_projects_online_then_verify_offline_when_setup_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the registered Julia projects, a fixture shared place and a recorded runner.
    registry = repository(tmp_path)
    copy_julia_setup_inputs(tmp_path)
    use_fixture_shared_root(monkeypatch, tmp_path)
    monkeypatch.setattr("kamerton_build.adapters.julia.shutil.which", lambda _name: sys.executable)
    runs: list[tuple[list[str], bool, Mapping[str, str]]] = []

    def run(argv: list[str], offline: bool, inputs: Mapping[str, str]) -> int:
        runs.append((argv, offline, dict(inputs)))
        return 0

    # When: setup creates the depot, then runs again with unchanged manifests.
    julia.setup_shared_depot(registry, run)
    first = len(runs)
    julia.setup_shared_depot(registry, run)
    # Then: downloads go only into the new folder; every check after is offline and read-only.
    folder = (tmp_path / shared_tools.JULIA_SHARED_DEPOT).readlink()
    projects = len(shared_tools.julia_projects(tmp_path))
    per_pass = projects + 1
    online, checks = runs[:per_pass], runs[per_pass:]
    assert first == 2 * per_pass and len(runs) == 3 * per_pass
    helper = shared_tools.JULIA_CPU_ARTIFACT_HELPER
    assert online[-1][0] == [
        "julia",
        "--startup-file=no",
        "--history-file=no",
        "--compiled-modules=existing",
        "--project=" + shared_tools.JULIA_REACTANT_PROJECT,
        helper,
        "stage",
        str(folder),
    ]
    assert [argv[-2:] for argv, _, _ in checks if helper in argv] == [["verify", str(folder)]] * 2
    assert all(
        not offline
        and inputs
        == {
            "JULIA_DEPOT_PATH": str(folder),
            "JULIA_PKG_PRECOMPILE_AUTO": shared_tools.JULIA_SHARED_DEPOT_PRECOMPILE_AUTO,
        }
        for _, offline, inputs in online
    )
    work = tmp_path / shared_tools.JULIA_WORK_DEPOT
    assert all(
        offline
        and inputs
        == {
            "JULIA_DEPOT_PATH": f"{work}:{folder}",
            "JULIA_PKG_PRECOMPILE_AUTO": shared_tools.JULIA_SHARED_DEPOT_PRECOMPILE_AUTO,
        }
        for _, offline, inputs in checks
    )


def test_should_replace_the_depot_when_the_successor_contains_the_verified_cpu_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a depot recorded without the CPU selector and a masking file in the writable depot.
    registry = repository(tmp_path)
    copy_julia_setup_inputs(tmp_path)
    use_fixture_shared_root(monkeypatch, tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: sys.executable)
    helper = shared_tools.JULIA_CPU_ARTIFACT_HELPER
    old_locks = shared_tools.julia_lock_inputs(tmp_path)
    del old_locks[helper]
    previous = shared_tools.Install(
        "julia-depot", old_locks, {"julia": str(Path(sys.executable).resolve())}
    )
    locator = install_fixture(
        tmp_path, shared_tools.JULIA_SHARED_DEPOT, previous, {"preexisting": b"keep"}
    )
    old_folder = locator.readlink()
    artifact = "cpu-artifact-stand-in"
    (shared_tools.julia_work_depot(tmp_path) / artifact).touch()

    def run(argv: list[str], offline: bool, inputs: Mapping[str, str]) -> int:
        if helper not in argv:
            return 0
        action, destination = argv[-2:]
        assert destination == inputs["JULIA_DEPOT_PATH"].split(":")[-1]
        target = Path(destination) / artifact
        if stage_artifact and action == "stage" and not offline:
            target.touch()
        return int(action == "verify" and not target.is_file())

    # When: verification refuses the incomplete new depot despite the other copy.
    stage_artifact = False
    with pytest.raises(BuildError, match=r"reactant_cpu_artifact\.jl verify"):
        julia.setup_shared_depot(registry, run)
    assert locator.readlink() == old_folder
    # Then: after staging into the new depot it is verified and linked; the old one is untouched.
    stage_artifact = True
    julia.setup_shared_depot(registry, run)
    assert locator.readlink() != old_folder and (locator / artifact).is_file()
    assert (old_folder / "preexisting").read_bytes() == b"keep"
    assert not (old_folder / artifact).exists()


def test_should_give_only_julia_rows_the_shared_depots_when_gates_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a Julia row and a plain row, and a captured forwarder.
    monkeypatch.setattr(shared_tools, "julia_depot_path", lambda root: f"{root}/work:{root}/shared")
    seen: dict[str, Mapping[str, str]] = {}

    def forwarded(argv: tuple[str, ...], **options: object) -> int:
        environment = options["env"]
        assert isinstance(environment, dict)
        seen[argv[0]] = environment
        return 0

    monkeypatch.setattr(gate_registry, "run_forwarded", forwarded)
    component = QualityComponent(
        "julia",
        "compiled",
        Path("src/julia/Kamerton"),
        {"format": (("julia", "format.jl"),), "lint": (("plain", "lint"),)},
        SourceBudgets(450, 80, 300, 10),
    )
    # When: the registered executor runs both rows.
    assert gate_registry.run_registered_gates(tmp_path, (component,))
    # Then: only the Julia row receives the work-folder depot first, then the shared depot.
    assert seen["julia"]["JULIA_DEPOT_PATH"] == f"{tmp_path}/work:{tmp_path}/shared"
    assert seen["plain"].get("JULIA_DEPOT_PATH") != f"{tmp_path}/work:{tmp_path}/shared"


def test_should_give_native_julia_rows_the_shared_depots_when_the_front_door_runs_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a Julia row, a Cargo row and the shared-depot locator seam.
    monkeypatch.setattr(shared_tools, "julia_depot_path", lambda _root: "work:shared")
    # When: the front door forms each row's extra inputs.
    julia_inputs = native_rows._row_inputs(tmp_path, ("env", "julia", "-e", "1"), {"CARGO": "x"})
    cargo_inputs = native_rows._row_inputs(tmp_path, ("cargo", "build"), {"CARGO": "x"})
    # Then: Julia gets the depots, Cargo its own inputs, and neither gets the other's.
    assert julia_inputs == {"JULIA_DEPOT_PATH": "work:shared"}
    assert cargo_inputs == {"CARGO": "x"}


@pytest.mark.parametrize(
    "state",
    (
        pytest.param("absent", id="absent"),
        pytest.param("in-folder", id="in-folder-install"),
        pytest.param("located", id="shared-locator"),
    ),
)
def test_should_authenticate_the_quality_interpreter_when_the_front_door_reenters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    # Given: no environment, an in-folder environment, or a shared-place locator.
    root = tmp_path / "work"
    root.mkdir()
    if state == "in-folder":
        copy_python_pins(root, shared_tools.QUALITY_LOCK)
        (root / ".venv/bin").mkdir(parents=True)
        (root / ".venv/bin/python").write_text("in folder")
    elif state == "located":
        quality_environment(monkeypatch, root)
    # When: the front door locates the interpreter it re-enters.
    if state == "in-folder":
        with pytest.raises(BuildError, match="not a shared-tools locator"):
            execution._quality_python(root)
        return
    python = execution._quality_python(root)
    # Then: absence is left to the callers' setup message; a locator is authenticated first.
    assert python == root / ".venv/bin/python"
    assert python.is_file() == (state == "located")


def test_should_refuse_the_julia_depot_setup_when_an_old_depot_sits_at_the_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an older depot inside the work folder where the locator belongs.
    registry = repository(tmp_path)
    copy_julia_setup_inputs(tmp_path)
    shared = use_fixture_shared_root(monkeypatch, tmp_path)
    (tmp_path / shared_tools.JULIA_SHARED_DEPOT).mkdir(parents=True)
    # When: setup starts.
    with pytest.raises(shared_tools.SharedToolError, match="install inside the work folder"):
        julia.setup_shared_depot(registry, lambda *_args: pytest.fail("installed"))
    # Then: nothing is downloaded or created in the shared place.
    assert not shared.exists()


def _interpreters(root: Path, monkeypatch: pytest.MonkeyPatch, layout: str) -> None:
    """The quality and JAX interpreters as shared-place locators or as folders in the checkout."""
    runtime = "build/quality/python_jax/runtime"
    if layout == "in-folder":
        for folder in (".venv", runtime):
            (root / folder / "bin").mkdir(parents=True)
            (root / folder / "bin/python").symlink_to(sys.executable)
        return
    quality_environment(monkeypatch, root, Path(sys.executable))
    install = shared_tools.Install("python-runtime", {"fixture.lock": "c" * 64}, {})
    install_fixture(root, runtime, install, {"bin/python": Path(sys.executable)})


@pytest.mark.parametrize(
    "layout",
    (
        pytest.param("shared-locators", id="shared-locators"),
        pytest.param("in-folder", id="in-folder"),
    ),
)
def test_should_record_the_same_version_keys_when_interpreters_move_to_the_shared_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    # Given: the quality and an engine interpreter, either behind shared-place locators or as
    # the folders inside the checkout that the locators replace.
    root = tmp_path / "work"
    root.mkdir()
    _interpreters(root, monkeypatch, layout)
    monkeypatch.setattr(development_runtime, "_python_inventory", lambda *_args: {"python": "x"})
    commands: dict[tuple[str, ...], frozenset[str]] = {
        (".venv/bin/python", "-m", "pytest"): frozenset({"quality_tools"}),
        ("build/quality/python_jax/runtime/bin/python", "-m", "pytest"): frozenset({"python_jax"}),
    }
    # When: the development state records the interpreters' versions.
    versions = development_runtime._python_versions(root, commands)
    # Then: both layouts give the repository-relative keys, the quality host's unqualified and
    # the engine's under its owner, so recorded versions stay identical.
    assert sorted(versions) == [
        ".venv/bin/python",
        "python_jax::build/quality/python_jax/runtime/bin/python",
    ]


def test_should_create_a_new_folder_and_leave_the_old_one_when_a_lock_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a complete quality install for the checkout's real lock files, behind `.venv`.
    root = tmp_path / "work"
    root.mkdir()
    quality_environment(monkeypatch, root)
    old = (root / shared_tools.QUALITY_ENVIRONMENT).readlink()
    before = {path: path.read_bytes() for path in old.rglob("*") if path.is_file()}
    lock = root / shared_tools.QUALITY_LOCK
    # When: the lock file's bytes change.
    lock.write_bytes(lock.read_bytes() + b"# changed\n")
    lock_inputs = shared_tools.python_lock_inputs(root, shared_tools.QUALITY_LOCK)
    install = shared_tools.Install("python-quality", lock_inputs, {"python": "fixture"})
    # Then: the old locator no longer authenticates, the new inputs get their own folder, and
    # the old folder keeps every byte.
    with pytest.raises(shared_tools.SharedToolError, match="other lock files"):
        shared_tools.locate(root, shared_tools.QUALITY_ENVIRONMENT, "python-quality", lock_inputs)
    new = install_fixture(
        root, shared_tools.QUALITY_ENVIRONMENT, install, {"bin/python": b"new"}
    ).readlink()
    assert new != old and new.parent == old.parent
    assert {path: path.read_bytes() for path in old.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize(
    "engine", (pytest.param("python_jax", id="jax"), pytest.param("python_iree", id="iree"))
)
def test_should_preserve_merge_refusal_when_an_existing_sdk_conflicts_with_quality(
    engine: str,
) -> None:
    # Given: the actual SDK lock and a conflicting shared quality distribution.
    quality = {"ml-dtypes": "0.0"}
    # When: its existing composition is requested, never a last-wins overlay.
    with pytest.raises(RuntimeError, match="engine SDK and quality locks disagree"):
        bootstrap._engine_composition(ROOT, engine, quality)
    # Then: the real SDK still declares its original shared distribution.
    lock = bootstrap._engine_runtime_locks(ROOT)[engine]
    assert bootstrap.engine_locked_versions(ROOT / lock, engine)["ml-dtypes"] == "0.7.0"


def test_should_refuse_quality_overlay_when_standalone_installer_input_is_supplied() -> None:
    # Given: the real standalone installer record alongside an incompatible quality composition.
    quality = bootstrap.locked_versions(ROOT / shared_tools.QUALITY_LOCK)
    requirement = bootstrap._installer_requirement(ROOT, quality)
    # When: the input mapper is asked to suppress quality's consumed Torch identity.
    with pytest.raises(shared_tools.SharedToolError, match="must not overlay the quality lock"):
        shared_tools.python_lock_inputs(
            ROOT, shared_tools.QUALITY_LOCK, installer_requirement=requirement
        )
    # Then: ordinary quality inputs still bind the original CPU Torch source.
    assert shared_tools.python_lock_inputs(ROOT, shared_tools.QUALITY_LOCK)[
        "pylock.toml torch"
    ] == (shared_tools.torch_direct_url(ROOT))


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("extra", id="extra-installed-distribution"),
        pytest.param("missing", id="missing-runtime-distribution"),
        pytest.param("pip", id="wrong-installer-version"),
    ),
)
def test_should_refuse_inventory_drift_when_standalone_runtime_is_authenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    # Given: the exact real runtime closure plus its sole hash-installed pip distribution.
    expected = dict(
        bootstrap.engine_locked_versions(
            ROOT / "requirements/python_triton-rocm-runtime.lock.txt", "python_triton"
        )
    )
    expected["pip"] = bootstrap.locked_versions(ROOT / shared_tools.QUALITY_LOCK)["pip"]
    observed = dict(expected)
    if defect == "missing":
        del observed["triton"]
    else:
        observed["unapproved-extra" if defect == "extra" else "pip"] = "0.0"
    monkeypatch.setattr(
        bootstrap,
        "_probe",
        lambda *_args: json.dumps(
            [{"name": name, "version": version} for name, version in observed.items()]
        ),
    )
    # When: existing exact-inventory authentication receives the drifted install.
    with pytest.raises(RuntimeError, match="inventory differs from exact lock"):
        bootstrap._verify_inventory(tmp_path / "not-executed-python", tmp_path, expected)
    # Then: the source-selected installer/runtime versions remain unchanged.
    assert expected["pip"] == "26.3" and "triton" in expected
