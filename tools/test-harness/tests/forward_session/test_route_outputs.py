"""A forward-session route binds this checkout's own build outputs, never stale or nearby ones."""

import hashlib
import os
import shutil
import subprocess
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session import plan_preparation, route_outputs
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    descriptor_identity,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_build import registered_build_commands
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.runtime.route_inputs import cpp_build_intent
from kamerton_benchmark.storage.store import FileStore
from meas_policy_test_support import load_synthetic_session_settings

_ROOT = Path(__file__).resolve().parents[4]
_ENGINE = "dotnet_optimized"


def test_should_stream_large_staged_binary_when_prepared_inventory_is_bound(tmp_path: Path) -> None:
    # Given: a sparse staged image larger than ordinary JSON's unchanged 16 MiB ceiling.
    directory = Path("build/plan")
    image = tmp_path / directory / "deployment/outputs/engine"
    image.parent.mkdir(parents=True)
    with image.open("xb") as writer:
        writer.write(b"TEST_ONLY binary image")
        writer.truncate(MAXIMUM_JSON_BYTES + 1)
    with image.open("rb") as reader:
        expected = hashlib.file_digest(reader, "sha256").hexdigest()
    # When: preparation binds generated-file metadata, not a JSON document or engine proof.
    records = plan_preparation._prepared_files(tmp_path, directory)
    # Then: the complete binary identity is retained without a copy or a raised JSON limit.
    assert records == [
        {
            "path": image.relative_to(tmp_path).as_posix(),
            "byte_count": MAXIMUM_JSON_BYTES + 1,
            "sha256": expected,
        }
    ]
    with pytest.raises(BenchmarkError) as caught:
        load_json(image, "ordinary JSON remains bounded")
    assert caught.value.code == "BENCH_JSON_SIZE"
    control = tmp_path / "control.json"
    control.write_bytes(b'{"bounded":true}')
    assert load_json(control, "ordinary JSON control") == {"bounded": True}


@pytest.mark.parametrize(
    "kind", ["symlink", "hardlink", "fifo"], ids=["symlink", "hardlink", "fifo"]
)
def test_should_preserve_inode_custody_when_prepared_inventory_contains_special_file(
    tmp_path: Path, kind: str
) -> None:
    # Given: caller-owned bytes and a prepared entry that is not singly-linked regular custody.
    source = tmp_path / "prior-image"
    source.write_bytes(b"immutable earlier evidence")
    folder = tmp_path / "prepared"
    folder.mkdir()
    image = folder / "image"
    if kind == "symlink":
        image.symlink_to(source)
    elif kind == "hardlink":
        os.link(source, image)
    else:
        os.mkfifo(image)
    # When: the binary-safe inventory visits that entry; a FIFO must not block opening.
    with pytest.raises(BenchmarkError) as caught:
        plan_preparation._prepared_files(tmp_path, Path("prepared"))
    # Then: no link is followed or relabelled, and the original bytes remain untouched.
    assert caught.value.code == (
        "BENCH_SESSION_SETTINGS" if kind == "symlink" else "BENCH_FILE_READ"
    )
    assert source.read_bytes() == b"immutable earlier evidence"


def test_should_refuse_mutation_when_prepared_inventory_is_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one opened regular image whose bytes change after its streaming digest completes.
    folder = tmp_path / "prepared"
    folder.mkdir()
    image = folder / "image"
    image.write_bytes(b"original bytes")
    actual = descriptor_identity

    def mutate(descriptor: int, *, error_code: str) -> tuple[int, str]:
        result = actual(descriptor, error_code=error_code)
        image.write_bytes(b"changed bytes and extent")
        return result

    monkeypatch.setattr(plan_preparation, "descriptor_identity", mutate)
    # When: inventory tries to retain a digest from a changing inode.
    with pytest.raises(BenchmarkError, match="changed while hashing") as caught:
        plan_preparation._prepared_files(tmp_path, Path("prepared"))
    # Then: no stale digest is accepted as the identity of the changed prepared file.
    assert caught.value.code == "BENCH_FILE_READ"


def _execution() -> JsonObject:
    settings = load_json(
        _ROOT / "benchmarks/plans/dotnet-optimized-forward-session.json", "settings"
    )
    return require_object(settings["requested_execution"], "execution")


def test_should_bind_the_producer_assembly_first_when_a_dotnet_build_exists(
    tmp_path: Path,
) -> None:
    # Given: the real .NET layout and a fake built runner directory for the optimized engine.
    root = tmp_path / "repository"
    for relative in ("spec/dotnet-package-layout.json", *route_outputs.DOTNET_RUNTIME_INPUTS):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, root / relative)
    project = root / "src/dotnet/Kamerton.Optimized.Runner/Kamerton.Optimized.Runner.csproj"
    project.parent.mkdir(parents=True)
    project.write_text("<Project />")
    output = root / "build/dotnet/bin/Kamerton.Optimized.Runner/Release/net11.0"
    output.mkdir(parents=True)
    for name in ("kamerton-engine-dotnet_optimized", "Kamerton.Optimized.dll", "A.dll", "a.pdb"):
        (output / name).write_bytes(name.encode())
    # When: its outputs are bound.
    argv, outputs, runtime = route_outputs.dotnet_outputs(root, _ENGINE, _execution())
    # Then: the producer assembly comes first, debug symbols are not bound, inputs are the SDK pins.
    names = [Path(str(record["path"])).name for record in outputs]
    assert names == ["Kamerton.Optimized.dll", "A.dll", "kamerton-engine-dotnet_optimized"]
    assert argv == [str(output / "kamerton-engine-dotnet_optimized")]
    assert [record["path"] for record in runtime] == list(route_outputs.DOTNET_RUNTIME_INPUTS)


def test_should_ask_for_a_build_when_the_dotnet_runner_is_missing(tmp_path: Path) -> None:
    # Given: the real layout but no built runner.
    root = tmp_path / "repository"
    (root / "spec").mkdir(parents=True)
    layout = "spec/dotnet-package-layout.json"
    shutil.copyfile(_ROOT / layout, root / layout)
    project = root / "src/dotnet/Kamerton.Optimized.Runner/Kamerton.Optimized.Runner.csproj"
    project.parent.mkdir(parents=True)
    project.write_text("<Project />")
    # When: its outputs are bound.
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.dotnet_outputs(root, _ENGINE, _execution())
    # Then: the user is told to build first; nothing stale is bound.
    assert caught.value.code == "BENCH_ENGINE_BUILD"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("backend_id", "cpu_scalar", id="other-backend"),
        pytest.param("provider_id", "project_owned_scalar", id="other-provider"),
    ],
)
def test_should_refuse_a_dotnet_route_when_its_backend_or_provider_is_not_the_engines(
    field: str, value: str
) -> None:
    # Given: the optimized route naming another .NET engine's backend or provider.
    execution = _execution()
    execution[field] = value
    # When: its outputs are bound.
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.dotnet_outputs(_ROOT, _ENGINE, execution)
    # Then: the route is refused before any build output is read.
    assert caught.value.code == "BENCH_ENGINE_LAYOUT"


@pytest.mark.parametrize(
    "engine_id",
    ("rust_educational", "rust_optimized", "rust_cubecl", "rust_burn"),
    ids=["rust_educational", "rust_optimized", "rust_cubecl", "rust_burn"],
)
def test_should_follow_the_registered_native_build_when_the_rust_binary_is_located(
    tmp_path: Path,
    engine_id: str,
) -> None:
    # Given: the real build registry and a Rust engine's own executable at its target path.
    root = tmp_path / "repository"
    (root / "spec").mkdir(parents=True)
    shutil.copyfile(_ROOT / "spec/quality-gates.json", root / "spec/quality-gates.json")
    binary = root / f"build/rust/x86_64-unknown-linux-gnu/release/kamerton-engine-{engine_id}"
    # When: the binary is looked up before and after it exists.
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.rust_executable(root, engine_id)
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"engine")
    found = route_outputs.rust_executable(root, engine_id)
    lock = root / "src/rust/Cargo.lock"
    lock.parent.mkdir(parents=True)
    lock.write_bytes(b"locked runtime inputs")
    outputs, runtime = route_outputs.built_outputs(root, engine_id, {})
    # Then: a missing build is refused and the located path is the registered release target.
    assert caught.value.code == "BENCH_ENGINE_BUILD"
    assert found == binary
    assert [record["path"] for record in outputs] == [binary.relative_to(root).as_posix()]
    assert [record["path"] for record in runtime] == ["src/rust/Cargo.lock"]


@pytest.mark.parametrize(
    ("engine_id", "plan_id"),
    (
        ("rust_educational", "rust-educational-forward-session"),
        ("rust_optimized", "rust-optimized-portable-forward-session"),
        ("rust_cubecl", "rust-cubecl-hip-forward-session"),
        ("rust_burn", "rust-burn-cpu-forward-session"),
        ("rust_burn", "rust-burn-rocm-forward-session"),
    ),
    ids=[
        "rust_educational-rust-educational-forward-session",
        "rust_optimized-rust-optimized-portable-forward-session",
        "rust_cubecl-rust-cubecl-hip-forward-session",
        "rust_burn-rust-burn-cpu-forward-session",
        "rust_burn-rust-burn-rocm-forward-session",
    ],
)
def test_should_stage_the_matching_rust_engine_when_a_session_route_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str, plan_id: str
) -> None:
    # Given: settings for a Rust engine, with output staging owned by the existing Rust helper.
    path = Path("benchmarks/plans") / f"{plan_id}.json"
    settings = load_synthetic_session_settings(path)
    observed: list[str] = []
    output: JsonObject = {"path": "engine", "byte_count": 6, "sha256": "a" * 64}

    def staged(
        root: Path, _store: FileStore, directory: Path, selected_engine: str, child: JsonObject
    ) -> tuple[list[str], list[JsonObject], list[JsonObject]]:
        assert child == {"PATH": "/usr/bin"}
        observed.append(selected_engine)
        return [str(root / directory / "deployment/engine")], [output], []

    monkeypatch.setattr(plan_preparation, "rust_outputs", staged)
    monkeypatch.setattr(plan_preparation, "runtime_input_closure", lambda *_args, **_kwargs: [])
    # When: the plan binds its ordinary executable.
    with closing(FileStore(tmp_path)) as store:
        binding = plan_preparation._route_binding(
            _ROOT, StorageContext(store, Path("build/plan")), settings, {"PATH": "/usr/bin"}
        )
    # Then: all routes use the same staging mechanism, but never another engine's binary.
    assert observed == [engine_id]
    assert binding["build_outputs"] == [output]
    assert binding["producer_identity_sha256"] == output["sha256"]
    assert binding["qualification"] is None


def test_should_accept_a_system_only_executable_when_dependencies_are_observed() -> None:
    # Given: an ordinary system executable that loads only system libraries.
    executable = Path(str(shutil.which("true") or shutil.which("true", path="/usr/bin:/bin")))
    record: JsonObject = {"path": "true", "byte_count": 1, "sha256": "0" * 64}
    # When: its dependencies are observed.
    witness = route_outputs.dependency_witness(executable, record, {"PATH": "/usr/bin:/bin"})
    # Then: both observations are retained and no executable-relative dependency is reported.
    assert witness["no_executable_relative_dependencies"] is True
    observations = require_array(witness["observations"], "observations")
    assert len(observations) == len(route_outputs._DEPENDENCY_TOOLS)
    assert witness["needed_libraries"]
    assert witness["resolved_libraries"]


def test_should_bind_the_shipping_mojo_image_when_no_test_only_sidecar_exists(
    tmp_path: Path,
) -> None:
    # Given: the real layout and recipe, but no shipping executable yet.
    for relative in ("spec/mojo-package-layout.json", "src/mojo/Makefile"):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, destination)
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.mojo_outputs(tmp_path)
    assert caught.value.code == "BENCH_ENGINE_BUILD"
    binary = tmp_path / "build/mojo/quality-gates/kamerton-engine-mojo"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"shipping image")
    # When: the existing shipping output is bound in place, not copied or rebuilt.
    argv, outputs, runtime = route_outputs.mojo_outputs(tmp_path)
    # Then: only that image and its build recipe are selected; no JIT test shim is required.
    assert argv == [str(binary)]
    assert [record["path"] for record in outputs] == [binary.relative_to(tmp_path).as_posix()]
    assert [record["path"] for record in runtime] == ["src/mojo/Makefile"]
    assert route_outputs.built_outputs(tmp_path, "mojo", {}) == (outputs, runtime)


def test_should_refuse_an_executable_when_it_loads_neighbouring_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a dynamic section that names a run path relative to the executable.
    def observed(argv: list[str], _environment: dict[str, str]) -> JsonObject:
        dynamic = " (RUNPATH) Library runpath: [$ORIGIN]"
        return {"argv": list(argv), "exit_code": 0, "stdout": dynamic, "stderr": ""}

    monkeypatch.setattr(route_outputs, "_observe", observed)
    record: JsonObject = {"path": "engine", "byte_count": 1, "sha256": "0" * 64}
    # When: its dependencies are checked.
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.dependency_witness(Path("/engine"), record, {"PATH": "/usr/bin:/bin"})
    # Then: staging refuses, since a copied executable would load different neighbours.
    assert caught.value.code == "BENCH_OUTPUT_STAGING"


@pytest.mark.parametrize(
    "fault",
    ["none", "absolute-needed", "transitive", "symlink", "missing", "unmatched", "duplicate"],
    ids=["none", "absolute-needed", "transitive", "symlink", "missing", "unmatched", "duplicate"],
)
def test_should_bind_needed_entries_when_system_resolutions_are_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: tool observations with no RPATH/RUNPATH/ORIGIN. One selected fault
    # plants a non-system absolute DT_NEEDED entry; another escapes via a symlink.
    system = tmp_path / "system"
    system.mkdir()
    library = system / "libfixture.so"
    library.write_bytes(b"synthetic system library")
    outside = tmp_path / "libprivate.so"
    outside.write_bytes(b"synthetic private library")
    loader = system / "ld-fixture.so"
    loader.write_bytes(b"synthetic loader")
    needed = str(outside) if fault == "absolute-needed" else "libfixture.so"
    resolved = outside if fault == "absolute-needed" else library
    if fault == "symlink":
        resolved = system / "libalias.so"
        resolved.symlink_to(outside)
    dynamic = f" (NEEDED) Shared library: [{needed}]\n (NEEDED) Shared library: [ld-fixture.so]\n"
    output = f"{needed} => {resolved} (0x123)\n{loader} (0x456)\n"
    if fault == "transitive":
        output += f"libprivate.so => {outside} (0x789)\n"
    if fault == "missing":
        output = f"{needed} => not found\n{loader} (0x456)\n"
    if fault == "unmatched":
        dynamic += " (NEEDED) Shared library: [libunreported.so]\n"
    if fault == "duplicate":
        output += f"{needed} => {library} (0x123)\n"
    environments: list[dict[str, str]] = []

    def observed(argv: list[str], environment: dict[str, str]) -> JsonObject:
        environments.append(environment)
        text = dynamic if Path(argv[0]).name == "readelf" else output
        return {"argv": list(argv), "exit_code": 0, "stdout": text, "stderr": ""}

    monkeypatch.setattr(route_outputs, "_SYSTEM_LIBRARY_ROOTS", (system,))
    monkeypatch.setattr(route_outputs, "_observe", observed)
    child: JsonObject = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "PYTEST_ADDOPTS": ""}
    record: JsonObject = {"path": "engine", "byte_count": 1, "sha256": "0" * 64}
    # When: the witness is built from the same closed environment as the engine.
    if fault != "none":
        with pytest.raises(BenchmarkError) as caught:
            route_outputs.dependency_witness(Path("/engine"), record, child)
        assert caught.value.code == "BENCH_OUTPUT_STAGING"
        return
    witness = route_outputs.dependency_witness(Path("/engine"), record, child)
    # Then: both direct dependencies have actual resolved paths, including the loader.
    assert witness["needed_libraries"] == [
        {"needed": "libfixture.so", "resolved_path": str(library)},
        {"needed": "ld-fixture.so", "resolved_path": str(loader)},
    ]
    assert environments == [child, child]
    assert witness["environment"] == child


@pytest.mark.parametrize(
    "value", [None, False, 7, [], {}], ids=["null", "bool", "int", "array", "object"]
)
def test_should_refuse_non_string_environment_when_dependencies_are_about_to_be_observed(
    monkeypatch: pytest.MonkeyPatch, value: JsonValue
) -> None:
    # Given: a bound child environment with a value no process environment can represent.
    def observed(_argv: list[str], _environment: dict[str, str]) -> JsonObject:
        pytest.fail("invalid environment must be refused before dependency probes")

    monkeypatch.setattr(route_outputs, "_observe", observed)
    record: JsonObject = {"path": "engine", "byte_count": 1, "sha256": "0" * 64}
    # When: validation precedes tool lookup, observation and retained witness construction.
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.dependency_witness(Path("/engine"), record, {"PATH": value})
    # Then: invalid types fail without coercion, omission or an attempted probe.
    assert caught.value.code == "BENCH_SCHEMA_TYPE"


@pytest.mark.parametrize(
    "name",
    ["LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"],
    ids=["LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"],
)
def test_should_refuse_loader_overrides_when_dependencies_are_about_to_be_observed(
    name: str,
) -> None:
    # Given: an override that the ordinary closed child environment cannot contain.
    record: JsonObject = {"path": "engine", "byte_count": 1, "sha256": "0" * 64}
    # When: a witness is requested with that override.
    # Then: the override is refused, not silently removed from a different launch environment.
    with pytest.raises(BenchmarkError, match="loader overrides"):
        route_outputs.dependency_witness(Path("/engine"), record, {name: "/private"})


def test_should_not_inherit_parent_loader_overrides_when_dependencies_are_observed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: hostile parent variables, but a closed child environment.
    monkeypatch.setenv("LD_PRELOAD", "/parent/preload.so")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/parent/libraries")
    captured: list[dict[str, str]] = []

    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        assert options["env"] == {"PATH": "/usr/bin:/bin"}
        captured.append({"PATH": "/usr/bin:/bin"})
        return subprocess.CompletedProcess(argv, 0, "observed", "")

    monkeypatch.setattr(subprocess, "run", run)
    # When: the observation command is launched.
    observation = route_outputs._observe(["readelf", "-d", "/engine"], {"PATH": "/usr/bin:/bin"})
    # Then: explicit env replaces inherited variables; output remains retained.
    assert captured == [{"PATH": "/usr/bin:/bin"}]
    assert observation["stdout"] == "observed"


@pytest.mark.parametrize("engine", ["cpp_hip", "cpp_kokkos"], ids=("hip", "kokkos"))
def test_should_bind_only_the_registered_cpp_device_output_when_its_source_receipt_is_checked(
    tmp_path: Path, engine: str
) -> None:
    # Given: the real registered build/layout, not a nearby host or debug executable.
    for relative in ("spec/cpp-package-layout.json", "spec/quality-gates.json"):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, destination)
    plan = engine.replace("_", "-") + "-forward-session"
    settings = load_synthetic_session_settings(Path(f"benchmarks/plans/{plan}.json"))
    directory = tmp_path / f"build/{engine.replace('_', '-')}/gate-device-release"
    binary = directory / f"kamerton-engine-{engine}"
    host = directory.parent / "gate-host-release" / binary.name
    host.parent.mkdir(parents=True)
    host.write_bytes(b"wrong host output")

    # When: preparation is attempted with only the host output, then with the shipping build.
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.cpp_outputs(tmp_path, engine, settings.execution)
    assert caught.value.code == "BENCH_ENGINE_BUILD"
    directory.mkdir()
    binary.write_bytes(b"device shipping image")
    receipt = directory / "compiler-source-inputs.json"
    receipt.write_bytes(b"compiler source receipt identity")
    argv, outputs, runtime = route_outputs.cpp_outputs(tmp_path, engine, settings.execution)

    # Then: the image and compiler/source proof remain separate; this helper invents no producer.
    assert argv == [str(binary)]
    assert [record["path"] for record in outputs] == [binary.relative_to(tmp_path).as_posix()]
    assert [record["path"] for record in runtime] == [receipt.relative_to(tmp_path).as_posix()]
    assert route_outputs.built_outputs(tmp_path, engine, settings.execution) == (outputs, runtime)


@pytest.mark.parametrize("engine", ["cpp_hip", "cpp_kokkos"], ids=("hip", "kokkos"))
@pytest.mark.parametrize(
    "fault",
    ["configuration", "build", "symlink", "provider"],
    ids=["configuration", "build", "symlink", "provider"],
)
def test_should_refuse_cpp_outputs_when_registered_build_or_route_custody_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str, fault: str
) -> None:
    # Given: a C++ shipping location with one crossed route, build selector or symlink.
    for relative in ("spec/cpp-package-layout.json", "spec/quality-gates.json"):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, destination)
    plan = engine.replace("_", "-") + "-forward-session"
    settings = load_synthetic_session_settings(Path(f"benchmarks/plans/{plan}.json"))
    directory = tmp_path / f"build/{engine.replace('_', '-')}/gate-device-release"
    directory.mkdir(parents=True)
    binary = directory / f"kamerton-engine-{engine}"
    binary.write_bytes(b"device image")
    (directory / "compiler-source-inputs.json").write_bytes(b"source receipt")
    if fault in {"configuration", "build"}:
        commands = registered_build_commands(tmp_path, engine)
        if fault == "configuration":
            require_array(commands[0], "configure").remove("-DCMAKE_BUILD_TYPE=Release")
        else:
            commands = [commands[0]]
        monkeypatch.setattr(route_outputs, "registered_build_commands", lambda *_args: commands)
    elif fault == "symlink":
        target = directory / "nearby"
        target.write_bytes(b"nearby image")
        binary.unlink()
        binary.symlink_to(target)
    else:
        settings.execution["provider_id"] = "another_provider"
    # When: the normal C++ route helper observes the mismatched custody.
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.cpp_outputs(tmp_path, engine, settings.execution)
    # Then: no fallback executable, unoptimized output or unregistered provider is bound.
    assert caught.value.code == (
        "BENCH_ROUTE_IDENTITY" if fault == "provider" else "BENCH_ENGINE_BUILD"
    )


@pytest.mark.parametrize("engine", ["cpp_hip", "cpp_kokkos"], ids=("hip", "kokkos"))
def test_should_declare_cpp_intent_when_future_artifact_identities_are_not_yet_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    # Given: actual C++ settings/layout selectors, but an explicitly synthetic source projection.
    plan = engine.replace("_", "-") + "-forward-session"
    settings = load_synthetic_session_settings(Path(f"benchmarks/plans/{plan}.json"))
    source: JsonObject = {
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["TEST_ONLY-source"],
        "spec_versions": {},
        "file_format_versions": {},
        "protocol_versions": {},
    }
    monkeypatch.setattr(plan_preparation, "source_identity", lambda *_args, **_kwargs: source)
    monkeypatch.setattr(
        plan_preparation,
        "runtime_input_closure",
        lambda *_args, **_kwargs: pytest.fail("preparation tried to capture a future receipt"),
    )
    # When: the shared preparer binds this engine without touching other family routes.
    with closing(FileStore(tmp_path)) as store:
        binding = plan_preparation._route_binding(
            _ROOT, StorageContext(store, Path("build/plan")), settings, {"PATH": "/usr/bin"}
        )
    # Then: the immutable plan pins source/recipe/selector, not unknown future image/receipt bytes.
    intent = require_object(binding["build_intent"], "intent")
    assert intent["engine_id"] == engine and intent["source"] == source
    assert binding["argv"] == [str(_ROOT / str(intent["output_path"]))]
    assert binding["runtime_inputs"] == []
    assert "build_outputs" not in binding and "producer_identity_sha256" not in binding
    assert binding["qualification"] is None
    with pytest.raises(BenchmarkError):
        cpp_build_intent(
            binding, "python_jax", "forward", "ordinary_forward_session_completed_work_v1"
        )
    assert (
        cpp_build_intent(binding, engine, "train", "ordinary_train_session_completed_work_v1")
        == intent
    )
    with pytest.raises(BenchmarkError):
        cpp_build_intent(binding, engine, "train", "ordinary_forward_session_completed_work_v1")
    with pytest.raises(BenchmarkError):
        cpp_build_intent(
            binding | {"build_outputs": []},
            engine,
            "forward",
            "ordinary_forward_session_completed_work_v1",
        )


_CURRENT_TREE = "c" * 40


@pytest.mark.parametrize(
    ("engine_id", "embedded", "accepted"),
    [
        pytest.param("mojo", _CURRENT_TREE, True, id="mojo-current"),
        pytest.param("mojo", "0" * 40, False, id="mojo-older-tree"),
        pytest.param("rust_optimized", _CURRENT_TREE, True, id="rust-current"),
        pytest.param("rust_optimized", "0" * 40, False, id="rust-older-tree"),
    ],
)
def test_should_refuse_a_built_output_when_it_embeds_another_source_tree(
    tmp_path: Path, engine_id: str, embedded: str, accepted: bool
) -> None:
    # Given: a built output whose build metadata names this source tree.
    binary = tmp_path / "build/engine"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'\x7fELF build metadata {"tree":"' + embedded.encode() + b'"}')
    outputs: list[JsonObject] = [{"path": "build/engine", "byte_count": 1, "sha256": "a" * 64}]

    # When: preparation checks it against the engine's current tree.
    if accepted:
        route_outputs.require_current_build(tmp_path, engine_id, _CURRENT_TREE, outputs)
        return
    with pytest.raises(BenchmarkError) as caught:
        route_outputs.require_current_build(tmp_path, engine_id, _CURRENT_TREE, outputs)

    # Then: an output of an older tree is refused as a build to run, before any plan exists.
    assert caught.value.code == "BENCH_ENGINE_BUILD"
    assert "build the engine again" in str(caught.value)
