"""HIP frontend-denominator and device-only source-input controls."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.runtime.source_binding import capture_source_binding, verify_source_binding
from kamerton_quality.coverage_cpp import coverage_cpp_environment, coverage_cpp_runtime
from kamerton_smoke.cpp_build_inputs import command_arguments, retain_text, retained_text
from kamerton_smoke.cpp_dependency_inputs import (
    dependency_arguments,
    dependency_paths,
    discover_dependencies,
    frontend_dependency_commands,
)
from kamerton_smoke.cpp_receipt_inputs import encode_receipt
from kamerton_smoke.cpp_source_inputs import (
    RECEIPT_NAME,
    _InputPaths,
    receipt_paths,
    write_compiler_metadata,
)
from kamerton_smoke.source_inputs import SourceInputError, verified_input_tree
from sources.test_source_input_tree import _git

from compiler_inputs.cpp_compiler_fixture import BUILD as _BUILD
from compiler_inputs.cpp_compiler_fixture import SOURCE as _SOURCE
from compiler_inputs.cpp_compiler_fixture import configure_native as _configure
from compiler_inputs.cpp_compiler_fixture import receipt as _receipt
from compiler_inputs.cpp_compiler_fixture import (
    rocm_clangxx,
    write_native_metadata,
)
from compiler_inputs.test_cpp_consumed_inputs import (
    _refusal_cause,
    _retained,
    native_repository,
    source_repository,
)

__all__ = ["native_repository", "source_repository"]
_DEVICE_HEADER = "src/cpp/hip/device-only.hpp"
_HOST_HEADER = "src/cpp/hip/host-only.hpp"
_REPOSITORY = Path(__file__).resolve().parents[4]


def test_should_remove_only_link_action_pairs_when_probe_selects_preprocessing() -> None:
    # Given: Real preprocessing controls and two separate offload-linker operand pairs.
    arguments = (
        "/compiler/clang++",
        "-Werror",
        "-DVALUE=42",
        "-include",
        "conditional.hpp",
        "-xhip",
        "--offload-arch=gfx1151",
        "-fprofile-instr-generate=profile-%p.raw",
        "-fcoverage-mapping",
        "-Xclang=-mllvm",
        "-Xclang=-system-headers-coverage",
        "-Xoffload-linker=amdgcn-amd-amdhsa",
        "/runtime/profile.a",
        "-Xoffload-linker",
        "-plugin-opt=-amdgpu-internalize-symbols=false",
        "-c",
        "input.cpp",
        "-o",
        "input.o",
    )
    # When: The exact original immutable recipe is projected to preprocessing-only action.
    observed = dependency_arguments(arguments)
    # Then: Header/target/profile/Werror controls survive, not warning suppression or linker jobs.
    assert observed == (
        "/compiler/clang++",
        "-Werror",
        "-DVALUE=42",
        "-include",
        "conditional.hpp",
        "-xhip",
        "--offload-arch=gfx1151",
        "-fprofile-instr-generate=profile-%p.raw",
        "-fcoverage-mapping",
        "-Xclang=-mllvm",
        "-Xclang=-system-headers-coverage",
        "input.cpp",
        "-M",
        "-MT",
        "kamerton-inputs",
    )
    assert (
        arguments[arguments.index("-Xoffload-linker=amdgcn-amd-amdhsa") + 1] == "/runtime/profile.a"
    )


@pytest.mark.parametrize(
    "tail",
    [
        pytest.param(("-Xoffload-linker",), id="missing-bare-operand"),
        pytest.param(("-Xoffload-linker=amdgcn-amd-amdhsa",), id="missing-targeted-operand"),
        pytest.param(("-Xoffload-linker=", "/runtime/profile.a"), id="empty-target"),
        pytest.param(("-Xoffload-linker=amdgcn-amd-amdhsa", ""), id="empty-operand"),
    ],
)
def test_should_refuse_dependency_command_when_offload_link_pairs_are_malformed(
    tail: tuple[str, ...],
) -> None:
    # Given: An incomplete linker option cannot authenticate its exact compiler operand.
    arguments = ("/compiler/clang++", *tail)
    # When: Dependency derivation validates the complete option/operand grammar.
    with pytest.raises(SourceInputError, match="offload-linker option lacks"):
        dependency_arguments(arguments)
    # Then: Caller input has not been consumed or repaired in place.
    assert arguments == ("/compiler/clang++", *tail)


def test_should_emit_database_when_bound_targets_override_disabled_global_export(
    tmp_path: Path,
) -> None:
    # Given: A fresh real CMake graph with explicit OFF and a compiled child target.
    source = tmp_path / "source"
    child = source / "child"
    child.mkdir(parents=True)
    (source / "input.cpp").write_text("int root_value() { return 1; }\n")
    (child / "input.cpp").write_text("int child_value() { return 2; }\n")
    (child / "CMakeLists.txt").write_text("add_library(child STATIC input.cpp)\n")
    helper = _REPOSITORY / "src/cpp/configuration/cmake/producer_metadata.cmake"
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(Control LANGUAGES CXX)\n"
        "set(CMAKE_EXPORT_COMPILE_COMMANDS OFF)\n"
        "add_library(root STATIC input.cpp)\nadd_subdirectory(child)\n"
        f'include("{helper}")\n'
        'kamerton_cpp_metadata_targets("${CMAKE_SOURCE_DIR}")\n'
    )
    host = coverage_cpp_runtime.runner_host(_REPOSITORY)
    environment = coverage_cpp_environment.build_closed_environment(_REPOSITORY, host)
    build = tmp_path / "build"
    # When: The production metadata target walk enables real generator output, not a fake JSON.
    subprocess.run(
        (
            str(host.targets["cmake"]),
            "-S",
            str(source),
            "-B",
            str(build),
            "-G",
            "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={host.targets['ninja']}",
            f"-DCMAKE_CXX_COMPILER={rocm_clangxx()}",
        ),
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    rows = json.loads((build / "compile_commands.json").read_bytes())
    # Then: Both actual compiled translation units have emitted commands despite global OFF.
    assert {row["file"] for row in rows} == {str(source / "input.cpp"), str(child / "input.cpp")}


@pytest.fixture
def hip_repository(native_repository: Path) -> Path:
    root = native_repository
    compiler = rocm_clangxx()
    (root / _DEVICE_HEADER).write_text("inline constexpr int answer = 43;\n")
    (root / _HOST_HEADER).write_text("inline constexpr int answer = 42;\n")
    (root / _SOURCE).write_text(
        '#if defined(__HIP_DEVICE_COMPILE__)\n#include "device-only.hpp"\n'
        '#else\n#include "host-only.hpp"\n#endif\nint observed() { return answer; }\n'
    )
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(
        project.read_text()
        + "set(CMAKE_CXX_SCAN_FOR_MODULES OFF)\n"
        + "set_property(TARGET control PROPERTY CXX_SCAN_FOR_MODULES OFF)\n"
        + "target_compile_options(control PRIVATE -xhip --offload-arch=gfx1151)\n"
        + 'target_compile_definitions(control PRIVATE "PRICE=$19")\n'
    )
    registry_path = root / "spec/quality-gates.json"
    registry = json.loads(registry_path.read_bytes())
    command = registry["components"][0]["gates"]["build"][0]
    command[-1] = f"-DCMAKE_CXX_COMPILER={compiler}"
    registry_path.write_text(json.dumps(registry))
    _git(root, "add", ".")
    _git(root, "commit", "-m", "separate actual HIP frontend readsets")
    _configure(root)
    write_compiler_metadata(
        root, root / _BUILD, "cpp_hip", root / _BUILD / "producer-input-paths.txt"
    )
    return root


def test_should_bind_both_conditional_headers_when_real_hip_frontends_read_different_inputs(
    hip_repository: Path,
) -> None:
    # Given: host and device preprocessors include different project headers.
    root = hip_repository
    receipt = _receipt(root)
    unit = cast(list[dict[str, object]], receipt["translation_units"])[0]
    # When: source binding uses every frontend emitted by the real driver.
    binding = capture_source_binding(root, "cpp_hip")
    jobs = cast(list[dict[str, object]], unit["dependency_jobs"])
    # Then: the host-only native depfile cannot conceal the device-only input.
    assert {_DEVICE_HEADER, _HOST_HEADER} <= set(cast(list[str], binding["source_input_paths"]))
    assert {"-fcuda-is-device" in cast(list[str], job["command"]) for job in jobs} == {True, False}
    assert any(_DEVICE_HEADER in cast(list[str], job["paths"]) for job in jobs)
    assert any(_HOST_HEADER in cast(list[str], job["paths"]) for job in jobs)
    assert all("PRICE=$19" in cast(list[str], job["command"]) for job in jobs)


def test_should_bind_original_link_options_when_real_hip_probe_omits_link_action(
    hip_repository: Path,
) -> None:
    # Given: The same real HIP fixture now carries the coverage device-link option pair.
    root = hip_repository
    option = "-Xoffload-linker=amdgcn-amd-amdhsa"
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(
        project.read_text() + f"target_compile_options(control PRIVATE -Werror {option} "
        "-plugin-opt=-amdgpu-internalize-symbols=false)\n"
    )
    _git(root, "add", ".")
    _git(root, "commit", "-m", "real preprocessing with device-link options")
    _configure(root)
    write_native_metadata(root)
    receipt = _receipt(root)
    unit = cast(list[dict[str, object]], receipt["translation_units"])[0]
    arguments = cast(list[str], unit["arguments"])
    # When: Actual host/device discovery succeeds and original database replay authenticates it.
    paths = receipt_paths(receipt)
    assert {_DEVICE_HEADER, _HOST_HEADER} <= set(paths)
    assert option in arguments and option not in cast(list[str], unit["dependency_command"])
    assert len(cast(list[object], unit["dependency_jobs"])) == len({"host", "device"})
    # Then: A later original-linker-operand tamper is refused despite identical preprocessing.
    arguments[arguments.index(option) + 1] = "-plugin-opt=forged"
    with pytest.raises(SourceInputError, match="original compile database"):
        receipt_paths(receipt)


@pytest.mark.parametrize(
    "defect",
    ["omitted-job", "omitted-plan", "omitted-device-header"],
    ids=("omitted-job", "omitted-plan", "omitted-device-header"),
)
def test_should_refuse_incomplete_frontend_evidence_when_source_claims_a_smaller_readset(
    hip_repository: Path, tmp_path: Path, defect: str
) -> None:
    # Given: authentic native evidence includes both conditional headers.
    root = hip_repository
    receipt = _receipt(root)
    unit = cast(list[dict[str, object]], receipt["translation_units"])[0]
    # When: a frontend or a compiler-required header is omitted from the claim.
    if defect != "omitted-device-header":
        unit["dependency_jobs"] = []
        if defect == "omitted-plan":
            unit["dependency_driver_plan"] = ""
        (root / _BUILD / RECEIPT_NAME).write_text(json.dumps(encode_receipt(receipt)))
        with pytest.raises(BenchmarkError) as caught:
            capture_source_binding(root, "cpp_hip")
    else:
        retained = tmp_path / "retained-hip"
        binding = _retained(root, retained)
        paths = tuple(path for path in receipt_paths(receipt) if path != _DEVICE_HEADER)
        binding["source_tree"] = verified_input_tree(root, paths).tree
        binding["source_input_paths"] = list(paths)
        with pytest.raises(BenchmarkError) as caught:
            verify_source_binding(root, retained, "cpp_hip", binding)
    # Then: self-consistency does not replace complete native dependency evidence.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    expected = {
        "omitted-job": "omits an emitted job",
        "omitted-plan": "lack their original plan",
        "omitted-device-header": "claimed source tree differ",
    }
    assert expected[defect] in _refusal_cause(caught.value)


def _plan_row(*arguments: str) -> str:
    return " ".join(json.dumps(argument) for argument in arguments)


@pytest.mark.parametrize(
    "defect",
    ["host", "device", "action", "unknown-tool", "empty"],
    ids=("host", "device", "action", "unknown-tool", "empty"),
)
def test_should_refuse_unknown_or_incomplete_jobs_when_a_driver_plan_cannot_prove_all_phases(
    defect: str,
) -> None:
    # Given: the exact original driver command requests one host and one gfx1151 device.
    command = ("/compiler/clang++", "-xhip", "--offload-arch=gfx1151", "-M")
    host = _plan_row("/compiler/clang-23", "-cc1", "-Eonly", "input.cpp")
    device = _plan_row(
        "/compiler/clang-23",
        "-cc1",
        "-Eonly",
        "-fcuda-is-device",
        "-target-cpu",
        "gfx1151",
        "input.cpp",
    )
    # When: a phase disappears or an unrecognized execution/action is substituted.
    plan = "\n".join(row for name, row in (("host", host), ("device", device)) if name != defect)
    if defect == "action":
        plan = plan.replace("-Eonly", "-emit-obj")
    elif defect == "unknown-tool":
        plan += "\n" + _plan_row("/unknown/program", "input.cpp")
    elif defect == "empty":
        plan = ""
    # Then: no missing phase is interpreted as an empty set of consumed inputs.
    with pytest.raises(SourceInputError):
        frontend_dependency_commands(plan, command)


def test_should_refuse_host_only_bundle_when_empty_device_output_is_not_dependency_evidence(
    tmp_path: Path,
) -> None:
    # Given: actual Clang HIP -M uses offload markers and can leave the device block empty.
    payload = (
        "# __CLANG_OFFLOAD_BUNDLE____START__ hip-amdgcn-amd-amdhsa--gfx1151\n\n"
        "# __CLANG_OFFLOAD_BUNDLE____END__ hip-amdgcn-amd-amdhsa--gfx1151\n"
        "# __CLANG_OFFLOAD_BUNDLE____START__ host-x86_64-unknown-linux-gnu-\n"
        "kamerton-inputs: input.cpp host-only.hpp\n"
        "# __CLANG_OFFLOAD_BUNDLE____END__ host-x86_64-unknown-linux-gnu-\n"
    )
    # When: the strict dependency reader encounters this incomplete frontend denominator.
    # Then: it refuses rather than silently treating host includes as the full readset.
    with pytest.raises(SourceInputError):
        dependency_paths(payload, tmp_path)


@pytest.mark.parametrize(
    "alias_state", ["tracked", "untracked", "ignored"], ids=("tracked", "untracked", "ignored")
)
@pytest.mark.parametrize(
    "sibling_exists", [False, True], ids=["missing-native-spelling", "occupied-native-spelling"]
)
def test_should_refuse_lossy_compiler_paths_when_clang_normalizes_a_literal_backslash_header(
    native_repository: Path,
    alias_state: str,
    sibling_exists: bool,
) -> None:
    # Given: distinct literal and normalized names must never inherit each other's identity.
    root = native_repository
    header = root / "src/cpp/hip" / r"back\slash.hpp"
    header.write_text("inline constexpr int answer = 42;\n")
    normalized = header.parent / "back/slash.hpp"
    if sibling_exists:
        normalized.parent.mkdir()
        normalized.write_text("inline constexpr int answer = 99;\n")
        _git(root, "add", "-f", normalized.relative_to(root).as_posix())
    (root / _SOURCE).write_text("#include <back\\slash.hpp>\nint observed() { return answer; }\n")
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(
        project.read_text()
        + 'target_include_directories(control PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")\n'
    )
    if alias_state == "ignored":
        (root / ".gitignore").write_text("build/\n*.hpp\n")
    if alias_state == "tracked":
        _git(root, "--literal-pathspecs", "add", "-f", header.relative_to(root).as_posix())
    _git(root, "add", _SOURCE, "src/cpp/hip/CMakeLists.txt", ".gitignore")
    _git(root, "commit", "-m", "compiler-normalized dependency spelling")
    assert bool(
        _git(root, "--literal-pathspecs", "ls-files", "--", header.relative_to(root).as_posix())
    ) == (alias_state == "tracked")
    _configure(root)
    row = json.loads((root / _BUILD / "compile_commands.json").read_bytes())[0]
    # When: actual compiler bytes are retained with the exact command and compiler identity.
    discovery = discover_dependencies(command_arguments(row, ninja_escaped=True), root / _BUILD)
    evidence = {
        "arguments": list(discovery.command),
        "directory": str(root / _BUILD),
        "compiler_sha256": hashlib.sha256(Path(discovery.command[0]).read_bytes()).hexdigest(),
        "output": retain_text(discovery.jobs[0].output),
    }
    path = root / _BUILD / "backslash-compiler-evidence.json"
    path.write_text(json.dumps(evidence))
    output = retained_text(json.loads(path.read_bytes())["output"])
    assert output == discovery.jobs[0].output
    dependencies = dependency_paths(output, root / _BUILD)
    assert header not in dependencies and normalized in dependencies
    # Then: the composer refuses ambiguity even if the normalized sibling is a real tracked file.
    with pytest.raises(SourceInputError, match="aliases a literal backslash input"):
        _InputPaths(root, root / _BUILD, {}).project(dependencies)


def test_should_keep_unrelated_backslash_names_out_of_the_readset_when_they_are_not_ambiguous(
    native_repository: Path,
) -> None:
    # Given: a committed neighboring filename has no native-spelling collision with actual inputs.
    root = native_repository
    before = capture_source_binding(root, "cpp_hip")
    name = "src/cpp/hip/unused\\neighbor.hpp"
    (root / name).write_text("#error not a compiler dependency\n")
    _git(root, "--literal-pathspecs", "add", name)
    _git(root, "commit", "-m", "unrelated literal backslash neighbor")
    # When: actual compiler discovery checks spelling ambiguity without a source-folder union.
    write_native_metadata(root)
    after = capture_source_binding(root, "cpp_hip")
    # Then: an unrelated name neither becomes a dependency nor causes a broad refusal.
    assert name not in cast(list[str], after["source_input_paths"])
    assert after["source_tree"] == before["source_tree"]
