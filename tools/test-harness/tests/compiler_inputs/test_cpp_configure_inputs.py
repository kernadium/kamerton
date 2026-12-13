"""Actual CMake lifecycle custody, canonical roots and publication controls."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import cast

import pytest
from benchmark_source_support import _git_executable
from kamerton_benchmark.runtime.source_binding import capture_source_binding
from kamerton_smoke.cpp_build_inputs import atomic_bytes, ninja_inputs, retain_text, retained_text
from kamerton_smoke.cpp_configure_inputs import (
    CACHE_INPUTS,
    CONFIGURE_INPUTS,
    _cache_inputs,
    configure_file_evidence,
    configure_file_paths,
    verify_registered_recipe,
)
from kamerton_smoke.cpp_module_inputs import verify_module_command
from kamerton_smoke.cpp_source_inputs import receipt_paths
from kamerton_smoke.source_inputs import SourceInputError, verified_input_tree
from sources.test_source_input_tree import _git

from compiler_inputs.cpp_compiler_fixture import (
    BUILD,
    HEADER,
    configure_environment,
    receipt,
    write_native_metadata,
)
from compiler_inputs.test_cpp_consumed_inputs import native_repository, source_repository

__all__ = ["native_repository", "source_repository"]


def _configuration(root: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads((root / BUILD / CONFIGURE_INPUTS).read_bytes()))


def _registry(root: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads((root / "spec/quality-gates.json").read_bytes()))


def _command(root: Path) -> list[str]:
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    return cast(list[str], registry["components"][0]["gates"]["build"][0])


def _run(
    arguments: list[str], directory: Path, *, environment: dict[str, str] | None = None
) -> None:
    subprocess.run(
        arguments,
        cwd=directory,
        env=configure_environment(environment),
        check=True,
        capture_output=True,
    )


def test_should_keep_code_affecting_cache_when_only_generated_editor_progress_metadata_is_ignored(
    tmp_path: Path,
) -> None:
    # Given: explicit generated metadata beside even INTERNAL code-affecting cache entries.
    rows = {
        "CMAKE_EDIT_COMMAND": ("INTERNAL", "/observed/cache-editor"),
        "CMAKE_NUMBER_OF_MAKEFILES": ("INTERNAL", "7"),
        "BUILD_TESTING": ("BOOL", "OFF"),
        "CMAKE_CXX_COMPILER_LAUNCHER": ("INTERNAL", "/unregistered/launcher"),
        "CMAKE_EXE_LINKER_FLAGS": ("STRING", "-flto"),
    }
    (tmp_path / CACHE_INPUTS).write_text(
        "\n".join(
            ":".join(word.encode().hex() for word in (name, *row)) for name, row in rows.items()
        )
    )
    # When: the exact production snapshot decoder applies its bounded metadata exclusions.
    observed = _cache_inputs(tmp_path)
    # Then: compiler/linker/testing inputs stay complete; no generic INTERNAL exemption exists.
    assert observed == {
        name: {"type": row[0], "value": row[1]}
        for name, row in rows.items()
        if name not in {"CMAKE_EDIT_COMMAND", "CMAKE_NUMBER_OF_MAKEFILES"}
    }


@pytest.mark.parametrize(
    "without_receipt", [False, True], ids=["registered-origin", "without-receipt"]
)
def test_should_preserve_ordinary_builds_when_ninja_regenerates_with_joined_roots(
    native_repository: Path, without_receipt: bool
) -> None:
    # Given: a real generated Ninja build, optionally lacking its configure receipt.
    root = native_repository
    original = _configuration(root)
    if without_receipt:
        (root / BUILD / CONFIGURE_INPUTS).unlink()
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(project.read_text() + "\n# force actual Ninja CMake regeneration\n")
    # When: Ninja executes its own joined -S/-B regeneration command, not a guessed command.
    _run(["cmake", "--build", str(BUILD), "--target", "build.ninja"], root)
    current = _configuration(root)
    configuration = cast(dict[str, object], current["configuration"])
    assert "--regenerate-during-build" in cast(list[str], configuration["argv"])
    assert any(word.startswith("-S/") for word in cast(list[str], configuration["argv"]))
    # Then: builds without a receipt remain usable but cannot invent an authenticated origin.
    if without_receipt:
        assert "--fresh" not in cast(list[str], current["argv"])
        with pytest.raises(SourceInputError, match="invocation directory differs"):
            verify_registered_recipe(current, _registry(root), "cpp_hip")
    else:
        assert current["argv"] == original["argv"]
        assert current["origin_cache"] == original["origin_cache"]
        verify_registered_recipe(current, _registry(root), "cpp_hip")


@pytest.mark.parametrize(
    "workflow", ["preset", "in-build-directory"], ids=("preset", "in-build-directory")
)
def test_should_support_documented_configuration_when_it_is_not_benchmark_proof(
    native_repository: Path, workflow: str
) -> None:
    # Given: an existing ordinary build using either documented CMake entry point.
    root = native_repository
    if workflow == "preset":
        (root / "src/cpp/hip/CMakePresets.json").write_text(
            json.dumps(
                {
                    "version": 6,
                    "configurePresets": [
                        {"name": "ordinary", "generator": "Ninja", "binaryDir": str(root / BUILD)}
                    ],
                }
            )
        )
        arguments = ["cmake", "--preset", "ordinary"]
        directory = root / "src/cpp/hip"
    else:
        arguments, directory = ["cmake", "."], root / BUILD
    # When: actual configure executes without separate -S/-B arguments.
    _run(arguments, directory)
    # Then: configuration succeeds, but neither workflow impersonates the registered fresh gate.
    assert _configuration(root)["argv"] == arguments
    with pytest.raises(SourceInputError, match=r"fresh registered configuration|directory differs"):
        verify_registered_recipe(_configuration(root), _registry(root), "cpp_hip")


@pytest.mark.parametrize(
    "option",
    ["BUILD_TESTING", "CMAKE_CXX_COMPILER_LAUNCHER", "CMAKE_EXE_LINKER_FLAGS"],
    ids=("testing", "compiler-launcher", "linker-flags"),
)
def test_should_refuse_inherited_relevant_cache_when_regeneration_preserves_registered_origin(
    native_repository: Path, option: str
) -> None:
    # Given: full actual fresh cache evidence, not just the four compiler flag strings.
    root = native_repository
    path = root / BUILD / "CMakeCache.txt"
    # When: an inherited code/build-affecting cache entry changes before ordinary regeneration.
    path.write_text(path.read_text() + f"\n{option}:STRING=UNREGISTERED\n")
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(project.read_text() + "\n# inherited cache update\n")
    _run(["cmake", "--build", str(BUILD), "--target", "build.ninja"], root)
    # Then: the build remains usable but a preserved command alone is not benchmark evidence.
    with pytest.raises(SourceInputError, match="relevant CMake cache changed"):
        verify_registered_recipe(_configuration(root), _registry(root), "cpp_hip")


def test_should_bind_original_environment_when_regeneration_ignores_new_initial_flags(
    native_repository: Path,
) -> None:
    # Given: a fresh origin with no environment-injected compiler flags.
    root = native_repository
    original = _configuration(root)
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(project.read_text() + "\n# environment-only regeneration\n")
    # When: a changed CXXFLAGS affects _INIT but not CMake's already cached actual flags.
    environment = {**os.environ, "CXXFLAGS": "-DIGNORED_NEW_INITIAL_FLAG=1"}
    _run(["cmake", "--build", str(BUILD), "--target", "build.ninja"], root, environment=environment)
    current = _configuration(root)
    # Then: origin flags/environment and the actual unchanged cache remain authoritative.
    assert current["environment"] == original["environment"]
    assert current["flags"] == original["flags"]
    verify_registered_recipe(current, _registry(root), "cpp_hip")


def test_should_capture_canonical_inputs_when_configuration_uses_an_aliased_parent(
    native_repository: Path, tmp_path: Path
) -> None:
    # Given: an actual configure through a repository-parent alias, not edited receipt strings.
    root = native_repository
    alias = tmp_path / "checkout-alias"
    alias.symlink_to(root, target_is_directory=True)
    arguments = _command(root)
    arguments[arguments.index("-S") + 1] = str(alias / "src/cpp/hip")
    arguments[arguments.index("-B") + 1] = str(alias / BUILD)
    # When: both CMake and the compiler emit their actual aliased source spellings.
    _run(arguments, root)
    write_native_metadata(root)
    binding = capture_source_binding(root, "cpp_hip")
    # Then: only observed root aliases normalize, while original raw compiler evidence is retained.
    assert HEADER in cast(list[str], binding["source_input_paths"])
    assert _configuration(root)["aliases"]
    assert str(alias) in cast(str, receipt(root)["compile_commands"])


def test_should_authenticate_cmake_binary_when_configuration_is_observed(
    native_repository: Path,
) -> None:
    # Given: actual /proc executable custody rather than normalized argv[0].
    root = native_repository
    configuration = _configuration(root)
    tool = cast(dict[str, object], configuration["cmake"])
    payload = Path(cast(str, tool["path"])).read_bytes()
    assert tool["identity"] == {
        "byte_count": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    # API spelling may traverse a system-directory alias; canonical identity/bytes cannot differ.
    evidence = cast(dict[str, object], receipt(root)["configure_files"])
    api_tool = cast(dict[str, object], evidence["cmake"])
    spelling = Path(cast(str, api_tool["spelling"]))
    assert spelling.resolve(strict=True) == Path(cast(str, tool["path"]))
    assert spelling.read_bytes() == payload
    assert {name: api_tool[name] for name in ("path", "identity")} == tool
    # When: the current executable identity differs from the preserved origin.
    current = cast(dict[str, object], configuration["configuration"])
    current["cmake"] = {**tool, "path": "/different/cmake"}
    # Then: no normalized command comparison can conceal a different executable.
    with pytest.raises(SourceInputError, match="executable changed"):
        verify_registered_recipe(configuration, _registry(root), "cpp_hip")


def test_should_refuse_a_stale_reply_when_identical_configure_commands_have_equal_cache_values(
    native_repository: Path,
) -> None:
    # Given: completed raw interpreter evidence from one actual fresh configure invocation.
    root = native_repository
    original = _configuration(root)
    old_evidence = receipt(root)["configure_files"]
    additional = root / "src/cpp/hip/new-interpreter-input.cmake"
    additional.write_text("# no cache or compiler-flag change\n")
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(project.read_text() + '\ninclude("new-interpreter-input.cmake")\n')
    # When: a second real invocation has identical argv/cache but reads another interpreter input.
    _run(_command(root), root)
    current = _configuration(root)
    assert current["argv"] == original["argv"]
    assert current["cache"] == original["cache"]
    assert current["process"] != original["process"]
    # Then: OS-observed invocation custody rejects the old reply, not a timestamp heuristic.
    with pytest.raises(SourceInputError, match="reply is stale"):
        configure_file_paths(old_evidence, current)
    assert additional in configure_file_paths(configure_file_evidence(root / BUILD), current)


@pytest.mark.parametrize(
    "defect",
    ["tool", "source-root", "marker", "omitted-configure-file"],
    ids=("tool", "source-root", "marker", "omitted-configure-file"),
)
def test_should_refuse_unassociated_cmake_reply_when_original_interpreter_evidence_is_replayed(
    native_repository: Path, defect: str
) -> None:
    # Given: raw completed CMake replies from an actual configure and dependency discovery.
    observed = receipt(native_repository)
    evidence = cast(dict[str, object], observed["configure_files"])
    # When: retained evidence is self-consistently re-encoded but no longer matches its custody.
    if defect == "tool":
        index = json.loads(retained_text(evidence["index"]))
        index["cmake"]["paths"]["cmake"] = "/different/cmake"
        evidence["index"] = retain_text(json.dumps(index))
        message = "executable or generator differs"
    elif defect in {"source-root", "marker"}:
        inputs = json.loads(retained_text(evidence["inputs"]))
        if defect == "source-root":
            inputs["paths"]["source"] = "/different/source"
            message = "reply roots differ"
        else:
            inputs["inputs"] = [
                row for row in inputs["inputs"] if "compiler-configure-" not in row["path"]
            ]
            message = "reply is stale"
        evidence["inputs"] = retain_text(json.dumps(inputs))
    else:
        paths = cast(list[str], observed["configure_inputs"])
        paths.remove("src/cpp/hip/CMakeLists.txt")
        cast(dict[str, object], observed["files"]).pop("src/cpp/hip/CMakeLists.txt")
        message = "omit an original CMake interpreter file"
    # Then: hashes/census alone cannot replace the exact current tool/root/marker/readset join.
    with pytest.raises(SourceInputError, match=message):
        receipt_paths(observed)


def test_should_follow_process_umask_when_atomic_metadata_is_published(tmp_path: Path) -> None:
    # Given: ordinary creation observes the caller's umask and any inherited directory ACL.
    ordinary = tmp_path / "ordinary.json"
    with ordinary.open("xb") as stream:
        stream.write(b"ordinary\n")
    # When: one complete metadata file is atomically published.
    target = tmp_path / "shared-metadata.json"
    atomic_bytes(target, b"complete\n")
    # Then: publication has ordinary file permissions, not NamedTemporaryFile's forced 0600.
    assert target.stat().st_mode & 0o777 == ordinary.stat().st_mode & 0o777


def test_should_retain_literal_cmake_input_names_when_ninja_omits_empty_phony_edges(
    native_repository: Path,
) -> None:
    # Given: a real Ninja input with whitespace and a shell metacharacter.
    root = native_repository
    source = root / "src/cpp/hip/configured input'$file.cmake"
    source.write_text("# configured literal filename\n")
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(project.read_text() + f'\ninclude("{source}")\n')
    _run(_command(root), root)
    # When: even a raw NUL-delimited Ninja query omits empty phony interpreter-file edges.
    output = ninja_inputs(root / BUILD, "inputs", "-E", "-0", "build.ninja")
    (root / BUILD / "empty-ninja-configure-inputs.txt").write_text(output)
    assert output == ""
    write_native_metadata(root)
    observed = receipt(root)
    # Then: the raw completed CMake API reply retains the exact literal dependency name.
    assert source in configure_file_paths(observed["configure_files"], _configuration(root))
    assert source.relative_to(root).as_posix() in cast(list[str], observed["configure_inputs"])


# The C++ producer's Git HEAD/index configure dependencies (producer_metadata.cmake), resolved by
# the same Git query; a standard clone answers with .git/HEAD and .git/index inside the repository.
_GIT_IDENTITY_DEPENDENCIES = """
foreach(name HEAD index)
    execute_process(COMMAND "{git}" rev-parse --git-path "${{name}}"
        WORKING_DIRECTORY "{root}" OUTPUT_VARIABLE identity_path
        OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    cmake_path(ABSOLUTE_PATH identity_path BASE_DIRECTORY "{root}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${{identity_path}}")
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "{root}/{sibling}")
"""


@pytest.mark.parametrize(
    "sibling",
    [
        pytest.param(".gitignore", id="tracked-git-named-input"),
        pytest.param(".git-identity.cmake", id="untracked-git-named-input"),
    ],
)
def test_should_exclude_only_the_git_directory_when_a_standard_clone_configures_its_identity(
    native_repository: Path, sibling: str
) -> None:
    # Given: a standard clone whose configure step depends on its Git HEAD and index, as the
    # producer's does, and on one input whose name merely begins with ".git".
    root = native_repository
    project = root / "src/cpp/hip/CMakeLists.txt"
    dependencies = _GIT_IDENTITY_DEPENDENCIES.format(
        git=_git_executable(), root=root, sibling=sibling
    )
    project.write_text(project.read_text() + dependencies)
    tracked = (root / sibling).exists()
    if not tracked:
        (root / sibling).write_text("# untracked configure input\n")
    _git(root, "add", project.relative_to(root).as_posix())
    _git(root, "commit", "-m", "standard-clone Git identity configure dependencies")
    _run(_command(root), root)
    # When: the build records the inputs it consumed.
    write_native_metadata(root)
    observed = receipt(root)
    # Then: CMake keeps the in-repository Git files as configure dependencies, but the Git
    # directory is never a consumed input; the ".git"-named input still is, so an untracked one
    # leaves the build unbound while a tracked one binds the committed tree.
    interpreted = configure_file_paths(observed["configure_files"], _configuration(root))
    assert {root / ".git/HEAD", root / ".git/index"} <= set(interpreted)
    consumed = receipt_paths(observed)
    assert sibling in consumed
    assert [path for path in consumed if path.startswith(".git/")] == []
    if tracked:
        assert observed["source_tree"] == verified_input_tree(root, consumed).tree
        assert capture_source_binding(root, "cpp_hip")["source_tree"] == observed["source_tree"]
    else:
        assert observed["source_tree"] == ""
        with pytest.raises(SourceInputError, match=f"untracked, ignored or unsupported: {sibling}"):
            verified_input_tree(root, consumed)


@pytest.mark.parametrize(
    "staged",
    ["input.d.compiler-inputs", "different.d.compiler-inputs"],
    ids=("authenticated-staging", "different-staging"),
)
def test_should_authenticate_scan_depfile_staging_when_replaying_the_emitted_recipe(
    tmp_path: Path, staged: str
) -> None:
    # Given: an actual recipe shape with its original dependency output and atomic ddi publication.
    recipe = "/scanner -MF input.d -MT input.ddi > input.ddi.tmp && mv input.ddi.tmp input.ddi"
    command = ["/scanner", "-MF", str(tmp_path / staged), "-MT", "input.ddi"]
    # When: the retained scanner command is checked against its original recipe.
    # Then: only the uniquely derived staging destination is accepted.
    if staged == "input.d.compiler-inputs":
        verify_module_command(recipe, command, tmp_path, {})
    else:
        with pytest.raises(SourceInputError, match="authenticated staging path"):
            verify_module_command(recipe, command, tmp_path, {})
