"""Actual native recipe, alias, dirty-build and compiler quoting controls."""

from __future__ import annotations

import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.runtime.source_binding import capture_source_binding
from kamerton_smoke.cpp_build_inputs import (
    command_arguments,
    ninja_inputs,
    project_path,
)
from kamerton_smoke.cpp_dependency_inputs import (
    clang_print_arguments,
    dependency_paths,
)
from kamerton_smoke.cpp_module_inputs import _Recipe, _run_maps, _scan
from kamerton_smoke.cpp_source_inputs import (
    _configured_linker_identity,
    _make_escape,
    _verify_compilers,
    receipt_paths,
)
from kamerton_smoke.source_inputs import SourceInputError
from native_graph_qualification_records import verify_record_producer
from native_graph_qualification_transport import (
    GraphCapture,
    ProducerBinding,
    authenticate_producer,
)
from sources.test_source_input_tree import _git

from compiler_inputs.cpp_compiler_fixture import (
    BUILD,
    HEADER,
    SOURCE,
    configure_environment,
    configure_native,
    receipt,
    write_native_metadata,
)
from compiler_inputs.test_cpp_consumed_inputs import native_repository, source_repository

__all__ = ["native_repository", "source_repository"]


def test_should_record_configured_linker_identity_when_cmake_names_its_executable(
    tmp_path: Path,
) -> None:
    # Given: the explicit CMake cache entry and bytes of its configured linker executable.
    linker = tmp_path / "ld.lld"
    linker.write_bytes(b"configured-linker")
    recipe: dict[str, object] = {
        "cache": {"CMAKE_LINKER": {"type": "FILEPATH", "value": str(linker)}}
    }
    # When: the native receipt records the configured executable identity.
    identity = _configured_linker_identity(recipe)
    # Then: the absolute executable and exact bytes are retained, without PATH discovery.
    assert identity == {
        "path": str(linker),
        "identity": {
            "byte_count": len(b"configured-linker"),
            "sha256": hashlib.sha256(b"configured-linker").hexdigest(),
        },
    }


def test_should_reject_recorded_linker_when_executable_identity_changes(
    tmp_path: Path,
) -> None:
    # Given: a closed build record with independently retained CMake, build-tool and linker bytes.
    build = tmp_path / "build"
    build.mkdir()
    cmake = tmp_path / "cmake"
    build_tool = tmp_path / "ninja"
    linker = tmp_path / "ld.lld"
    for path, payload in ((cmake, b"cmake-v1"), (build_tool, b"ninja-v1"), (linker, b"linker-v1")):
        path.write_bytes(payload)
    cache = build / "CMakeCache.txt"
    cache.write_bytes(b"CMAKE_LINKER:FILEPATH=" + str(linker).encode() + b"\n")

    def identity(path: Path) -> JsonObject:
        payload = path.read_bytes()
        return {"byte_count": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

    receipt: dict[str, object] = {
        "build_recipe": {
            "build": str(build),
            "cmake": {"path": str(cmake), "identity": identity(cmake)},
        },
        "build_tool": {"path": str(build_tool), "identity": identity(build_tool)},
        "linker": {"path": str(linker), "identity": identity(linker)},
        "cmake_cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
        "translation_units": [],
    }
    # When: original tool identities match, then the linker executable changes in place.
    _verify_compilers(receipt)
    linker.write_bytes(b"linker-v2")
    # Then: replay refuses the stale linker receipt.
    with pytest.raises(SourceInputError, match="linker changed"):
        _verify_compilers(receipt)


@pytest.mark.parametrize(
    "inherited", [False, True], ids=["different-argv", "inherited-cache-flags"]
)
def test_should_refuse_an_unregistered_compiler_recipe_when_a_native_build_changes_flags(
    native_repository: Path,
    inherited: bool,
) -> None:
    # Given: the actual configure recipe was registered without injected compiler flags.
    root = native_repository
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    command = registry["components"][0]["gates"]["build"][0]
    environment = configure_environment()
    # When: flags change either on this invocation or in its inherited CMake cache.
    subprocess.run(
        [*command, "-DCMAKE_CXX_FLAGS=-DUNREGISTERED=1"],
        cwd=root,
        env=environment,
        check=True,
        capture_output=True,
    )
    if inherited:
        subprocess.run(
            [word for word in command if word != "--fresh"],
            cwd=root,
            env=environment,
            check=True,
            capture_output=True,
        )
    write_native_metadata(root)
    # Then: neither raw command matching nor a coherent smaller tree is sufficient.
    with pytest.raises(BenchmarkError) as caught:
        capture_source_binding(root, "cpp_hip")
    assert isinstance(caught.value.__cause__, SourceInputError)
    expected = "fresh registered configuration" if inherited else "exact registered recipe"
    assert expected in str(caught.value.__cause__)


def test_should_refuse_a_forged_compile_database_when_registered_ninja_commands_are_unchanged(
    native_repository: Path,
) -> None:
    # Given: real registered configure evidence and the compiler's generated database.
    root = native_repository
    path = root / BUILD / "compile_commands.json"
    rows = json.loads(path.read_bytes())
    # When: only the caller-editable database claims an additional macro.
    rows[0]["arguments"] = [*command_arguments(rows[0], ninja_escaped=True), "-DUNREGISTERED=1"]
    rows[0].pop("command", None)
    path.write_text(json.dumps(rows))
    # Then: discovery compares with actual configured Ninja recipes, not its own new hash.
    with pytest.raises(SourceInputError, match="differs from configured Ninja compiler recipes"):
        write_native_metadata(root)


def test_should_accept_argument_vectors_when_the_original_compile_database_uses_arguments(
    native_repository: Path,
) -> None:
    # Given: real CMake commands whose argument vector is recorded without shell syntax.
    root = native_repository
    path = root / BUILD / "compile_commands.json"
    rows = json.loads(path.read_bytes())
    # When: the exact unchanged compiler argv is represented using the standard arguments field.
    for row in rows:
        row["arguments"] = command_arguments(row, ninja_escaped=True)
        row.pop("command", None)
    path.write_text(json.dumps(rows))
    write_native_metadata(root)
    # Then: representation changes do not change the real registered compiler input set.
    binding = capture_source_binding(root, "cpp_hip")
    assert HEADER in cast(list[str], binding["source_input_paths"])


def test_should_leave_dirty_builds_unbound_when_actual_native_discovery_reads_uncommitted_inputs(
    native_repository: Path,
) -> None:
    # Given: a development edit, not stale clean metadata.
    root = native_repository
    (root / HEADER).write_text("inline constexpr int answer = 43;\n")
    # When: the actual compiler discovers and records this dirty development build.
    write_native_metadata(root)
    # Then: the build can exist but its receipt cannot claim committed benchmark source.
    assert receipt(root)["source_tree"] == ""
    with pytest.raises(BenchmarkError) as caught:
        capture_source_binding(root, "cpp_hip")
    assert "unbound" in str(caught.value.__cause__)


def test_should_query_the_configured_build_tool_when_path_does_not_contain_ninja(
    native_repository: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: CMake selected an absolute native build tool during real configuration.
    root = native_repository
    monkeypatch.setenv("PATH", "/nonexistent-native-build-tool-path")
    # When: dependency discovery queries generated rules without a PATH ninja fallback.
    rules = ninja_inputs(root / BUILD, "rules")
    # Then: it uses exactly the configured build tool rather than ambient tool lookup.
    assert "CXX_COMPILER__control" in rules


@pytest.mark.parametrize(
    "alias", ["directory", "file"], ids=["aliased-parent", "symlink-into-project"]
)
def test_should_refuse_an_aliased_project_header_when_real_dependency_output_would_omit_it(
    native_repository: Path,
    tmp_path: Path,
    alias: str,
) -> None:
    # Given: an outside spelling resolves to an actual source-owned required header.
    root = native_repository
    path = tmp_path / "aliased-input"
    path.symlink_to(
        root / ("src/cpp/hip" if alias == "directory" else HEADER),
        target_is_directory=alias == "directory",
    )
    selected = path / "dependency.hpp" if alias == "directory" else path
    (root / SOURCE).write_text(
        f"#include {json.dumps(str(selected))}\nint observed() {{ return answer; }}\n"
    )
    _git(root, "add", SOURCE)
    _git(root, "commit", "-m", "actual aliased required header")
    # When: the real dependency-only compiler reads that outside alias spelling.
    # Then: discovery refuses rather than classifying a project input as external and dropping it.
    with pytest.raises(SourceInputError, match="symlink or alias"):
        write_native_metadata(root)


def test_should_canonicalize_entry_roots_when_only_the_callers_repository_spelling_is_aliased(
    native_repository: Path,
    tmp_path: Path,
) -> None:
    # Given: real native output uses canonical paths, but the API caller has an aliased root.
    root = native_repository
    alias = tmp_path / "root-alias"
    alias.symlink_to(root, target_is_directory=True)
    # When: canonical roots classify an actual canonical source dependency.
    observed = project_path(alias, alias / BUILD, root / HEADER)
    # Then: the input is retained, not omitted merely because the API root was unresolved.
    assert observed == HEADER


@pytest.mark.parametrize(
    "name",
    ["with space.hpp", "$money.hpp", "#header.hpp", 'say"yes.hpp'],
    ids=("space", "dollar", "hash", "quote"),
)
def test_should_retain_escaped_header_names_when_a_real_compiler_emits_make_dependencies(
    native_repository: Path,
    name: str,
) -> None:
    # Given: a real source-owned header whose filename is not POSIX shell grammar.
    root = native_repository
    header = root / "src/cpp/hip" / name
    header.write_text("inline constexpr int answer = 42;\n")
    (root / SOURCE).write_text(f"#include <{name}>\nint observed() {{ return answer; }}\n")
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(
        project.read_text()
        + 'target_include_directories(control PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")\n'
    )
    _git(root, "add", ".")
    _git(root, "commit", "-m", "actual escaped dependency filename")
    # When: the native compiler, not a handwritten depfile fixture, supplies its read-set.
    configure_native(root)
    write_native_metadata(root)
    # Then: the common Make decoder keeps every exact filename and the source is bound.
    binding = capture_source_binding(root, "cpp_hip")
    assert header.relative_to(root).as_posix() in cast(list[str], binding["source_input_paths"])


@pytest.mark.parametrize(
    "literal", ["$19", "$$19", r"\$19"], ids=("dollar", "double-dollar", "escaped-dollar")
)
def test_should_decode_only_cmake_ninja_dollars_when_other_argument_encodings_are_already_literal(
    literal: str,
) -> None:
    # Given: the three actual producer encodings carry the same compiler argument.
    argument = "-DPRICE=" + literal
    native = '"' + argument.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$") + '"'
    cmake = native.replace("$", "$$")
    # When: only CMake's Ninja-generator command field receives its extra dollar decoding.
    observed = command_arguments({"command": cmake}, ninja_escaped=True)
    # Then: neither literal argument vectors nor expanded native compdb are decoded a second time.
    assert observed == [argument]
    assert command_arguments({"command": native}) == [argument]
    assert command_arguments({"arguments": [argument]}, ninja_escaped=True) == [argument]


@pytest.mark.parametrize(
    "argument",
    ["-DPRICE=$19", r"-DVALUE=a\b", '-DQUOTED="yes"', "path with space", ""],
    ids=("dollar", "backslash", "quotes", "space", "empty"),
)
def test_should_decode_clang_print_arg_when_special_characters_are_escaped_by_the_driver(
    argument: str,
) -> None:
    # Given: LLVM printArg escapes exactly double quote, backslash and dollar sign.
    printed = '"' + "".join("\\" + value if value in '"\\$' else value for value in argument) + '"'
    # When: the driver plan is decoded without applying unrelated shell quoting rules.
    observed = clang_print_arguments(printed)
    # Then: the executed cc1 argument is byte-for-byte the driver's original argument.
    assert observed == [argument]


@pytest.mark.parametrize(
    "name",
    [
        r"back\slash.hpp",
        "$money.hpp",
        "with space.hpp",
        r"slash\ space.hpp",
        "#hash:colon.hpp",
        'say"yes.hpp',
    ],
    ids=("backslash", "dollar", "space", "backslash-space", "hash-colon", "quote"),
)
def test_should_roundtrip_invalidation_paths_when_the_composer_writes_make_dependencies(
    tmp_path: Path,
    name: str,
) -> None:
    # Given: the source compiler has already established an exact dependency filename.
    path = tmp_path / name
    # When: the C++ custom target writes its own invalidation depfile for that filename.
    document = _make_escape(tmp_path / "target.stamp") + ": " + _make_escape(path) + "\n"
    # Then: the shared compiler-Make decoder sees exactly the original file, not shell words.
    assert dependency_paths(document, tmp_path, str(tmp_path / "target.stamp")) == (path,)


@pytest.mark.parametrize("engine", ["cpp_hip", "cpp_kokkos"], ids=("hip", "kokkos"))
def test_should_authenticate_executable_and_role_records_when_native_producers_report_a_receipt(
    engine: str,
) -> None:
    # Given: explicit synthetic custody data shaped like the two-artifact native producer.
    binding = ProducerBinding("a" * 40, "b" * 40, "c" * 64)
    producer: JsonObject = {
        "implementation": {"engine_id": engine},
        "source": {"commit": binding.commit, "tree": binding.tree},
        "build_artifacts": {
            "files": [
                {"path": "/build/compiler-source-inputs.json", "sha256": "d" * 64},
                {"path": "/build/engine", "sha256": binding.executable_sha256},
            ]
        },
    }
    # When: the same custody helper is used for capture and role publication.
    authenticate_producer(producer, binding, engine)
    verify_record_producer(
        GraphCapture({"producer": producer}, ({}, {}), "e" * 64), binding, engine
    )
    duplicate = deepcopy(producer)
    artifacts = cast(dict[str, object], duplicate["build_artifacts"])
    cast(list[object], artifacts["files"]).append(
        {"path": "/build/duplicate", "sha256": binding.executable_sha256}
    )
    # Then: an additional receipt is allowed, but ambiguous executable identities still refuse.
    with pytest.raises(ValueError, match="producer executable identity differs"):
        authenticate_producer(duplicate, binding, engine)


@pytest.mark.parametrize(
    "defect", ["command", "superset", "output"], ids=("command", "superset", "output")
)
def test_should_reject_changed_dependency_evidence_when_replay_derives_it_from_original_outputs(
    native_repository: Path,
    defect: str,
) -> None:
    # Given: actual compiler output and the original generated command database are retained.
    changed = receipt(native_repository)
    unit = cast(list[dict[str, object]], changed["translation_units"])[0]
    # When: command flags, the declared input census or retained raw output is altered.
    if defect == "command":
        cast(list[str], unit["dependency_command"]).append("-DUNRECORDED=1")
    elif defect == "superset":
        cast(list[str], unit["paths"]).append("src/cpp/hip/unused.hpp")
    else:
        cast(dict[str, object], unit["dependency_output"])["sha256"] = "0" * 64
    # Then: coherent-looking path supersets and new command meanings cannot pass replay checks.
    expected = {
        "command": "compiler derivation",
        "superset": "original dependency output",
        "output": "digest differs",
    }
    with pytest.raises(SourceInputError, match=expected[defect]):
        receipt_paths(changed)


def test_should_run_both_map_edges_when_two_generated_outputs_share_one_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two explicit synthetic map recipes share a folder, not an output identity.
    declaration = tmp_path / "target.json"
    declaration.write_text(
        json.dumps({"linked-target-dirs": [], "forward-modules-from-target-dirs": []})
    )
    records: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        "kamerton_smoke.cpp_module_inputs._run",
        lambda arguments, _directory: records.append(tuple(arguments)),
    )
    recipes = [
        _Recipe(
            tmp_path,
            tmp_path / "input.cpp",
            output,
            ("/cmake", "--tdi=" + str(declaration), "--dd=" + output),
            "unused",
        )
        for output in ("first.dd", "second.dd")
    ]
    # When: dependency ordering keys edges by their actual full output path.
    _run_maps(recipes)
    # Then: neither edge silently replaces its sibling merely because parents are equal.
    assert records == [row.arguments for row in recipes]


@pytest.mark.parametrize(
    "fails", [False, True], ids=["atomic-publication", "failed-scan-keeps-old-bytes"]
)
def test_should_publish_scan_outputs_atomically_when_only_a_complete_scan_can_replace_old_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    # Given: previous complete Ninja-owned ddi/depfile outputs and an emitted scan recipe.
    target, dependency = tmp_path / "input.o.ddi", tmp_path / "input.o.ddi.d"
    target.write_bytes(b"old-ddi")
    dependency.write_bytes(b"old-dependencies")
    arguments = (
        "/scanner",
        "--",
        "/compiler",
        "-MF",
        str(dependency),
        "-MT",
        str(target),
        "-o",
        "input.o",
        "-c",
        "input.cpp",
        ">",
        "input.o.ddi.tmp",
        "&&",
        "mv",
        "input.o.ddi.tmp",
        "input.o.ddi",
    )
    row = _Recipe(tmp_path, tmp_path / "input.cpp", "input.o.ddi", arguments, "recorded")

    def emitted_scan(command: tuple[str, ...], _directory: Path) -> bytes:
        staged = Path(command[command.index("-MF") + 1])
        assert staged != dependency
        staged.write_bytes(b"complete-dependencies")
        if fails:
            raise SourceInputError("explicit synthetic scanner failure")
        return b"complete-ddi"

    monkeypatch.setattr("kamerton_smoke.cpp_module_inputs._run", emitted_scan)
    # When: scanner output either completes or fails before publication.
    if fails:
        with pytest.raises(SourceInputError, match="explicit synthetic scanner failure"):
            _scan(row)
    else:
        _scan(row)
    # Then: a failed scan never exposes partially rewritten Ninja-owned data.
    assert target.read_bytes() == (b"old-ddi" if fails else b"complete-ddi")
    assert dependency.read_bytes() == (b"old-dependencies" if fails else b"complete-dependencies")
