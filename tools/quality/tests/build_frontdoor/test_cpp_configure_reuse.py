"""A C++ build tree is configured fresh only when an input of the configure step changed."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest
from kamerton_build import configure_reuse, native_rows
from kamerton_smoke import cpp_configure_inputs

ARGV = [
    "cmake",
    "--fresh",
    "-S",
    "src/cpp/hip",
    "-B",
    "build/cpp-hip/gate",
    "-G",
    "Ninja",
    "-DCMAKE_BUILD_TYPE=Release",
]
BUILD = "build/cpp-hip/gate"


def _hex(text: str) -> str:
    return text.encode().hex()


class Tree:
    """A repository folder with a configured build tree and the compiler outside it."""

    def __init__(self, base: Path) -> None:
        self.root = base / "repo"
        self.outside = base / "sdk"
        self.env = {"ROCM_PATH": str(self.outside), "PATH": str(self.outside / "bin")}
        for folder in (self.root / "src/cpp/hip", self.root / "src/cpp/configuration/cmake"):
            folder.mkdir(parents=True)
        (self.root / "src/cpp/hip/CMakeLists.txt").write_text("project(x)\n")
        (self.root / "src/cpp/hip/CMakePresets.json").write_text("{}\n")
        (self.root / "src/cpp/hip/main.cpp").write_text("int main() {}\n")
        (self.root / "src/cpp/configuration/cmake/rocm_toolchain.cmake").write_text("# tool\n")
        (self.outside / "bin").mkdir(parents=True)
        (self.outside / "lib/llvm/bin").mkdir(parents=True)
        (self.outside / ".info").mkdir()
        (self.outside / ".info/version").write_text("7.2.0\n")
        self.compiler = self.outside / "lib/llvm/bin/clang++"
        self.compiler.write_bytes(b"compiler one")
        (self.outside / "bin/cmake").write_bytes(b"cmake one")
        (self.outside / "bin/cmake").chmod(0o755)
        (self.outside / "bin/ar").write_bytes(b"archiver one")
        (self.outside / "kokkos").mkdir()
        (self.outside / "kokkos/KokkosConfig.cmake").write_text("# kokkos\n")
        self.build = self.root / BUILD
        self.build.mkdir(parents=True)
        self.write_cache(self.compiler)
        for name in ("CMakeCache.txt", "build.ninja", "compiler-configure-inputs.json"):
            (self.build / name).write_text("x")

    def write_cache(self, compiler: Path) -> None:
        rows = [
            ("CMAKE_CXX_COMPILER", "FILEPATH", str(compiler)),
            ("Kokkos_DIR", "PATH", str(self.outside / "kokkos")),
            ("CMAKE_AR", "FILEPATH", str(self.outside / "bin/ar")),
            ("CMAKE_BUILD_TYPE", "STRING", "Release"),
        ]
        text = "".join(f"{_hex(name)}:{_hex(kind)}:{_hex(value)}\n" for name, kind, value in rows)
        (self.build / "compiler-cache-inputs.txt").write_text(text)

    def recorded(self, argv: list[str] | None = None) -> None:
        configure_reuse.record_fresh_configure(self.root, argv or ARGV, self.env)

    def refusal(
        self, argv: list[str] | None = None, env: dict[str, str] | None = None
    ) -> str | None:
        return configure_reuse.reuse_refusal(self.root, argv or ARGV, env or self.env)


class Changed(NamedTuple):
    """What a changed input leaves for the next reuse question: other arguments or environment."""

    argv: list[str] | None = None
    env: dict[str, str] | None = None


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    return Tree(tmp_path)


def test_should_reuse_the_tree_when_no_configure_input_changed(tree: Tree) -> None:
    # Given: a configured tree whose inputs were recorded after its fresh configure.
    tree.recorded()
    # When: the reuse question is asked twice with the same inputs.
    first, second = tree.refusal(), tree.refusal()
    # Then: both answers allow reuse, and asking changes nothing.
    assert first is None and second is None


def test_should_configure_fresh_when_nothing_was_recorded(tree: Tree) -> None:
    # Given: a configured tree whose inputs were never recorded.
    # When: the reuse question is asked.
    refusal = tree.refusal()
    # Then: the missing record is the reason.
    assert refusal == f"{configure_reuse.RECORD} is missing"


def test_should_configure_fresh_when_the_tree_is_incomplete(tree: Tree) -> None:
    # Given: a recorded tree.
    tree.recorded()
    # When: a file the harness needs is removed and the question is asked.
    (tree.build / "build.ninja").unlink()
    refusal = tree.refusal()
    # Then: the missing file is the reason.
    assert refusal == "build.ninja is missing"


def _argv_flag(_tree: Tree) -> Changed:
    return Changed(argv=[*ARGV, "-DKAMERTON_ENABLE_HIP_HARD_SEAM=ON"])


def _argv_preset(_tree: Tree) -> Changed:
    return Changed(argv=[*ARGV[:-1], "-DCMAKE_BUILD_TYPE=Debug"])


def _rocm_root(tree: Tree) -> Changed:
    other = tree.outside.parent / "sdk2"
    other.mkdir()
    return Changed(env={**tree.env, "ROCM_PATH": str(other)})


def _flags_in_environment(tree: Tree) -> Changed:
    return Changed(env={**tree.env, "CXXFLAGS": "-O3"})


def _kokkos_root(tree: Tree) -> Changed:
    return Changed(env={**tree.env, "Kokkos_ROOT": "/elsewhere"})


def _compiler_byte(tree: Tree) -> Changed:
    tree.compiler.write_bytes(b"compiler two")
    return Changed()


def _compiler_path(tree: Tree) -> Changed:
    other = tree.outside / "lib/llvm/bin/clang++-other"
    other.write_bytes(b"compiler one")
    tree.write_cache(other)
    return Changed()


def _cached_tool(tree: Tree) -> Changed:
    (tree.outside / "bin/ar").write_bytes(b"archiver two")
    return Changed()


def _sdk_version(tree: Tree) -> Changed:
    (tree.outside / ".info/version").write_text("7.3.0\n")
    return Changed()


def _kokkos_config(tree: Tree) -> Changed:
    (tree.outside / "kokkos/KokkosConfig.cmake").write_text("# kokkos two\n")
    return Changed()


def _cmake_program(tree: Tree) -> Changed:
    (tree.outside / "bin/cmake").write_bytes(b"cmake two")
    return Changed()


def _cmakelists(tree: Tree) -> Changed:
    (tree.root / "src/cpp/hip/CMakeLists.txt").write_text("project(y)\n")
    return Changed()


def _toolchain(tree: Tree) -> Changed:
    (tree.root / "src/cpp/configuration/cmake/rocm_toolchain.cmake").write_text("# tool two\n")
    return Changed()


def _presets(tree: Tree) -> Changed:
    (tree.root / "src/cpp/hip/CMakePresets.json").write_text('{"version": 6}\n')
    return Changed()


def _new_source_file(tree: Tree) -> Changed:
    (tree.root / "src/cpp/hip/added.cpp").write_text("\n")
    return Changed()


def _removed_source_file(tree: Tree) -> Changed:
    (tree.root / "src/cpp/hip/main.cpp").unlink()
    return Changed()


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_argv_flag, id="a registered flag"),
        pytest.param(_argv_preset, id="the build type"),
        pytest.param(_rocm_root, id="the ROCm root"),
        pytest.param(_flags_in_environment, id="flags in the environment"),
        pytest.param(_kokkos_root, id="the Kokkos root"),
        pytest.param(_compiler_byte, id="a compiler byte"),
        pytest.param(_compiler_path, id="the compiler path"),
        pytest.param(_cached_tool, id="a cached tool"),
        pytest.param(_sdk_version, id="the SDK version"),
        pytest.param(_kokkos_config, id="a Kokkos config file"),
        pytest.param(_cmake_program, id="the cmake program"),
        pytest.param(_cmakelists, id="a CMakeLists.txt"),
        pytest.param(_toolchain, id="the toolchain file"),
        pytest.param(_presets, id="the presets"),
        pytest.param(_new_source_file, id="a new source file"),
        pytest.param(_removed_source_file, id="a removed source file"),
    ],
)
def test_should_configure_fresh_when_a_configure_input_changed(
    tree: Tree, change: Callable[[Tree], Changed]
) -> None:
    # Given: a recorded tree that may be reused.
    tree.recorded()
    assert tree.refusal() is None
    # When: one input changes.
    changed = change(tree)
    refusal = tree.refusal(changed.argv, changed.env)
    # Then: reuse is refused, so the row configures fresh.
    assert refusal == "a configure input changed"


def test_should_keep_reusing_when_only_a_source_file_changes_inside(tree: Tree) -> None:
    # Given: a recorded tree.
    tree.recorded()
    # When: a source file's bytes change, not its name.
    (tree.root / "src/cpp/hip/main.cpp").write_text("int main() { return 0; }\n")
    refusal = tree.refusal()
    # Then: Ninja alone handles it; the configuration is reused.
    assert refusal is None


def test_should_drop_the_record_when_a_fresh_configure_is_about_to_run(tree: Tree) -> None:
    # Given: a recorded tree.
    tree.recorded()
    # When: the row forgets the old record before configuring.
    configure_reuse.forget(tree.root, ARGV)
    refusal = tree.refusal()
    # Then: the record is missing, so an interrupted configure is never reused.
    assert refusal == f"{configure_reuse.RECORD} is missing"


def test_should_ignore_rows_when_they_are_not_fresh_configure_rows(tree: Tree) -> None:
    # Given: a build row and a configure row without --fresh.
    rows = (["cmake", "--build", BUILD], [word for word in ARGV if word != "--fresh"])
    # When: each is asked about.
    roots = [configure_reuse.configure_roots(tree.root, argv) for argv in rows]
    refusals = [tree.refusal(argv) for argv in rows]
    # Then: neither is a registered configure row.
    assert roots == [None, None]
    assert refusals == ["not a registered fresh configure row"] * 2


def test_should_refuse_reuse_when_the_record_is_damaged(tree: Tree) -> None:
    # Given: a recorded tree.
    tree.recorded()
    # When: the record is damaged.
    (tree.build / configure_reuse.RECORD).write_text("{")
    refusal = tree.refusal()
    # Then: reuse is refused.
    assert refusal is not None


def _runner(calls: list[list[str]], code: int = 0) -> Callable[..., int]:
    def run(
        _root: Path, argv: list[str], _inputs: object, _stem: Path, _lease: object = None
    ) -> int:
        calls.append(argv)
        return code

    return run


def test_should_configure_once_then_reuse_when_no_input_changes_until_the_toolchain_does(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a row runner that records every command it is asked to run.
    calls: list[list[str]] = []
    monkeypatch.setattr(native_rows, "run_logged", _runner(calls))
    monkeypatch.setattr(native_rows, "child_environment", lambda *_args: tree.env)
    stem = tree.root / "log"
    run = native_rows.run_row_reusing_configuration
    # When: the same row runs three times, the toolchain changing before the third.
    first = run(tree.root, ARGV, {}, stem)
    second = run(tree.root, ARGV, {}, stem)
    (tree.root / "src/cpp/configuration/cmake/rocm_toolchain.cmake").write_text("# tool two\n")
    third = run(tree.root, ARGV, {}, stem)
    # Then: CMake ran for the first and third, never for the second.
    assert (first, second, third) == (0, 0, 0)
    assert calls == [ARGV, ARGV]
    assert (tree.root / "log.stdout.log").read_text().startswith("configuration reused")


def test_should_not_record_a_configure_when_it_failed(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a row runner whose configure fails.
    calls: list[list[str]] = []
    monkeypatch.setattr(native_rows, "run_logged", _runner(calls, code=1))
    monkeypatch.setattr(native_rows, "child_environment", lambda *_args: tree.env)
    # When: the row runs.
    code = native_rows.run_row_reusing_configuration(tree.root, ARGV, {}, tree.root / "log")
    # Then: its exit code is returned and no record remains.
    assert code == 1
    assert not (tree.build / configure_reuse.RECORD).exists()


def test_should_run_build_rows_unchanged_when_they_are_not_configure_rows(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a row runner that records every command it is asked to run.
    calls: list[list[str]] = []
    monkeypatch.setattr(native_rows, "run_logged", _runner(calls))
    build = ["cmake", "--build", BUILD, "--parallel", "16"]
    # When: the same build row runs twice.
    native_rows.run_row_reusing_configuration(tree.root, build, {}, tree.root / "log")
    native_rows.run_row_reusing_configuration(tree.root, build, {}, tree.root / "log")
    # Then: it ran both times, as registered.
    assert calls == [build, build]


def test_should_record_digest_parts_as_data_when_a_fresh_configure_is_recorded(tree: Tree) -> None:
    # Given: a configured tree.
    # When: its fresh configure is recorded.
    tree.recorded()
    stored = json.loads((tree.build / configure_reuse.RECORD).read_text())
    # Then: the record holds the digest and every named part.
    assert set(stored) == {"digest", "parts"}
    assert set(stored["parts"]) == {
        "argv",
        "environment",
        "cmake",
        "sdk",
        "cache",
        "tools",
        "cmake_files",
    }


def test_should_keep_reusing_when_a_regeneration_adds_the_cache_editor_entries(tree: Tree) -> None:
    # Given: a recorded tree.
    tree.recorded()
    # When: a regeneration appends the entries CMake adds after configure.
    extra = "".join(
        f"{_hex(name)}:{_hex('INTERNAL')}:{_hex('x')}\n"
        for name in ("CMAKE_EDIT_COMMAND", "CMAKE_NUMBER_OF_MAKEFILES")
    )
    with (tree.build / "compiler-cache-inputs.txt").open("a") as stream:
        stream.write(extra)
    refusal = tree.refusal()
    # Then: the configuration is still reused.
    assert refusal is None


def test_should_configure_fresh_when_a_cached_option_changes(tree: Tree) -> None:
    # Given: a recorded tree.
    tree.recorded()
    # When: a cached option changes from Release to Debug.
    tree.write_cache(tree.compiler)
    path = tree.build / "compiler-cache-inputs.txt"
    path.write_text(path.read_text().replace(_hex("Release"), _hex("Debug")))
    refusal = tree.refusal()
    # Then: reuse is refused.
    assert refusal == "a configure input changed"


def test_should_ignore_the_same_cache_entries_when_the_harness_judges_a_regenerated_cache() -> None:
    # Given: the cache entries the harness ignores after a regeneration.
    harness = cpp_configure_inputs._CACHE_METADATA
    # When: they are compared with the entries the digest ignores.
    digest = configure_reuse.CACHE_METADATA
    # Then: the two sets are equal.
    assert digest == harness


def test_should_refuse_reuse_with_a_reason_when_a_package_folder_has_too_many_files(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a recorded tree whose package-configuration folder fits within the file cap.
    tree.recorded()
    assert tree.refusal() is None
    # When: the folder grows past the cap, so a digest could hash only its first files.
    monkeypatch.setattr(configure_reuse, "_MAX_PACKAGE_FILES", 1)
    (tree.outside / "kokkos/KokkosConfigVersion.cmake").write_text("# version\n")
    refusal = tree.refusal()
    # Then: reuse is refused with the reason instead of hashing some of the files.
    assert refusal is not None
    assert refusal.startswith("package folder too large to fingerprint")


def test_should_write_no_record_when_a_package_folder_has_too_many_files(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a package folder over the cap.
    monkeypatch.setattr(configure_reuse, "_MAX_PACKAGE_FILES", 0)
    # When: a fresh configure is recorded.
    tree.recorded()
    refusal = tree.refusal()
    # Then: no record exists, and the next build is told why it configures fresh.
    assert not (tree.build / configure_reuse.RECORD).exists()
    assert refusal is not None
    assert refusal.startswith("package folder too large to fingerprint")
