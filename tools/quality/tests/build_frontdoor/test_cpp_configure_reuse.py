"""A C++ build tree is configured fresh only when an input of the configure step changed."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from kamerton_build import configure_reuse, gpu_authority, native_rows
from kamerton_quality.gate_execution import GateRow, run_families
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.machine_concurrency import active_thread_limit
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

    def launched_environment(self) -> dict[str, str]:
        """The environment that the last CMake process of `keep_launches` was started with."""
        kept = (self.outside / "bin/cmake.environment").read_text().split("\0")
        return dict(entry.split("=", 1) for entry in kept if entry)

    def replace_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Give the caller an empty environment with invented values only. A variable of whoever
        runs the tests could hold a secret, which no test may write to a file or print."""
        for name in list(os.environ):
            monkeypatch.delenv(name)
        lanes = {"KAMERTON_LANES_LOCK": str(self.root / "test.lanes")}
        for name, value in {**self.env, **lanes, "KAMERTON_MEMORY_RESERVE_MIB": "1"}.items():
            monkeypatch.setenv(name, value)

    def keep_launches(self) -> None:
        """Put a CMake on the caller's PATH that only writes down the environment it was given."""
        program = self.outside / "bin/cmake"
        program.write_text('#!/bin/sh\n/bin/cat "/proc/$$/environ" > "$0.environment"\n')

    def refusal(
        self, argv: list[str] | None = None, env: dict[str, str] | None = None
    ) -> str | None:
        return configure_reuse.reuse_refusal(self.root, argv or ARGV, env or self.env)


class Changed(NamedTuple):
    """What a changed input leaves for the next reuse question: other arguments or environment."""

    argv: list[str] | None = None
    env: dict[str, str] | None = None


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tree:
    configured = Tree(tmp_path)
    configured.replace_session(monkeypatch)
    return configured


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


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_rocm_root, id="the ROCm root"),
        pytest.param(_flags_in_environment, id="flags in the environment"),
        pytest.param(_kokkos_root, id="the Kokkos root"),
    ],
)
def test_should_configure_fresh_and_name_only_the_environment_when_a_variable_changed(
    tree: Tree, change: Callable[[Tree], Changed]
) -> None:
    # Given: a recorded tree that may be reused.
    tree.recorded()
    assert tree.refusal() is None
    # When: a variable that the build uses changes.
    refusal = tree.refusal(env=change(tree).env)
    # Then: reuse is refused, and the reason tells neither the variable nor its value.
    assert refusal == "the environment changed"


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
    monkeypatch.setattr(native_rows, "child_environment", lambda *_args, **_slot: tree.env)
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


def _configure_only() -> QualityComponent:
    """A component whose one command is the fresh configure."""
    gates = {"build": (tuple(ARGV),)}
    budgets = SourceBudgets(450, 80, 300, 10)
    return QualityComponent("cpp_hip", "compiled", Path("src/cpp/hip"), gates, budgets)


@pytest.mark.parametrize(
    ("slot", "caches"),
    [
        pytest.param(None, "build/cache/xdg", id="the whole GPU"),
        pytest.param(1, "build/cache/xdg/slot-1", id="slot 1"),
        pytest.param(2, "build/cache/xdg/slot-2", id="slot 2"),
    ],
)
def test_should_configure_and_record_with_the_caches_of_its_gpu_slot_when_a_row_holds_a_lease(
    tree: Tree, monkeypatch: pytest.MonkeyPatch, slot: int | None, caches: str
) -> None:
    # Given: a CMake that writes down its environment, a caller with a variable that the front door
    # does not pass on, and a lease of the GPU or of one of its slots.
    tree.keep_launches()
    monkeypatch.setenv("SERVICE_PASSWORD", "invented")
    lock = os.open(tree.root / "slot.lock", os.O_RDWR | os.O_CREAT, 0o600)
    lease = gpu_authority.Lease(lock, time_limit_seconds=60, slot=slot)
    limits: list[int | None] = []

    def execute(row: GateRow) -> dict[str, object]:
        limits.append(active_thread_limit())
        run = native_rows.run_row_reusing_configuration
        return {"observed_exit": run(tree.root, list(row.argv), {}, tree.root / "log", lease)}

    # When: the runner of side-by-side rows, which limits the threads of each command, runs the
    # front door's configure row in a real process.
    passed = run_families((_configure_only(),), execute)
    os.close(lock)
    # Then: CMake got the cache folders of this slot; the record fits exactly what CMake got, and
    # one other value would be a difference.
    launched = tree.launched_environment()
    assert passed
    assert None not in limits
    assert "SERVICE_PASSWORD" not in launched
    assert launched["XDG_CACHE_HOME"] == str(tree.root / caches)
    assert launched["AMD_COMGR_CACHE_DIR"] == str(tree.root / caches / "comgr")
    assert tree.refusal(env=launched) is None
    assert tree.refusal(env={**launched, "XDG_CACHE_HOME": "/other"}) == "the environment changed"


def test_should_not_record_a_configure_when_it_failed(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a row runner whose configure fails.
    calls: list[list[str]] = []
    monkeypatch.setattr(native_rows, "run_logged", _runner(calls, code=1))
    monkeypatch.setattr(native_rows, "child_environment", lambda *_args, **_slot: tree.env)
    # When: the row runs.
    code = native_rows.run_row_reusing_configuration(tree.root, ARGV, {}, tree.root / "log")
    # Then: its exit code is returned and no record remains.
    assert code == 1
    assert not (tree.build / configure_reuse.RECORD).exists()


_SECRET = "planted-secret"
_LISTING = {"environment": {"SERVICE_PASSWORD": _SECRET}}


def _listing_without_environment_digest(record: dict[str, Any]) -> str:
    return json.dumps({"digest": record["digest"], "parts": {**record["parts"], **_LISTING}})


def _listing_in_a_complete_record(record: dict[str, Any]) -> str:
    return json.dumps({**record, "parts": {**record["parts"], **_LISTING}}, sort_keys=True)


def _listing_that_a_reader_skips(record: dict[str, Any]) -> str:
    """A JSON reader sees only the current record here: of two equal names the last one counts."""
    return json.dumps({"parts": _LISTING})[:-1] + ", " + json.dumps(record, sort_keys=True)[1:]


_NOT_COMPLETE = f"{configure_reuse.RECORD} is not a complete record"


@pytest.mark.parametrize(
    ("planted", "reason"),
    [
        pytest.param(
            _listing_without_environment_digest, _NOT_COMPLETE, id="a listing, the current digest"
        ),
        pytest.param(
            _listing_in_a_complete_record, "a configure input changed", id="a listing, all digests"
        ),
        pytest.param(
            _listing_that_a_reader_skips,
            "a configure input changed",
            id="a listing that is skipped",
        ),
        pytest.param(lambda _record: "[]", _NOT_COMPLETE, id="a list"),
        pytest.param(lambda _record: "null", _NOT_COMPLETE, id="a null"),
        pytest.param(lambda _record: "{", "configure inputs unreadable", id="a cut text"),
        pytest.param(
            lambda _record: "[" * 100_000, "configure inputs unreadable", id="lists without an end"
        ),
    ],
)
def test_should_configure_again_and_replace_the_record_when_it_is_not_exactly_the_current_one(
    tree: Tree,
    monkeypatch: pytest.MonkeyPatch,
    planted: Callable[[dict[str, Any]], str],
    reason: str,
) -> None:
    # Given: a configured tree with another text in place of its record, and the rest of an
    # interrupted write; everybody can read both.
    tree.recorded()
    record = tree.build / configure_reuse.RECORD
    record.write_text(planted(json.loads(record.read_text())))
    record.chmod(0o644)
    record.with_name(f"{record.name}.tmp").write_text(_SECRET)
    refusal = tree.refusal()
    assert refusal is not None
    assert refusal.startswith(reason)
    calls: list[list[str]] = []
    monkeypatch.setattr(native_rows, "run_logged", _runner(calls))
    monkeypatch.setattr(native_rows, "child_environment", lambda *_args, **_slot: tree.env)
    # When: the row runs twice.
    for _run in range(2):
        native_rows.run_row_reusing_configuration(tree.root, ARGV, {}, tree.root / "log")
    # Then: it configured once, and its own record, which only the owner can read, replaced both.
    assert calls == [ARGV]
    assert [path.name for path in tree.build.glob(f"{record.name}*")] == [record.name]
    assert _SECRET not in record.read_text()
    assert stat.S_IMODE(record.stat().st_mode) == stat.S_IRUSR | stat.S_IWUSR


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


def test_should_record_one_environment_digest_and_the_tool_paths_when_a_configure_is_recorded(
    tree: Tree,
) -> None:
    # Given: a configured tree.
    # When: its fresh configure is recorded.
    tree.recorded()
    stored = json.loads((tree.build / configure_reuse.RECORD).read_text())
    # Then: the record holds the digests and every named part. The environment is not listed, and
    # the ROCm root and the CMake program that it selects are readable evidence.
    assert set(stored) == {"digest", "environment_sha256", "parts"}
    assert set(stored["parts"]) == {
        "argv",
        "cmake",
        "sdk",
        "cache",
        "tools",
        "cmake_files",
    }
    assert stored["parts"]["sdk"]["root"] == str(tree.outside)
    assert stored["parts"]["cmake"]["path"] == str(tree.outside / "bin/cmake")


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
