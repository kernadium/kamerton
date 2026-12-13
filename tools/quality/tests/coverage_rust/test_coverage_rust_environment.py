"""Mechanical tests for the minimal Rust coverage child environment."""

import json
import sys
from pathlib import Path

import pytest
from kamerton_quality.coverage_cpp import coverage_cpp_environment as cpp_environment
from kamerton_quality.coverage_rust import coverage_rust_environment as rust_environment

from tools.quality.tests.checker_controls.engine_registry_fixture_support import (
    write_engine_registry,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
pytestmark = pytest.mark.usefixtures("isolated_rust_source")


def _executable(path: Path, content: bytes = b"fixture executable\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(0o755)
    return path


def _installation(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    repository_root = tmp_path / "repository"
    cargo_home = tmp_path / "cargo-home"
    rustup_home = tmp_path / "rustup-home"
    runner_bin = tmp_path / "runner-bin"
    repository_root.mkdir()
    cargo_home.mkdir()
    rustup_home.mkdir()
    rustup = _executable(runner_bin / "rustup")
    (runner_bin / "cargo").symlink_to(rustup)
    native_cc = _executable(runner_bin / "native-cc")
    (runner_bin / "cc").symlink_to(native_cc)
    native_ld = _executable(runner_bin / "native-ld")
    (runner_bin / "ld").symlink_to(native_ld)
    runner = {
        "CARGO_HOME": cargo_home.as_posix(),
        "PATH": runner_bin.as_posix(),
        "RUSTUP_HOME": rustup_home.as_posix(),
    }
    return repository_root, cargo_home, rustup_home, runner


def test_should_build_minimal_child_and_launch_absolute_rustup_proxy_when_environment_is_activated(
    tmp_path: Path,
) -> None:
    # Given: canonical roots and one rustup proxy, native cc, and native ld on runner PATH
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    # When: the Rust coverage child is activated from an empty base
    activated = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    argv = rust_environment.require_cargo_process_argv(
        ("cargo", "+nightly-2026-08-27", "llvm-cov"), activated.host
    )
    # Then: Only authenticated roots, source identity and linker controls enter the child.
    assert activated.child == {
        "CARGO_HOME": cargo_home.as_posix(),
        "CARGO_NET_OFFLINE": "true",
        "CARGO_TARGET_DIR": (root / "build/coverage/rust/target").as_posix(),
        "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER": (
            tmp_path / "runner-bin/native-cc"
        ).as_posix(),
        "LC_ALL": "C.UTF-8",
        "PATH": (root / "build/coverage/rust/path").as_posix(),
        "RUSTUP_HOME": rustup_home.as_posix(),
        "SOURCE_DATE_EPOCH": "0",
        **rust_environment.source_environment(root, runner),
        "TMPDIR": (root / "build/coverage/tmp").as_posix(),
        "TZ": "UTC",
    }
    assert argv == (
        (tmp_path / "runner-bin/cargo").as_posix(),
        "+nightly-2026-08-27",
        "llvm-cov",
    )
    assert activated.host.target == tmp_path / "runner-bin/rustup"
    assert activated.host.native_linker == tmp_path / "runner-bin/native-cc"
    assert activated.host.native_ld == tmp_path / "runner-bin/native-ld"
    assert tuple(Path(activated.child["PATH"]).iterdir()) == (activated.host.ld_entry,)
    assert activated.host.ld_entry.resolve(strict=True) == activated.host.native_ld
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    exact_values = decision["execution"]["environment"]["rust_coverage_child"]["exact_values"]
    exact_names = {"CARGO_NET_OFFLINE", "LC_ALL", "SOURCE_DATE_EPOCH", "TZ"}
    assert {name: activated.child[name] for name in exact_names} == {
        name: exact_values[name] for name in exact_names
    }


@pytest.mark.parametrize(
    "name",
    (
        pytest.param("RUSTFLAGS", id="rustflags"),
        pytest.param("rustup_toolchain", id="case-insensitive-rustup"),
        pytest.param("CARGO_NET_OFFLINE", id="cargo-offline"),
        pytest.param("CARGO_TARGET_DIR", id="cargo-target"),
        pytest.param("CARGO_LLVM_COV_FLAGS", id="cargo-llvm-cov"),
        pytest.param("LLVM_COV", id="llvm-cov"),
        pytest.param("CC", id="compiler"),
        pytest.param("AS", id="assembler"),
        pytest.param("BINDGEN_EXTRA_CLANG_ARGS", id="bindgen"),
        pytest.param("PKG_CONFIG", id="build-tool"),
        pytest.param("LD", id="native-ld"),
        pytest.param("HOST_CXX", id="host-compiler"),
        pytest.param("X86_64_UNKNOWN_LINUX_GNU_LDFLAGS", id="target-ldflags"),
    ),
)
def test_should_reject_caller_name_when_it_can_change_rust_semantics(name: str) -> None:
    # Given: one caller-controlled Rust, Cargo, LLVM, compiler, or linker variable
    # When: activation screens the ambient runner environment
    # Then: no matching semantic override can enter the empty-base child
    with pytest.raises(
        rust_environment.RustSemanticOverrideError,
        match="COV001_RUST_ENV_SEMANTIC_OVERRIDE_INJECTION",
    ):
        rust_environment.reject_caller_overrides({name: "injected"})


def test_should_ignore_irrelevant_caller_names_when_roots_are_authenticated(
    tmp_path: Path,
) -> None:
    # Given: exact discovery roots plus unrelated caller values
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    runner.update(HOME="/ignored", USER="ignored")
    # When: the child is activated
    activated = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    # Then: Unrelated values are neither rejected nor inherited.
    assert "HOME" not in activated.child
    assert "USER" not in activated.child


def test_should_reject_substituted_authenticated_root_when_child_environment_is_built(
    tmp_path: Path,
) -> None:
    # Given: a caller CARGO_HOME different from the explicitly authenticated root
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    other = tmp_path / "other-cargo"
    other.mkdir()
    runner["CARGO_HOME"] = other.as_posix()
    host = rust_environment.resolve_cargo_host(root, runner)
    # When: child-root authentication compares caller and explicit roots
    # Then: a different valid directory cannot substitute for the selected root
    with pytest.raises(
        rust_environment.RustSemanticOverrideError,
        match="COV001_RUST_ENV_SEMANTIC_OVERRIDE_INJECTION",
    ):
        rust_environment.build_closed_environment(root, cargo_home, rustup_home, runner, host)


def test_should_reject_noncanonical_authenticated_root_when_child_environment_is_built(
    tmp_path: Path,
) -> None:
    # Given: a symlink spelling of an otherwise valid Cargo home
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    linked = tmp_path / "linked-cargo"
    linked.symlink_to(cargo_home, target_is_directory=True)
    runner["CARGO_HOME"] = linked.as_posix()
    host = rust_environment.resolve_cargo_host(root, runner)
    # When: child-root authentication checks canonical directory identity
    # Then: equivalent symlink roots remain inadmissible
    with pytest.raises(
        rust_environment.RustEnvironmentError,
        match="COV001_RUST_ENV_PATH_HOST_SUBSTITUTION",
    ):
        rust_environment.build_closed_environment(root, linked, rustup_home, runner, host)


def test_should_reject_cargo_when_runner_path_does_not_name_rustup_proxy(
    tmp_path: Path,
) -> None:
    # Given: an ordinary executable named cargo rather than a rustup proxy
    root, _cargo_home, _rustup_home, runner = _installation(tmp_path)
    cargo = tmp_path / "runner-bin/cargo"
    cargo.unlink()
    _executable(cargo)
    # When: host resolution inspects the selected runner PATH entry
    # Then: direct or floating Cargo hosts cannot replace the rustup proxy
    with pytest.raises(
        rust_environment.RustEnvironmentError,
        match="COV001_RUST_ENV_PATH_HOST_SUBSTITUTION",
    ):
        rust_environment.resolve_cargo_host(root, runner)


def test_should_reject_cargo_proxy_substitution_when_process_creation_is_prepared(
    tmp_path: Path,
) -> None:
    # Given: a resolved rustup proxy redirected after activation
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    activated = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    other = _executable(tmp_path / "runner-bin/other-rustup")
    activated.host.proxy.unlink()
    activated.host.proxy.symlink_to(other)
    # When: logical Cargo argv is converted immediately before launch
    # Then: the named host-substitution mutation still fires
    with pytest.raises(
        rust_environment.RustEnvironmentError,
        match="COV001_RUST_ENV_PATH_HOST_SUBSTITUTION",
    ):
        rust_environment.require_cargo_process_argv(("cargo", "test"), activated.host)


def test_should_reject_ld_substitution_when_process_creation_is_prepared(tmp_path: Path) -> None:
    # Given: the sole protected PATH entry redirected from native ld to native cc
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    activated = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    activated.host.ld_entry.unlink()
    activated.host.ld_entry.symlink_to(activated.host.native_linker)
    # When: logical Cargo argv is converted immediately before launch
    # Then: native ld cannot silently fall back through PATH
    with pytest.raises(
        rust_environment.RustEnvironmentError,
        match="COV001_RUST_ENV_PATH_HOST_SUBSTITUTION",
    ):
        rust_environment.require_cargo_process_argv(("cargo", "test"), activated.host)


@pytest.mark.parametrize("native", [False, True], ids=["standard-educational", "native-cubecl"])
def test_should_reject_extra_protected_path_entry_when_process_creation_is_prepared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native: bool,
) -> None:
    # Given: a valid activated host followed by an extra protected PATH executable
    root, cargo_home, rustup_home, runner = (
        _native_installation(tmp_path, monkeypatch) if native else _installation(tmp_path)
    )
    activated = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    _executable(activated.host.ld_entry.parent / "unadmitted")
    # When: the host is checked before process creation
    # Then: PATH remains the exact admitted standard or six-entry native directory.
    with pytest.raises(
        rust_environment.RustEnvironmentError,
        match="COV001_RUST_ENV_PATH_HOST_SUBSTITUTION",
    ):
        rust_environment.require_cargo_process_argv(("cargo", "test"), activated.host)


def test_should_not_gate_container_owned_executable_bytes_when_path_identity_is_unchanged(
    tmp_path: Path,
) -> None:
    # Given: an activated host whose native linker bytes change at the same absolute path
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    activated = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    activated.host.native_linker.write_bytes(b"container-updated executable\n")
    # When: logical Cargo argv is prepared
    argv = rust_environment.require_cargo_process_argv(("cargo", "test"), activated.host)
    # Then: path controls remain gates while container-owned byte identity is not reasserted
    assert argv[0] == activated.host.proxy.as_posix()


def test_should_require_logical_cargo_token_when_process_creation_is_prepared(
    tmp_path: Path,
) -> None:
    # Given: an activated host and a non-Cargo logical command
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    activated = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    # When: the protected argv conversion sees a foreign logical host
    # Then: only logical Cargo is dispatched through the resolved proxy
    with pytest.raises(
        rust_environment.RustEnvironmentError,
        match="COV001_RUST_ENV_PATH_HOST_SUBSTITUTION",
    ):
        rust_environment.require_cargo_process_argv(("rustup", "run"), activated.host)


def _native_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, burn: bool = False
) -> tuple[Path, Path, Path, dict[str, str]]:
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    engines = ["rust_cubecl", "rust_educational"]
    if burn:
        engines.insert(0, "rust_burn")
    write_engine_registry(root, engines)
    data = tmp_path / "llvm-image-data"
    cache = tmp_path / "llvm-image-cache"
    (data / "tracel/tracel-llvm-23.1.0-4").mkdir(parents=True)
    cache.mkdir()
    monkeypatch.setattr(rust_environment, "_LLVM_IMAGE_DATA_ROOT", data)
    monkeypatch.setattr(rust_environment, "_LLVM_IMAGE_CACHE_ROOT", cache)
    runner["KAMERTON_LLVM_DATA_HOME"] = str(data)
    runner["HOME"] = "/different-from-the-uid-account-home"
    rocm = tmp_path / "rocm"
    _executable(rocm / "bin/hipconfig")
    for name in ("c++", "ar", "as"):
        _executable(tmp_path / "runner-bin" / name)
    monkeypatch.setattr(cpp_environment, "CPP_ROCM_LINK", rocm)
    (root / ".venv/bin").mkdir(parents=True)
    (root / ".venv/bin/python").symlink_to(Path(sys.executable).resolve(strict=True))
    return root, cargo_home, rustup_home, runner


@pytest.mark.parametrize("burn", [False, True], ids=["rust_cubecl", "rust_burn"])
def test_should_bind_native_prerequisites_only_when_consuming_engine_is_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, burn: bool
) -> None:
    # Given: the exact serial registered cut and independently resolved local prerequisites.
    root, cargo_home, rustup_home, runner = _native_installation(tmp_path, monkeypatch, burn)
    # When: the existing empty-base Rust child is activated twice.
    first = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    second = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
    # Then: the exact locked native tool closure joins ld without ambient PATH or overrides.
    assert first.child == second.child
    assert "HOME" not in first.child
    assert first.child["RUSTFLAGS"] == "-Z unstable-options -C linker-features=+lld"
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    exact_values = decision["execution"]["environment"]["rust_coverage_child"]["exact_values"]
    if burn:
        assert {name: first.child[name] for name in exact_values} == exact_values
    assert first.child["XDG_DATA_HOME"] == str(tmp_path / "llvm-image-data")
    assert first.child["KAMERTON_LLVM_BUNDLE_CACHE"] == str(tmp_path / "llvm-image-cache")
    inputs = rust_environment.registered_native_inputs(root, runner)
    assert {name: first.child[name] for name in inputs} == inputs
    assert "KAMERTON_LLVM_DATA_HOME" not in first.child
    assert first.child["ROCM_PATH"] == str(tmp_path / "rocm")
    assert {path.name for path in Path(first.child["PATH"]).iterdir()} == {
        "ld",
        "hipconfig",
        "cc",
        "c++",
        "ar",
        "as",
    }
    assert (first.host.ld_entry.parent / "cc").resolve() == first.host.native_linker
    assert dict(first.host.native_tools) == {
        name: tmp_path / "runner-bin" / name for name in ("c++", "ar", "as")
    }
    assert first.host.hipconfig == tmp_path / "rocm/bin/hipconfig"
    assert ("KAMERTON_CANONICAL_PYTHON" in first.child) == burn
    if burn:
        assert first.child["KAMERTON_CANONICAL_PYTHON"] == str(root / ".venv/bin/python")
        assert first.child["OPENBLAS_NUM_THREADS"] == "1"


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("cache-absent", "LLVM image cache root is absent"),
        ("prefix-absent", "LLVM retained prefix is absent"),
        ("data-substituted", "caller XDG_DATA_HOME differs from the authenticated value"),
        (
            "cache-substituted",
            "caller KAMERTON_LLVM_BUNDLE_CACHE differs from the authenticated value",
        ),
        ("rocm-substituted", "registered Rust ROCm root cannot be authenticated"),
        ("python-absent", "locked canonical Python cannot be resolved"),
        ("python-substituted", "canonical Python differs from the executing locked host"),
        ("python-caller", "caller KAMERTON_CANONICAL_PYTHON differs from the authenticated value"),
        ("hipconfig-absent", "HIP configuration host cannot be resolved"),
    ],
    ids=[
        "cache-absent",
        "prefix-absent",
        "data-crossed",
        "cache-crossed",
        "rocm-crossed",
        "python-absent",
        "python-crossed",
        "python-caller",
        "hipconfig-absent",
    ],
)
def test_should_refuse_absent_or_crossed_prerequisite_when_registered_cargo_is_activated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, reason: str
) -> None:
    # Given: one independently wrong prerequisite at the rust_burn composed cut.
    root, cargo_home, rustup_home, runner = _native_installation(tmp_path, monkeypatch, True)
    if mutation == "cache-absent":
        (tmp_path / "llvm-image-cache").rmdir()
    elif mutation == "prefix-absent":
        (tmp_path / "llvm-image-data/tracel/tracel-llvm-23.1.0-4").rmdir()
    elif mutation == "data-substituted":
        runner["XDG_DATA_HOME"] = str(tmp_path)
    elif mutation == "cache-substituted":
        runner["KAMERTON_LLVM_BUNDLE_CACHE"] = str(tmp_path)
    elif mutation == "rocm-substituted":
        runner["ROCM_PATH"] = str(tmp_path)
    elif mutation.startswith("python-"):
        python = root / ".venv/bin/python"
        if mutation == "python-caller":
            runner["KAMERTON_CANONICAL_PYTHON"] = str(tmp_path / "other-python")
        else:
            python.unlink()
            if mutation == "python-substituted":
                _executable(python)
    else:
        (tmp_path / "rocm/bin/hipconfig").unlink()
    # When: the existing reader authenticates the registered prerequisite join.
    # Then: the exact join refuses, not an unrelated source error.
    with pytest.raises(rust_environment.RustEnvironmentError, match=reason):
        rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)


@pytest.mark.parametrize(
    "name",
    ["CUBECL_AUTOTUNE_LEVEL", "BURN_FUSION_MAX_EXPLORATIONS", "cubecl_environment"],
    ids=["CubeCL", "Burn", "case-folded-CubeCL"],
)
def test_should_refuse_ambient_library_settings_when_the_native_environment_is_activated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Given: the native cut with one semantic library setting supplied by its caller.
    root, cargo_home, rustup_home, runner = _native_installation(tmp_path, monkeypatch, True)
    runner[name] = "injected"
    # When: ordinary and coverage inputs authenticate the same native environment.
    # Then: both preserve the existing visible semantic-override refusal.
    with pytest.raises(rust_environment.RustSemanticOverrideError, match="rejected name"):
        rust_environment.registered_native_inputs(root, runner)
    with pytest.raises(rust_environment.RustSemanticOverrideError, match="rejected name"):
        rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)


@pytest.mark.parametrize(
    ("relative", "name"),
    [("src/rust", "CubeCL.toml"), ("src/rust/burn", "burn.toml"), ("..", "Burn.toml")],
    ids=["workspace", "engine", "ancestor"],
)
def test_should_refuse_ambient_configuration_when_a_native_search_directory_contains_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str, name: str
) -> None:
    # Given: an ambient file in a directory searched by the pinned runtime configuration loader.
    root, cargo_home, rustup_home, runner = _native_installation(tmp_path, monkeypatch, True)
    directory = root / relative
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text("[cubecl]\n")
    # When: activation checks actual and upward native configuration search paths.
    with pytest.raises(
        rust_environment.RustSemanticOverrideError, match="configuration is present"
    ):
        # Then: no parsed defaults, malformed-file fallback or inherited configuration wins.
        rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)


def test_should_refuse_changed_hipconfig_link_when_registered_process_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a valid CubeCL host whose declared HIP configuration PATH entry is later redirected.
    root, cargo_home, rustup_home, runner = _native_installation(tmp_path, monkeypatch)
    host = rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home).host
    entry = host.ld_entry.parent / "hipconfig"
    entry.unlink()
    entry.symlink_to(host.native_linker)
    # When: immediate process preparation reauthenticates the selected host.
    with pytest.raises(
        rust_environment.RustEnvironmentError, match="protected hipconfig PATH differs"
    ):
        # Then: the exact host identity substitution refuses.
        rust_environment.require_cargo_process_argv(("cargo", "test"), host)


def test_should_forward_only_canonical_answers_root_when_rust_child_is_activated(
    tmp_path: Path,
) -> None:
    # Given: a canonical Rust installation and an external canonical answers directory.
    root, cargo_home, rustup_home, runner = _installation(tmp_path)
    answers = (tmp_path / "answers").resolve()
    answers.mkdir()
    # When: the Rust child activates with the canonical root and then with a relative path.
    activated = rust_environment.activate_rust_environment(
        root, {**runner, "KAMERTON_ANSWERS_ROOT": answers.as_posix()}, cargo_home, rustup_home
    )
    # Then: the canonical directory enters the child and a relative override fails closed.
    assert activated.child["KAMERTON_ANSWERS_ROOT"] == answers.as_posix()
    with pytest.raises(rust_environment.RustEnvironmentError, match="KAMERTON_ANSWERS_ROOT"):
        rust_environment.activate_rust_environment(
            root, {**runner, "KAMERTON_ANSWERS_ROOT": "relative/answers"}, cargo_home, rustup_home
        )
