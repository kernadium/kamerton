"""The closed ``cpp_coverage_child``: overrides, the ROCm root, the attested PATH, versions."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.coverage_cpp import coverage_cpp_environment as environment
from kamerton_quality.gate_registry import load_json_object

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_ROCM_LINK = environment.CPP_ROCM_LINK
_ROCM_ROOT = _ROCM_LINK.resolve()


def _fake_tools(root: Path) -> str:
    bin_directory = root / "bin"
    bin_directory.mkdir()
    for name in environment.CPP_PATH_TOOLS:
        tool = bin_directory / name
        tool.write_bytes(b"#!/bin/sh\n")
        tool.chmod(0o755)
    return bin_directory.as_posix()


@pytest.mark.parametrize(
    "name",
    (
        pytest.param("CXXFLAGS", id="exact-name"),
        pytest.param("cmake_prefix_path", id="cmake-prefix-class"),
        pytest.param("HIP_VISIBLE_DEVICES", id="hip-prefix-class"),
        pytest.param("LLVM_PROFILE_FILE", id="profile-redirection"),
        pytest.param("LD_LIBRARY_PATH", id="base-name-prefix"),
        pytest.param("DISTCC_CXX", id="base-name-suffix"),
        pytest.param("ROCM_HOME", id="rocm-prefix-class"),
    ),
)
def test_should_refuse_the_round_when_the_caller_sets_a_semantic_override(name: str) -> None:
    # Given: a runner environment carrying one name the C++ child must not inherit
    runner = {"PATH": "/usr/bin", name: "fixture"}
    # When: the caller environment is screened
    with pytest.raises(environment.CppSemanticOverrideError) as refusal:
        environment.reject_caller_overrides(runner)
    # Then: the override-injection rule names the rejected variable
    assert refusal.value.rule_id == "COV001_CPP_ENV_SEMANTIC_OVERRIDE_INJECTION"


def test_should_admit_ordinary_names_when_the_caller_environment_is_screened() -> None:
    # Given: ordinary runner names, including the one admitted ROCm root variable
    runner = {"HOME": "/root", "LANG": "C.UTF-8", "PATH": "/usr/bin", "ROCM_PATH": "/x"}
    # When: the caller environment is screened for semantic overrides
    environment.reject_caller_overrides(runner)
    # Then: no override is reported; ROCM_PATH is judged by the root exception instead
    assert environment._matching_override("ROCM_PATH") is False


@pytest.mark.parametrize(
    ("runner", "admitted"),
    (
        pytest.param({}, True, id="absent"),
        pytest.param({"ROCM_PATH": _ROCM_ROOT.as_posix()}, True, id="canonical-root"),
        pytest.param({"ROCM_PATH": _ROCM_LINK.as_posix()}, True, id="installed-link"),
        pytest.param({"rocm_path": _ROCM_ROOT.as_posix()}, False, id="case-duplicate"),
        pytest.param({"ROCM_PATH": "relative/rocm"}, False, id="relative-path"),
    ),
)
def test_should_admit_rocm_path_only_when_it_leads_to_the_authenticated_root(
    runner: dict[str, str], admitted: bool
) -> None:
    # Given: one runner ROCM_PATH form beside the independently resolved ROCm root
    # When: the root is authenticated
    try:
        observed = environment.authenticate_rocm_root(runner) == _ROCM_ROOT
    except environment.CppSemanticOverrideError:
        observed = False
    # Then: an absent ROCM_PATH, or an absolute one that resolves to the root, is admitted
    assert observed is admitted


@pytest.mark.parametrize(
    ("target", "admitted"),
    (
        pytest.param("root", True, id="link-to-the-root"),
        pytest.param("other", False, id="link-elsewhere"),
        pytest.param("missing", False, id="missing-folder"),
    ),
)
def test_should_follow_a_link_to_the_root_when_the_runner_resolves_rocm_path(
    tmp_path: Path, target: str, admitted: bool
) -> None:
    # Given: a ROCM_PATH link to the registered root, to another folder, or to nothing
    other = tmp_path / "other"
    other.mkdir()
    destinations = {"root": _ROCM_ROOT, "other": other, "missing": tmp_path / "missing"}
    link = tmp_path / "rocm"
    link.symlink_to(destinations[target])
    # When: the runner authenticates the root from that ROCM_PATH
    try:
        observed = environment.authenticate_rocm_root({"ROCM_PATH": str(link)})
    except environment.CppSemanticOverrideError:
        observed = None
    # Then: only the link to the registered root passes, and it yields the resolved root
    assert (observed == _ROCM_ROOT) is admitted
    assert observed in {_ROCM_ROOT, None}


def test_should_attest_exactly_the_four_path_tools_when_the_host_is_resolved(
    tmp_path: Path,
) -> None:
    # Given: a runner PATH that provides cmake, ctest, ld and ninja
    runner_path = _fake_tools(tmp_path)
    # When: the C++ host is resolved inside a repository root
    host = environment.resolve_cpp_host(tmp_path, {"PATH": runner_path})
    # Then: the protected PATH holds exactly four symlinks to the resolved executables
    entries = sorted(item.name for item in host.tool_directory.iterdir())
    assert entries == list(environment.CPP_PATH_TOOLS)
    assert all((host.tool_directory / name).is_symlink() for name in entries)
    assert host.tool_directory == (tmp_path / environment.CPP_TOOL_DIRECTORY).resolve()


@pytest.mark.parametrize(
    "tamper",
    (
        pytest.param("retarget", id="retargeted-entry"),
        pytest.param("extra", id="extra-entry"),
    ),
)
def test_should_refuse_the_protected_path_when_an_entry_is_substituted(
    tmp_path: Path, tamper: str
) -> None:
    # Given: an attested C++ PATH whose directory is then changed
    host = environment.resolve_cpp_host(tmp_path, {"PATH": _fake_tools(tmp_path)})
    if tamper == "retarget":
        (host.tool_directory / "cmake").unlink()
        (host.tool_directory / "cmake").symlink_to(host.targets["ninja"])
    else:
        (host.tool_directory / "clang").symlink_to(host.targets["ninja"])
    # When: a logical cmake command is mapped to its attested process argv
    with pytest.raises(environment.CppEnvironmentError) as refusal:
        environment.require_cpp_process_argv(("cmake", "--version"), host)
    # Then: the host-substitution rule fires before any launch
    assert refusal.value.rule_id == "COV001_CPP_ENV_PATH_HOST_SUBSTITUTION"


@pytest.mark.parametrize(
    ("argv", "expected"),
    (
        pytest.param(("cmake", "--build", "b"), "path-entry", id="logical-cmake"),
        pytest.param(
            ((_ROCM_LINK / "lib/llvm/bin/llvm-cov").as_posix(), "export"),
            "unchanged",
            id="rocm-tool",
        ),
        pytest.param(("/usr/bin/env", "true"), "refused", id="unattested-absolute"),
        pytest.param(("clang++", "-v"), "refused", id="unattested-logical"),
    ),
)
def test_should_map_only_attested_tools_when_a_process_argv_is_prepared(
    tmp_path: Path, argv: tuple[str, ...], expected: str
) -> None:
    # Given: an attested host and one admitted command argv form
    host = environment.resolve_cpp_host(tmp_path, {"PATH": _fake_tools(tmp_path)})
    # When: the process argv is prepared
    try:
        prepared = environment.require_cpp_process_argv(argv, host)
        observed = (
            "unchanged"
            if prepared == argv
            else "path-entry"
            if prepared[0] == (host.tool_directory / argv[0]).as_posix()
            else "other"
        )
    except environment.CppEnvironmentError:
        observed = "refused"
    # Then: logical tools use the attested entry, ROCm tools stay absolute, anything else refuses
    assert observed == expected


def test_should_build_the_exact_empty_base_child_when_the_environment_is_activated(
    tmp_path: Path,
) -> None:
    # Given: a clean runner environment and resolvable PATH tools
    runner = {"HOME": "/root", "PATH": _fake_tools(tmp_path)}
    # When: the C++ child is activated
    activated = environment.activate_cpp_environment(tmp_path, runner)
    # Then: the child holds exactly the pinned names and nothing inherited
    assert activated.child == {
        "LC_ALL": "C.UTF-8",
        "PATH": activated.host.tool_directory.as_posix(),
        "ROCM_PATH": _ROCM_ROOT.as_posix(),
        "SOURCE_DATE_EPOCH": "0",
        "TMPDIR": (tmp_path / environment.CPP_TEMPORARY_DIRECTORY).resolve().as_posix(),
        "TZ": "UTC",
    }


def test_should_match_the_decision_policy_when_the_decision_declares_the_cpp_child() -> None:
    # Given: the approved COV-001 decision in this repository
    decision = load_json_object(_REPOSITORY_ROOT / "spec/decisions/COV-001.json")
    policies: Any = decision["execution"]
    declared = policies["environment"].get(environment.CPP_ENVIRONMENT_ID)
    # When: the tool's constants are projected in the decision's own form
    implemented = {
        "exact_names": sorted(environment.CPP_REJECTED_NAMES),
        "exact_values": dict(environment._EXACT_CHILD_VALUES),
        "prefix_classes": [f"{prefix}*" for prefix in environment.CPP_REJECTED_PREFIXES],
    }
    # Then: a decision that declares the C++ child declares exactly the implemented policy
    assert (
        declared is None
        or {
            "exact_names": sorted(declared["caller_semantic_override_rejection"]["exact_names"]),
            "exact_values": declared["exact_values"],
            "prefix_classes": declared["caller_semantic_override_rejection"]["prefix_classes"],
        }
        == implemented
    )


def _completed(argv: Sequence[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
    outputs = {
        "clang++": "AMD clang version 23.0.0git (https://example.invalid/llvm.git "
        + "8f497e0992fb7513f7f78a6f6b6f1056c375e961)\nTarget: x86_64\n",
        "cmake": "cmake version 4.3.0\n",
        "llvm-cov": "AMD LLVM version 23.0.0git\n  Optimized build.\n",
        "llvm-profdata": "AMD LLVM version 23.0.0git\n",
        "ninja": "1.13.2\n",
    }
    return subprocess.CompletedProcess(argv, 0, outputs[Path(argv[0]).name], "")


@pytest.mark.parametrize(
    ("clang_pin", "rule_id"),
    (
        pytest.param(
            "AMD clang 23.0.0git 8f497e0992fb7513f7f78a6f6b6f1056c375e961", None, id="pinned"
        ),
        pytest.param(
            "AMD clang 22.0.0git 8f497e0992fb7513f7f78a6f6b6f1056c375e961",
            "COV001_TOOL_VERSION",
            id="drifted",
        ),
    ),
)
def test_should_require_the_pinned_toolchain_when_versions_are_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clang_pin: str, rule_id: str | None
) -> None:
    # Given: tool outputs in the pinned ROCm forms and one clang pin, current or drifted
    host = environment.resolve_cpp_host(tmp_path, {"PATH": _fake_tools(tmp_path)})
    monkeypatch.setattr(
        "kamerton_quality.coverage_cpp.coverage_cpp_environment.subprocess.run", _completed
    )
    toolchain = {
        "clang": {"path": (_ROCM_LINK / "lib/llvm/bin/clang++").as_posix(), "version": clang_pin},
        "cmake": {"version": "4.3.0"},
        "llvm_cov": {
            "path": (_ROCM_LINK / "lib/llvm/bin/llvm-cov").as_posix(),
            "version": "AMD LLVM 23.0.0git",
        },
        "llvm_profdata": {
            "path": (_ROCM_LINK / "lib/llvm/bin/llvm-profdata").as_posix(),
            "version": "AMD LLVM 23.0.0git",
        },
        "ninja": {"version": "1.13.2"},
        "rocm": {"hip_runtime": environment._hip_runtime(host.rocm_root)},
    }
    # When: the observed versions are compared with the pins
    try:
        environment.require_toolchain(host, toolchain)
        observed = None
    except environment.CppToolVersionError as error:
        observed = error.rule_id
    # Then: only an exact match passes; a drift is a tool-version refusal
    assert observed == rule_id


def test_should_forward_only_canonical_answers_root_when_cpp_child_is_activated(
    tmp_path: Path,
) -> None:
    # Given: a canonical external answers directory and a symlink to it.
    answers = (tmp_path / "answers").resolve()
    answers.mkdir()
    link = tmp_path / "answers-link"
    link.symlink_to(answers, target_is_directory=True)
    runner_path = _fake_tools(tmp_path)
    # When: the C++ coverage child activates with the canonical root and then with the symlink.
    activated = environment.activate_cpp_environment(
        tmp_path, {"PATH": runner_path, "KAMERTON_ANSWERS_ROOT": answers.as_posix()}
    )
    # Then: the canonical directory is forwarded and the symlink fails closed.
    assert activated.child["KAMERTON_ANSWERS_ROOT"] == answers.as_posix()
    with pytest.raises(environment.CppEnvironmentError, match="KAMERTON_ANSWERS_ROOT"):
        environment.activate_cpp_environment(
            tmp_path, {"PATH": runner_path, "KAMERTON_ANSWERS_ROOT": link.as_posix()}
        )
