"""C++ activation, the eight collection commands, verify inputs, raw bindings and profile lists."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality import cli
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_core.coverage_source import CoverageCounts
from kamerton_quality.coverage_cpp import coverage_cpp, coverage_cpp_input
from kamerton_quality.coverage_evidence import coverage_raw_bindings
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_input

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_VERIFY = {
    "argv": ["verify", "--input", "python=p.json", "--output-root", "out"],
    "expected_exit": 0,
    "id": "coverage_verify",
}


def _row(command_id: str) -> dict[str, object]:
    row: dict[str, object] = {
        "activation_quality_component_id": (
            "cpp_kokkos" if command_id in coverage_cpp_input.CPP_KOKKOS_COMMAND_IDS else "cpp_hip"
        ),
        "argv": ["cmake", command_id],
        "environment_id": "cpp_coverage_child",
        "expected_exit": 0,
        "id": command_id,
        "phase": "before_verify",
    }
    if command_id == "cpp_llvm_cov_json":
        row["stdout_path"] = coverage_cpp.CPP_RAW_PATH
    return row


def _execution() -> dict[str, Any]:
    return {
        "admitted_language_commands": [
            {"activation_quality_component_id": "rust_educational", "id": "rust_llvm_cov_json"},
            *(_row(command_id) for command_id in coverage_cpp_input.CPP_FAMILY_COMMAND_IDS),
        ],
        "shell": False,
    }


def test_should_run_the_eight_cpp_commands_before_verify_when_both_cpp_engines_are_active() -> None:
    # Given: prepared commands ending in verify and a decision declaring the eight C++ commands
    commands = ({"argv": ["erase"], "expected_exit": 0, "id": "python_coverage_erase"}, _VERIFY)
    # When: the C++ collection is added for the atomic two-engine C++ family
    prepared = coverage_cpp_input.with_cpp_commands(commands, _execution(), True, multi_engine=True)
    # Then: the eight commands sit between the earlier ones and verify, which consumes the export
    assert [command["id"] for command in prepared] == [
        "python_coverage_erase",
        *coverage_cpp_input.CPP_FAMILY_COMMAND_IDS,
        "coverage_verify",
    ]
    assert prepared[-1]["argv"] == [
        "verify",
        "--input",
        "python=p.json",
        "--input",
        coverage_cpp_input.CPP_CLI_INPUT,
        "--output-root",
        "out",
    ]
    assert "activation_quality_component_id" not in prepared[1]


def test_should_refuse_single_cpp_hip_profile_when_kokkos_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a C++ command set and an active cpp_hip component without cpp_kokkos
    execution = _execution()
    commands = ({"argv": ["erase"], "expected_exit": 0, "id": "python_coverage_erase"}, _VERIFY)
    monkeypatch.setattr(coverage_rust_input, "active_commands", lambda *_args: (_VERIFY,))
    # When: collector or verify resolves commands with cpp_hip alone
    # Then: single-engine C++ registration is refused rather than selecting an incomplete profile
    with pytest.raises(
        coverage_artifacts.CoverageArtifactError,
        match=r"requires both cpp_hip and cpp_kokkos",
    ):
        coverage_cpp_input.with_cpp_commands(commands, execution, True, multi_engine=False)
    with pytest.raises(CoverageError, match=r"requires both cpp_hip and cpp_kokkos"):
        cli._verify_commands(execution, ("cpp_hip",), ("cpp_hip",), False)


def test_should_leave_the_commands_unchanged_when_cpp_hip_is_inactive() -> None:
    # Given: prepared commands and a decision without any C++ rows
    commands = (_VERIFY,)
    # When: the C++ collection is considered for an inactive component
    prepared = coverage_cpp_input.with_cpp_commands(commands, {"shell": False}, False)
    # Then: nothing is added and verify consumes no C++ input
    assert prepared == commands


def _family_execution() -> dict[str, Any]:
    return {
        "admitted_language_commands": [
            _row(command_id) for command_id in coverage_cpp_input.CPP_FAMILY_COMMAND_IDS
        ],
        "shell": False,
    }


@pytest.mark.parametrize("selector", ("collector", "verify"), ids=["collector", "verify"])
def test_should_merge_both_engines_once_when_the_registered_family_collection_is_selected(
    selector: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the prospective exact eight commands and the existing verify input
    execution = _family_execution()
    # When: the registered two-engine family is prepared
    if selector == "verify":
        monkeypatch.setattr(coverage_rust_input, "active_commands", lambda *_args: (_VERIFY,))
        prepared = cli._verify_commands(
            execution, ("cpp_hip", "cpp_kokkos"), ("cpp_hip", "cpp_kokkos"), False
        )
    else:
        prepared = coverage_cpp_input.with_cpp_commands(
            (_VERIFY,), execution, True, multi_engine=True
        )
    # Then: both engines collect before one merge, one export and one language input
    ids = [row["id"] for row in prepared]
    assert ids == [*coverage_cpp_input.CPP_FAMILY_COMMAND_IDS, "coverage_verify"]
    assert ids.count("cpp_coverage_merge") == ids.count("cpp_llvm_cov_json") == 1
    verify_argv = prepared[-1]["argv"]
    assert isinstance(verify_argv, list)
    assert verify_argv.count(coverage_cpp_input.CPP_CLI_INPUT) == 1
    assert _VERIFY["argv"] == ["verify", "--input", "python=p.json", "--output-root", "out"]


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("partial", id="missing-kokkos-test"),
        pytest.param("order", id="reordered-kokkos-build"),
        pytest.param("duplicate", id="duplicate-merge"),
        pytest.param("activation", id="kokkos-tagged-as-hip"),
    ),
)
def test_should_refuse_incomplete_family_collection_when_kokkos_commands_differ(
    mutation: str,
) -> None:
    # Given: the exact prospective command rows with one admission/order mutation
    execution = _family_execution()
    rows = execution["admitted_language_commands"]
    if mutation == "partial":
        rows.pop(5)
    elif mutation == "order":
        rows[3], rows[4] = rows[4], rows[3]
    elif mutation == "duplicate":
        rows.insert(6, copy.deepcopy(rows[6]))
    elif mutation == "activation":
        rows[3]["activation_quality_component_id"] = "cpp_hip"
    # When: a complete registered family collection is required
    with pytest.raises(coverage_artifacts.CoverageArtifactError):
        # Then: partial, reordered, duplicated or misattributed collections cannot run
        coverage_cpp_input.admitted_commands(execution)


def test_should_refuse_kokkos_collection_when_the_shared_language_is_inactive() -> None:
    # Given: an inactive native language and a purported second engine
    execution = _family_execution()
    # When: Kokkos requests the collection without the admitted HIP family component
    with pytest.raises(coverage_artifacts.CoverageArtifactError, match="active C\\+\\+ coverage"):
        # Then: no collection can replace the current shared language activation
        coverage_cpp_input.with_cpp_commands((_VERIFY,), execution, False, multi_engine=True)


@pytest.mark.parametrize(
    ("index", "field", "value"),
    (
        pytest.param(0, "environment_id", "rust_coverage_child", id="foreign-environment"),
        pytest.param(7, "stdout_path", "build/coverage/cpp/other.json", id="export-path"),
        pytest.param(2, "expected_exit", 1, id="expected-exit"),
        pytest.param(6, "id", "cpp_coverage_merge_again", id="order"),
        pytest.param(1, "extra", True, id="unknown-field"),
    ),
)
def test_should_refuse_the_commands_when_a_cpp_row_differs_from_its_contract(
    index: int, field: str, value: object
) -> None:
    # Given: the eight C++ rows with one field changed
    execution = _execution()
    rows = execution["admitted_language_commands"][1:]
    rows[index][field] = value
    # When: the admitted commands are selected
    with pytest.raises(coverage_artifacts.CoverageArtifactError) as refusal:
        coverage_cpp_input.admitted_commands(execution)
    # Then: preparation refuses before any launch as invalid input
    assert refusal.value.rule_id == "COV001_INVALID_INPUT"


@pytest.mark.parametrize(
    ("active", "expected"),
    (
        pytest.param(False, ("python=p.json", "rust=r.json"), id="inactive"),
        pytest.param(
            True,
            ("python=p.json", "rust=r.json", "cpp=build/coverage/cpp/llvm-cov.json"),
            id="active",
        ),
    ),
)
def test_should_append_the_cpp_input_last_when_verify_inputs_are_expected(
    active: bool, expected: tuple[str, ...]
) -> None:
    # Given: the earlier verify inputs and the C++ activation state
    base = ("python=p.json", "rust=r.json")
    # When: the expected verify input tuple is formed
    observed = coverage_cpp_input.expected_cli_inputs(base, active)
    # Then: the C++ export is the last input exactly when C++ is active
    assert observed == expected


def test_should_carry_every_prior_binding_when_the_cpp_export_is_bound(tmp_path: Path) -> None:
    # Given: bound Python and Rust raws and a newly written C++ export
    for relative in (
        coverage_raw_bindings.PYTHON_RAW_PATH,
        coverage_rust.RUST_RAW_PATH,
        coverage_cpp.CPP_RAW_PATH,
    ):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes(relative.encode())
    prior = coverage_raw_bindings.receipt_raw_binding(tmp_path, False, True)
    # When: the export command's binding is recorded
    bound = coverage_raw_bindings.updated_raw_binding(tmp_path, "cpp_llvm_cov_json", prior)
    # Then: the C++ binding is added beside the unchanged earlier ones
    assert sorted(bound or {}) == ["cpp", "python", "rust"]
    assert bound == coverage_raw_bindings.receipt_raw_binding(
        tmp_path, False, True, False, ("cpp",)
    )


def test_should_refuse_the_cpp_binding_when_an_earlier_raw_changed(tmp_path: Path) -> None:
    # Given: bound Python and Rust raws whose Rust bytes change before the C++ export binds
    for relative in (coverage_raw_bindings.PYTHON_RAW_PATH, coverage_rust.RUST_RAW_PATH):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes(b"first")
    prior = coverage_raw_bindings.receipt_raw_binding(tmp_path, False, True)
    (tmp_path / coverage_rust.RUST_RAW_PATH).write_bytes(b"changed")
    # When: the export command's binding is recorded
    with pytest.raises(coverage_artifacts.CoverageArtifactError, match="changed before C\\+\\+"):
        # Then: the changed earlier raw is refused
        coverage_raw_bindings.updated_raw_binding(tmp_path, "cpp_llvm_cov_json", prior)


def test_should_list_only_this_rounds_profiles_when_the_merge_input_is_written(
    tmp_path: Path,
) -> None:
    # Given: a stale profile from an earlier round, then two profiles this round produced
    profiles = tmp_path / coverage_cpp_input.CPP_PROFILE_DIRECTORY
    profiles.mkdir(parents=True)
    (profiles / "old.profraw").write_bytes(b"stale")
    coverage_cpp_input.clear_stale_profiles(tmp_path)
    for name in ("200-b.profraw", "100-a.profraw"):
        (profiles / name).write_bytes(b"profile")
    # When: the merge input list is written
    listing = coverage_cpp_input.write_profile_list(tmp_path)
    # Then: it names exactly the round's profiles, absolute and sorted
    assert listing.read_text(encoding="utf-8") == "".join(
        f"{(profiles / name).resolve().as_posix()}\n" for name in ("100-a.profraw", "200-b.profraw")
    )


@pytest.mark.parametrize(
    "arrange",
    (
        pytest.param(
            lambda profiles: (profiles / "notes.txt").write_bytes(b"x"), id="foreign-file"
        ),
        pytest.param(lambda profiles: (profiles / "nested.profraw").mkdir(), id="directory"),
    ),
)
def test_should_refuse_to_clear_profiles_when_the_directory_holds_a_foreign_entry(
    tmp_path: Path, arrange: Callable[[Path], object]
) -> None:
    # Given: a raw-profile directory holding something other than regular profiles
    profiles = tmp_path / coverage_cpp_input.CPP_PROFILE_DIRECTORY
    profiles.mkdir(parents=True)
    arrange(profiles)
    # When: the collection starts and clears the previous round's profiles
    with pytest.raises(coverage_cpp.CppStaleRawError) as refusal:
        coverage_cpp_input.clear_stale_profiles(tmp_path)
    # Then: nothing is removed and the stale-raw rule fires
    assert refusal.value.rule_id == "COV001_CPP_STALE_RAW"


def test_should_refuse_the_merge_list_when_the_test_produced_no_profiles(tmp_path: Path) -> None:
    # Given: an empty raw-profile directory after the test command
    (tmp_path / coverage_cpp_input.CPP_PROFILE_DIRECTORY).mkdir(parents=True)
    # When: the merge input list is written
    with pytest.raises(coverage_cpp.CppStaleRawError, match="no usable raw profiles"):
        # Then: an empty collection never reaches the merge
        coverage_cpp_input.write_profile_list(tmp_path)


@pytest.mark.parametrize(
    "mutated_input",
    (
        pytest.param("src/cpp/hip/CMakeLists.txt", id="cmake"),
        pytest.param("src/cpp/.clang-format", id="clang-format"),
        pytest.param(coverage_cpp.CPP_NONREPORTABLE_PATH, id="coverage-manifest"),
    ),
)
def test_should_bind_cmake_inputs_and_the_manifest_when_input_fields_are_formed(
    tmp_path: Path,
    mutated_input: str,
) -> None:
    # Given: a C++ census, CMake inputs and the shared formatting configuration.
    census = coverage_cpp.CppCoverageCensus((), (), (), ())
    for relative in (
        "src/cpp/.clang-format",
        "src/cpp/hip/CMakeLists.txt",
        "src/cpp/hip/tests/runner/probe.cmake",
        "src/cpp/hip/source/runner/build.hpp.in",
        coverage_cpp.CPP_NONREPORTABLE_PATH,
    ):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes(b"input\n")
    # When: the portable input fields are formed and then an input changes
    fields = coverage_cpp_input.input_fields(tmp_path, census)
    (tmp_path / mutated_input).write_bytes(b"changed\n")
    # Then: every configuration input is bound, and either change is a post-bind mutation.
    bound_files: Any = fields["cpp_coverage_input_files"]
    assert [row["path"] for row in bound_files] == [
        "src/cpp/.clang-format",
        "src/cpp/hip/CMakeLists.txt",
        "src/cpp/hip/source/runner/build.hpp.in",
        "src/cpp/hip/tests/runner/probe.cmake",
    ]
    with pytest.raises(coverage_cpp_input.CppCoverageInputBindingError):
        coverage_cpp_input.require_bound_inputs(tmp_path, census, fields)


@pytest.mark.parametrize(
    ("components", "raw_path"),
    (
        pytest.param(("cpp_hip",), None, id="active-without-input"),
        pytest.param((), "build/coverage/cpp/llvm-cov.json", id="inactive-with-input"),
        pytest.param(("cpp_hip",), "build/coverage/cpp/other.json", id="substituted-input"),
    ),
)
def test_should_require_the_exact_input_when_cpp_activation_and_path_disagree(
    tmp_path: Path, components: tuple[str, ...], raw_path: str | None
) -> None:
    # Given: a verification request whose C++ path disagrees with its activation
    request = coverage_cpp_input.CppVerificationInput(
        tmp_path,
        None if raw_path is None else tmp_path / raw_path,
        tmp_path / "ownership.json",
        components,
        (),
        {},
    )
    # When: the C++ raw report is loaded
    with pytest.raises(coverage_cpp_input.CppCoverageInputPathError) as refusal:
        coverage_cpp_input.load_raw_report(request)
    # Then: verification refuses the input as invalid before any parsing
    assert refusal.value.rule_id == "COV001_INVALID_INPUT"


def test_should_name_every_observed_tool_when_the_cpp_identity_is_recorded() -> None:
    # Given: a normalized report, its raw bytes and the observed tool versions
    report = coverage_cpp.CppCoverageReport(
        (), CoverageCounts(1, 2, 1, 2), (("a.cpp", CoverageCounts(1, 2, 1, 2)),)
    )
    versions = {"clang": "AMD clang 23.0.0git abc", "cmake": "4.3.0"}
    # When: the identity rows and observed tool versions are formed
    identities = coverage_cpp_input.with_raw_report_identity({}, b"{}", report, versions)
    observed = coverage_cpp_input.with_observed_tool_versions({"python": "3"}, identities)
    # Then: the C++ row binds its retained name and versions, and observation names each tool
    cpp_row: Any = identities["cpp"]
    assert (cpp_row["retained_name"], cpp_row["tool_versions"]) == ("cpp-llvm-cov.json", versions)
    assert observed == {
        "cpp_clang": "AMD clang 23.0.0git abc",
        "cpp_cmake": "4.3.0",
        "cpp_coverage_adapter": 1,
        "llvm_cpp_coverage_export": "3.1.0",
        "python": "3",
    }
