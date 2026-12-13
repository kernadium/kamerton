"""Real compiler read-set controls and retained native source-evidence replay."""

from __future__ import annotations

import json
import shutil
import traceback
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.compiler_inputs.cpp import (
    retain_compiler_receipt,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue
from kamerton_benchmark.runtime.source_binding import capture_source_binding, verify_source_binding
from kamerton_smoke.cpp_dependency_inputs import dependency_arguments, dependency_paths
from kamerton_smoke.cpp_module_inputs import response_inputs, verify_response_inputs
from kamerton_smoke.cpp_receipt_inputs import encode_receipt
from kamerton_smoke.cpp_source_inputs import (
    RECEIPT_NAME,
    receipt_paths,
    write_compiler_metadata,
)
from kamerton_smoke.source_inputs import SourceInputError, verified_input_tree
from sources.test_source_input_tree import _git, source_repository

from compiler_inputs.cpp_compiler_fixture import BUILD as _BUILD
from compiler_inputs.cpp_compiler_fixture import HEADER as _HEADER
from compiler_inputs.cpp_compiler_fixture import configure_native as _configure
from compiler_inputs.cpp_compiler_fixture import prepare_native_repository
from compiler_inputs.cpp_compiler_fixture import receipt as _receipt

__all__ = ["source_repository"]


def _refusal_cause(error: BaseException) -> str:
    return "".join(traceback.format_exception(error))


@pytest.fixture
def native_repository(source_repository: Path) -> Path:
    return prepare_native_repository(source_repository)


def test_should_bind_transitive_headers_when_real_compiler_discovers_its_inputs(
    native_repository: Path,
) -> None:
    # Given: a configured native target, one included header and an unused neighbor.
    root = native_repository
    receipt = _receipt(root)
    # When: the benchmark observes the exact compiler-derived native input tree.
    binding = capture_source_binding(root, "cpp_hip")
    # Then: compiler inclusion, not the directory/configure header union, sets the closure.
    assert binding["source_input_paths"] == list(receipt_paths(receipt))
    assert _HEADER in binding["source_input_paths"]
    assert "src/cpp/hip/unused.hpp" not in binding["source_input_paths"]
    assert binding["source_tree"] == receipt["source_tree"]
    assert "compiler_identity" in cast(list[dict[str, object]], receipt["translation_units"])[0]


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("missing-receipt", id="missing-receipt"),
        pytest.param("dirty-header", id="dirty-header"),
        pytest.param("index-header", id="index-header"),
        pytest.param("symlink-header", id="symlink-header"),
        pytest.param("deleted-header", id="deleted-header"),
        pytest.param("mode-header", id="mode-header"),
        pytest.param("command", id="stale-compiler-command"),
        pytest.param("foreign-engine", id="foreign-engine"),
    ],
)
def test_should_refuse_source_capture_when_native_build_evidence_is_missing_or_stale(
    native_repository: Path, defect: str
) -> None:
    # Given: real compiler-derived evidence from a clean committed tiny target.
    root = native_repository
    header = root / _HEADER
    # When: one input or the producing command changes without new native evidence.
    if defect == "missing-receipt":
        (root / _BUILD / RECEIPT_NAME).unlink()
    elif defect in {"dirty-header", "index-header"}:
        header.write_text("inline constexpr int answer = 43;\n")
        if defect == "index-header":
            _git(root, "add", _HEADER)
            assert _git(root, "diff", "--cached", "--name-only") == _HEADER
    elif defect == "symlink-header":
        header.unlink()
        header.symlink_to("unused.hpp")
    elif defect == "deleted-header":
        header.unlink()
    elif defect == "mode-header":
        header.chmod(0o755)
    elif defect == "command":
        (root / _BUILD / "compile_commands.json").write_text("[]\n")
    else:
        receipt = _receipt(root)
        receipt["engine_id"] = "cpp_kokkos"
        (root / _BUILD / RECEIPT_NAME).write_text(json.dumps(encode_receipt(receipt)))
    # Then: no stale/missing/foreign producer becomes a source-bound benchmark.
    with pytest.raises(BenchmarkError) as caught:
        capture_source_binding(root, "cpp_hip")
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    reasons = {
        "missing-receipt": "No such file",
        "dirty-header": "exact commit",
        "index-header": "consumed-input Git object query failed",
        "symlink-header": "symlink",
        "deleted-header": "unavailable",
        "mode-header": "exact commit",
        "command": "compile command database changed",
        "foreign-engine": "another engine",
    }
    assert reasons[defect] in _refusal_cause(caught.value)


def _retained(root: Path, destination: Path) -> JsonObject:
    binding = capture_source_binding(root, "cpp_hip")
    runtime: list[JsonValue] = []
    retain_compiler_receipt(root, "cpp_hip", runtime)
    binding["runtime_inputs"] = runtime
    path = _BUILD / RECEIPT_NAME
    (destination / path).parent.mkdir(parents=True)
    shutil.copyfile(root / path, destination / path)
    return binding


def test_should_keep_native_binding_when_only_committed_documentation_changes(
    native_repository: Path,
) -> None:
    # Given: actual compiler evidence bound to the original consumed source subset.
    root = native_repository
    original = capture_source_binding(root, "cpp_hip")
    # When: an unrelated committed document changes the enclosing repository tree.
    (root / "README.md").write_text("not a compiler input\n")
    _git(root, "add", "README.md")
    _git(root, "commit", "-m", "unconsumed documentation")
    # Then: capture keeps its exact native subset, not the private whole-repository commit.
    assert capture_source_binding(root, "cpp_hip") == original


def test_should_replay_original_native_evidence_when_current_headers_and_receipt_change(
    native_repository: Path, tmp_path: Path
) -> None:
    # Given: original native dependency evidence retained with authenticated payload identity.
    root = native_repository
    retained = tmp_path / "retained"
    binding = _retained(root, retained)
    # When: the current checkout has a new committed header and no old native receipt.
    (root / _HEADER).write_text("inline constexpr int answer = 43;\n")
    _git(root, "add", _HEADER)
    _git(root, "commit", "-m", "successor native input")
    (root / _BUILD / RECEIPT_NAME).unlink()
    verify_source_binding(root, retained, "cpp_hip", binding)
    # Then: retained replay resolves original bytes and does not borrow the current build.
    assert (
        binding["source_tree"] != verified_input_tree(root, receipt_paths(_receipt(retained))).tree
    )


def test_should_reject_an_omitted_required_header_when_claimed_source_tree_is_self_consistent(
    native_repository: Path, tmp_path: Path
) -> None:
    # Given: actual retained compiler evidence requires the included transitive header.
    root = native_repository
    retained = tmp_path / "retained"
    binding = _retained(root, retained)
    paths = tuple(path for path in receipt_paths(_receipt(root)) if path != _HEADER)
    # When: a caller constructs a perfectly valid smaller Git tree and matching path list.
    binding["source_tree"] = verified_input_tree(root, paths).tree
    binding["source_input_paths"] = list(paths)
    # Then: the native build receipt, not internal subset consistency, rejects the omission.
    with pytest.raises(BenchmarkError) as caught:
        verify_source_binding(root, retained, "cpp_hip", binding)
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    assert "claimed source tree differ" in _refusal_cause(caught.value)


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("payload", id="receipt-payload"),
        pytest.param("reference", id="receipt-reference"),
        pytest.param("census", id="dependency-census"),
    ],
)
def test_should_reject_changed_native_evidence_when_replay_authenticates_its_receipt(
    native_repository: Path, tmp_path: Path, defect: str
) -> None:
    # Given: captured native evidence and its exact payload reference.
    root = native_repository
    retained = tmp_path / "retained"
    binding = _retained(root, retained)
    # When: a receipt, identity reference or per-TU dependency denominator is altered.
    if defect == "payload":
        (retained / _BUILD / RECEIPT_NAME).write_text("{}")
    elif defect == "reference":
        binding["runtime_inputs"] = []
    else:
        receipt = deepcopy(_receipt(root))
        receipt["translation_units"] = []
        with pytest.raises(SourceInputError, match="empty input denominator"):
            receipt_paths(receipt)
        return
    # Then: changed/missing native evidence cannot certify the original claimed input tree.
    with pytest.raises(BenchmarkError) as caught:
        verify_source_binding(root, root if defect == "reference" else retained, "cpp_hip", binding)
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    assert ("receipt differs" if defect == "payload" else "receipt is absent") in _refusal_cause(
        caught.value
    )


def test_should_preserve_compile_options_when_dependency_mode_replaces_codegen_outputs() -> None:
    # Given: actual compiler options include a macro and output/dependency bookkeeping.
    arguments = (
        "/compiler/clang++",
        "-DVALUE=42",
        "-x",
        "hip",
        "-MD",
        "-MT",
        "old",
        "-MF",
        "old.d",
        "-o",
        "old.o",
        "-c",
        "input.cpp",
    )
    # When: only code-generation and dependency-output options are replaced.
    observed = dependency_arguments(arguments)
    # Then: language, macro and source options reach the same compiler dependency invocation.
    assert observed == (
        "/compiler/clang++",
        "-DVALUE=42",
        "-x",
        "hip",
        "input.cpp",
        "-M",
        "-MT",
        "kamerton-inputs",
    )


def test_should_join_host_and_device_dependencies_when_hip_emits_two_make_rules(
    tmp_path: Path,
) -> None:
    # Given: host and device compiler rules with an escaped space and continuation.
    output = (
        "kamerton-inputs: source.cpp first\\ header.hpp "
        + "\\\n"
        + " second.hpp\nkamerton-inputs: source.cpp device.hpp\n"
    )
    # When: the actual Make-style dependency output is decoded.
    observed = dependency_paths(output, tmp_path)
    # Then: neither a second device rule nor an escaped header is lost.
    assert tmp_path / "first header.hpp" in observed
    assert tmp_path / "second.hpp" in observed
    assert tmp_path / "device.hpp" in observed


@pytest.fixture
def module_repository(native_repository: Path) -> Path:
    root = native_repository
    project = root / "src/cpp/hip/CMakeLists.txt"
    project.write_text(
        project.read_text() + "set_property(TARGET control PROPERTY CXX_STANDARD 26)\n"
    )
    _git(root, "add", "src/cpp/hip/CMakeLists.txt")
    _git(root, "commit", "-m", "actual CMake CXX26 module scanning")
    _configure(root)
    write_compiler_metadata(
        root, root / _BUILD, "cpp_hip", root / _BUILD / "producer-input-paths.txt"
    )
    return root


def test_should_bind_real_module_response_bytes_when_cmake_emits_cpp26_dependency_scans(
    module_repository: Path,
) -> None:
    # Given: real CMake-generated clang scan and module-map recipes, not an empty-file substitute.
    root = module_repository
    receipt = _receipt(root)
    units = cast(list[dict[str, object]], receipt["translation_units"])
    # When: producer source capture consumes the actual generated module response inputs.
    binding = capture_source_binding(root, "cpp_hip")
    # Then: every response byte is retained and its real scanner invocation is recorded.
    assert binding["source_tree"] == receipt["source_tree"]
    assert units and all(unit["response_inputs"] for unit in units)
    for unit in units:
        verify_response_inputs(unit["response_inputs"], live=True)
        assert "clang-scan-deps" in cast(list[str], unit["dependency_command"])[0]


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("changed", id="changed-map"),
        pytest.param("missing", id="missing-map"),
        pytest.param("omitted", id="omitted-response-evidence"),
    ],
)
def test_should_refuse_live_source_when_a_generated_module_map_changes_after_discovery(
    module_repository: Path,
    defect: str,
) -> None:
    # Given: an actual map identity bound into the native compiler-input receipt.
    root = module_repository
    receipt = _receipt(root)
    unit = cast(list[dict[str, object]], receipt["translation_units"])[0]
    response = cast(list[dict[str, object]], unit["response_inputs"])[0]
    path = Path(cast(str, response["path"]))
    # When: the actual compiler response is replaced or disappears, with source unchanged.
    if defect == "changed":
        path.write_text("-DUNRECORDED=1\n")
    elif defect == "missing":
        path.unlink()
    else:
        unit["response_inputs"] = []
        (root / _BUILD / RECEIPT_NAME).write_text(json.dumps(encode_receipt(receipt)))
    # Then: missing is not empty and changed flags cannot retain the old source claim.
    with pytest.raises(BenchmarkError) as caught:
        capture_source_binding(root, "cpp_hip")
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    expected = {
        "changed": "response input changed",
        "missing": "No such file",
        "omitted": "omits a compiler input operand",
    }
    assert expected[defect] in _refusal_cause(caught.value)


def test_should_replay_original_map_bytes_when_current_generated_responses_are_absent(
    module_repository: Path,
    tmp_path: Path,
) -> None:
    # Given: captured native evidence includes its original module response bytes.
    root = module_repository
    retained = tmp_path / "retained-modules"
    binding = _retained(root, retained)
    unit = cast(list[dict[str, object]], _receipt(root)["translation_units"])[0]
    response = cast(list[dict[str, object]], unit["response_inputs"])[0]
    # When: generated files in today's build tree are absent.
    Path(cast(str, response["path"])).unlink()
    verify_source_binding(root, retained, "cpp_hip", binding)
    # Then: replay uses authenticated old bytes, not the current build or invented empty data.
    assert binding["source_tree"] == _receipt(retained)["source_tree"]


def test_should_preserve_response_bytes_when_the_native_compiler_consumes_a_real_file(
    tmp_path: Path,
) -> None:
    # Given: a real response with significant original whitespace and quoted options.
    path = tmp_path / "flags.rsp"
    contents = '  -DVALUE="two words"\n'
    path.write_text(contents)
    # When: the producer records inputs without rewriting or dropping the response operand.
    records = response_inputs(["/compiler", "@flags.rsp"], tmp_path)
    verify_response_inputs(records, live=True)
    # Then: retained evidence contains exact bytes and remains replayable after the file is gone.
    assert records[0]["contents"] == contents
    path.unlink()
    verify_response_inputs(records, live=False)


def test_should_refuse_nested_response_inputs_when_their_dependency_semantics_are_unresolved(
    tmp_path: Path,
) -> None:
    # Given: a response includes another file rather than only compiler option values.
    (tmp_path / "flags.rsp").write_text("@nested.rsp\n")
    # When: the producer encounters a response shape it cannot completely discover.
    # Then: it refuses instead of substituting an empty expansion or omitting that input.
    with pytest.raises(SourceInputError, match="nested compiler response"):
        response_inputs(["/compiler", "@flags.rsp"], tmp_path)
