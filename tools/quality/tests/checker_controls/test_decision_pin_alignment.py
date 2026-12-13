"""Align protected decision JSON pins against live code constants and repository files."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_canonical.optimizer.muon.codebook import MUON_CODEBOOK_SHA256
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    DESCRIPTOR_LIMIT_BY_VARIANT,
    MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
)
from kamerton_quality.architecture_policy.canonical_arithmetic import (
    canonical_arithmetic_boundary,
)
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_cpp import coverage_cpp
from kamerton_quality.coverage_dotnet import (
    coverage_dotnet_build_inputs,
    coverage_dotnet_toolchain,
)
from kamerton_quality.coverage_julia import coverage_julia
from kamerton_quality.coverage_rust import coverage_rust_types
from kamerton_quality.dependencies import dependency_runtimes

_ROOT = Path(__file__).resolve().parents[4]
_DECISION_NAMES = ("ARCH-001", "COV-001", "OPT-STATE-001", "PRNG-001", "PROTOCOL-001")
_JULIA_WRITER_SHA_RE = re.compile(r'const\s+COVERAGE_WRITER_SHA256\s*=\s*"([0-9a-f]{64})"')
_JULIA_WRITER_FILE_RE = re.compile(r'joinpath\(dirname\(pathof\(CoverageTools\)\),\s*"([^"]+)"\)')
_PROTO_ROWS = "/normative_value/selftest_binding/roster/common_mandatory_rows"
_OPT_CODEC = "/normative_value/codec_format_layer_all_producers_and_consumers/codebook_payloads"
_OPT_MUON_CB = "/normative_value/muon_hybrid/state/muon_hybrid_blockwise8bit/codebook_payload"
_OPT_MUON_MAX = "/normative_value/muon_hybrid/maximum_encodings_by_variant"

type DecisionMap = Mapping[str, Mapping[str, object]]


def _json_pointer(document: Mapping[str, object], pointer: str) -> object:
    current: object = document
    for token in pointer.strip("/").split("/"):
        if isinstance(current, list):
            current = current[int(token)]
        elif isinstance(current, dict):
            current = current[token]
        else:
            raise AssertionError(f"cannot traverse {pointer!r} at token {token!r}")
    return current


def _mutate_pointer(
    document: dict[str, object], pointer: str, mutated_value: object
) -> dict[str, object]:
    cloned = copy.deepcopy(document)
    tokens = pointer.strip("/").split("/")
    current: object = cloned
    for token in tokens[:-1]:
        current = (
            current[int(token)]
            if isinstance(current, list)
            else cast(dict[str, object], current)[token]
        )
    leaf = tokens[-1]
    if isinstance(current, list):
        current[int(leaf)] = mutated_value
    else:
        cast(dict[str, object], current)[leaf] = mutated_value
    return cloned


def _as_mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise AssertionError(f"{label} must be a mapping")
    return cast(Mapping[str, object], value)


def _as_str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise AssertionError(f"{label} must be a string")
    return value


def _as_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise AssertionError(f"{label} must be an integer")
    return value


def _pylock_package_version(root: Path, package_name: str) -> str:
    lock_data = tomllib.loads((root / "pylock.toml").read_text(encoding="utf-8"))
    packages = lock_data.get("packages")
    if not isinstance(packages, list):
        raise AssertionError("pylock.toml packages table is missing")
    versions = [
        str(entry["version"])
        for entry in packages
        if isinstance(entry, dict) and entry.get("name") == package_name
    ]
    if len(versions) != 1:
        raise AssertionError(f"expected unique pylock.toml pin for {package_name!r}")
    return versions[0]


def _file_bytes_and_sha256(path: Path) -> tuple[int, str]:
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def _packed_hex_codebook_stats(path: Path) -> tuple[int, str, int, str]:
    raw = path.read_bytes()
    words = tuple(int(line, 16) for line in raw.splitlines())
    packed = b"".join(word.to_bytes(4, "little") for word in words)
    return (
        len(raw),
        hashlib.sha256(raw).hexdigest(),
        len(packed),
        hashlib.sha256(packed).hexdigest(),
    )


def _julia_native_lcov_facts(root: Path) -> tuple[str, str]:
    source = (root / "src/julia/Kamerton/native_lcov.jl").read_text(encoding="utf-8")
    sha_match = _JULIA_WRITER_SHA_RE.search(source)
    file_match = _JULIA_WRITER_FILE_RE.search(source)
    if sha_match is None or file_match is None:
        raise AssertionError("native_lcov.jl is missing COVERAGE_WRITER_SHA256 or lcov.jl path")
    # Standard Julia package layout places CoverageTools.jl under src/, so
    # joinpath(dirname(pathof(CoverageTools)), "lcov.jl") resolves to package-relative src/lcov.jl.
    return sha_match.group(1), f"src/{file_match.group(1)}"


def _directory_packages_coverlet_version(root: Path) -> str:
    parsed = ET.fromstring((root / "Directory.Packages.props").read_bytes())
    versions = [
        element.get("Version")
        for element in parsed.iter()
        if element.tag.rsplit("}", 1)[-1] == "PackageVersion"
        and element.get("Include") == "coverlet.msbuild"
    ]
    if len(versions) != 1 or not isinstance(versions[0], str):
        raise AssertionError("Directory.Packages.props coverlet.msbuild pin is missing")
    return versions[0]


def _pinned_cpython_minor() -> str:
    versions = [entry[1] for entry in dependency_runtimes._PINNED_RUNTIMES if entry[0] == "CPython"]
    if len(versions) != 1:
        raise AssertionError("dependency_runtimes CPython pin is missing")
    return versions[0]


def _selftest_initialization_kat_identities(root: Path) -> tuple[int, str, int, str]:
    fixtures_root = root / "tests/conformance/selftest-fixtures"
    manifest = json.loads((fixtures_root / "manifest.json").read_text(encoding="utf-8"))
    init_row = next(
        row for row in manifest["common_rows"] if row["fixture_id"] == "initialization_kat"
    )
    params_sha = str(init_row["comparison"]["expected_sha256"])
    params_path = fixtures_root / "objects/sha256" / params_sha[:2] / params_sha
    params_size, observed_params_sha = _file_bytes_and_sha256(params_path)
    assert observed_params_sha == params_sha
    input_sha = str(init_row["input_sha256"])
    input_doc = json.loads(
        (fixtures_root / "objects/sha256" / input_sha[:2] / input_sha).read_text(encoding="utf-8")
    )
    record_rel = str(input_doc["source_initialization_record"]["path"])
    record_size, record_sha = _file_bytes_and_sha256(fixtures_root / record_rel)
    return params_size, observed_params_sha, record_size, record_sha


def _verify_cov_001_pins(root: Path, cov_doc: Mapping[str, object]) -> None:
    declared_cov = _as_str(
        _json_pointer(cov_doc, "/toolchain/coverage/version"), "coverage version"
    )
    assert declared_cov == _pylock_package_version(root, "coverage")
    synthetic_raw: dict[str, object] = {
        "meta": {"branch_coverage": True, "version": declared_cov},
        "files": {},
    }
    coverage_gate._normalized_python_files(synthetic_raw, (), ())

    assert (
        _json_pointer(cov_doc, "/denominator/cpp/raw_report/format_version")
        == coverage_cpp.CPP_LLVM_EXPORT_VERSION
    )
    assert (
        _json_pointer(cov_doc, "/denominator/julia/llvm_bridge/raw_report/format_version")
        == coverage_cpp.CPP_LLVM_EXPORT_VERSION
    )
    assert (
        _json_pointer(cov_doc, "/denominator/rust/raw_report/format_version")
        == coverage_rust_types.RUST_LLVM_EXPORT_VERSION
    )

    writer_sha, writer_package_file = _julia_native_lcov_facts(root)
    limitation_sha = coverage_julia.JULIA_LINE_LIMITATION["lcov_writer_sha256"]
    assert _json_pointer(cov_doc, "/denominator/julia/limitation/lcov_writer_sha256") == writer_sha
    assert _json_pointer(cov_doc, "/denominator/julia/limitation/lcov_writer_sha256") == (
        limitation_sha
    )
    assert _json_pointer(cov_doc, "/toolchain/julia/writer_source/sha256") == writer_sha
    writer_file = _as_str(
        _json_pointer(cov_doc, "/toolchain/julia/writer_source/package_file"),
        "julia writer package_file",
    )
    assert writer_file == writer_package_file


def _verify_cov_001_dotnet_and_python_pins(root: Path, cov_doc: Mapping[str, object]) -> None:
    coverlet_version = _as_str(
        _json_pointer(cov_doc, "/toolchain/coverlet_msbuild/version"), "coverlet version"
    )
    assert coverlet_version == coverage_dotnet_toolchain.COVERLET_MSBUILD_VERSION
    assert coverlet_version == _directory_packages_coverlet_version(root)
    assert (
        _json_pointer(cov_doc, "/toolchain/coverlet_msbuild/artifact")
        == _json_pointer(cov_doc, "/execution/artifact_staging/identity/artifact")
        == coverage_dotnet_toolchain._COVERLET_ARTIFACT
    )
    assert (
        _json_pointer(cov_doc, "/toolchain/coverlet_msbuild/byte_count")
        == _json_pointer(cov_doc, "/execution/artifact_staging/identity/byte_count")
        == coverage_dotnet_toolchain._COVERLET_BYTE_COUNT
    )
    assert (
        _json_pointer(cov_doc, "/toolchain/coverlet_msbuild/sha256")
        == _json_pointer(cov_doc, "/execution/artifact_staging/identity/sha256")
        == coverage_dotnet_toolchain._COVERLET_SHA256
    )

    dotnet_sdk = _as_str(_json_pointer(cov_doc, "/toolchain/dotnet/sdk_version"), "dotnet sdk")
    global_sdk = json.loads((root / "global.json").read_text(encoding="utf-8"))["sdk"]["version"]
    assert dotnet_sdk == global_sdk
    assert dotnet_sdk == coverage_dotnet_build_inputs.RUNTIME_REQUIREMENTS["dotnet_version"]
    assert dotnet_sdk == coverage_dotnet_build_inputs.RUNTIME_REQUIREMENTS["netcore_sdk_version"]

    python_minor = _as_str(_json_pointer(cov_doc, "/toolchain/python/version"), "python version")
    assert python_minor == (root / ".python-version").read_text(encoding="utf-8").strip()
    assert python_minor == _pinned_cpython_minor()


def _verify_prng_and_protocol_pins(
    root: Path, prng_doc: Mapping[str, object], protocol_doc: Mapping[str, object]
) -> None:
    kat_identity = _as_mapping(
        _json_pointer(prng_doc, "/normative_value/normal_conversion/strict_math_kat_identity"),
        "strict_math_kat_identity",
    )
    live_bytes, live_sha = _file_bytes_and_sha256(
        root / _as_str(kat_identity["path"], "strict_math path")
    )
    assert _as_int(kat_identity["byte_count"], "strict_math byte_count") == live_bytes
    assert _as_str(kat_identity["sha256"], "strict_math sha256") == live_sha

    normal_input = _as_str(
        _json_pointer(protocol_doc, f"{_PROTO_ROWS}/normal_random_numbers_kat/input"),
        "PROTOCOL normal_random_numbers_kat input",
    )
    assert f"{live_bytes} bytes with SHA-256 {live_sha}" in normal_input

    init_input = _as_str(
        _json_pointer(protocol_doc, f"{_PROTO_ROWS}/initialization_kat/input"),
        "PROTOCOL initialization_kat input",
    )
    params_size, params_sha, record_size, record_sha = _selftest_initialization_kat_identities(root)
    assert (
        f"{params_size}-byte FP32 initial_parameters TensorPack, SHA-256 {params_sha}" in init_input
    )
    assert f"{record_size}-byte initialization record, SHA-256 {record_sha}" in init_input


def _verify_opt_state_maximal_record(
    known_answer: Mapping[str, object], payload_field: str, expected_bound: int
) -> None:
    canonical = rfc8785.dumps(cast(Any, known_answer[payload_field]))
    assert _as_int(known_answer["canonical_utf8_byte_count"], "canonical bytes") == len(canonical)
    assert len(canonical) == expected_bound
    assert (
        _as_str(known_answer["canonical_sha256"], "canonical sha256")
        == hashlib.sha256(canonical).hexdigest()
    )


def _verify_opt_state_codebooks(root: Path, opt_doc: Mapping[str, object]) -> None:
    unsigned_prov = _as_mapping(
        _json_pointer(opt_doc, f"{_OPT_CODEC}/unsigned_construction_provenance"),
        "unsigned_construction_provenance",
    )
    _, _, _, unsigned_packed_sha = _packed_hex_codebook_stats(
        root / _as_str(unsigned_prov["text"], "unsigned provenance text")
    )
    assert _as_str(unsigned_prov["payload_sha256"], "unsigned sha256") == unsigned_packed_sha

    muon_cb = _as_mapping(_json_pointer(opt_doc, _OPT_MUON_CB), "muon codebook_payload")
    text_bytes, text_sha, packed_bytes, packed_sha = _packed_hex_codebook_stats(
        root / _as_str(muon_cb["text"], "muon codebook text")
    )
    assert _as_int(muon_cb["text_bytes"], "muon text_bytes") == text_bytes
    assert _as_str(muon_cb["text_sha256"], "muon text_sha256") == text_sha == MUON_CODEBOOK_SHA256
    assert _as_int(muon_cb["packed_bytes"], "muon packed_bytes") == packed_bytes
    assert _as_str(muon_cb["packed_sha256"], "muon packed_sha256") == packed_sha


def _verify_opt_state_maximal_bounds(opt_doc: Mapping[str, object]) -> None:
    compat_ptr = "/normative_value/state/compatibility_projection"
    compat_max = _as_int(
        _json_pointer(opt_doc, f"{compat_ptr}/maximum_canonical_utf8_byte_count"), "compat max"
    )
    _verify_opt_state_maximal_record(
        _as_mapping(_json_pointer(opt_doc, f"{compat_ptr}/maximal_encoding_known_answer"), "kat"),
        "record",
        compat_max,
    )
    desc_ptr = "/normative_value/state/descriptor"
    desc_max = _as_int(
        _json_pointer(opt_doc, f"{desc_ptr}/maximum_canonical_utf8_byte_count"), "descriptor max"
    )
    assert desc_max == DESCRIPTOR_LIMIT_BY_VARIANT["adamw32"]
    assert desc_max == DESCRIPTOR_LIMIT_BY_VARIANT["hybrid_blockwise_adamw8bit"]
    _verify_opt_state_maximal_record(
        _as_mapping(_json_pointer(opt_doc, f"{desc_ptr}/maximal_encoding_known_answer"), "kat"),
        "descriptor",
        desc_max,
    )
    for variant in ("muon_hybrid32", "muon_hybrid_blockwise8bit"):
        base = f"{_OPT_MUON_MAX}/{variant}"
        var_compat = _as_int(
            _json_pointer(opt_doc, f"{base}/compatibility_maximum_canonical_utf8_byte_count"),
            f"{variant} compat max",
        )
        _verify_opt_state_maximal_record(
            _as_mapping(_json_pointer(opt_doc, f"{base}/maximal_compatibility_known_answer"), "c"),
            "record",
            var_compat,
        )
        var_desc = _as_int(
            _json_pointer(opt_doc, f"{base}/descriptor_maximum_canonical_utf8_byte_count"),
            f"{variant} desc max",
        )
        assert var_desc == DESCRIPTOR_LIMIT_BY_VARIANT[variant]
        _verify_opt_state_maximal_record(
            _as_mapping(_json_pointer(opt_doc, f"{base}/maximal_descriptor_known_answer"), "d"),
            "descriptor",
            var_desc,
        )
    q8_desc_ptr = (
        f"{_OPT_MUON_MAX}/muon_hybrid_blockwise8bit/descriptor_maximum_canonical_utf8_byte_count"
    )
    assert _as_int(_json_pointer(opt_doc, q8_desc_ptr), "q8 max") == (
        MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT
    )


def _verify_arch_001_pins(root: Path, arch_doc: Mapping[str, object]) -> None:
    arch_normative = _as_mapping(arch_doc["normative_value"], "ARCH-001 normative_value")
    canonical_arithmetic_boundary(arch_normative, error_type=ValueError)
    mpmath_ptr = "/normative_value/canonical_reference_binary32_boundary/external_version"
    assert _as_str(_json_pointer(arch_doc, mpmath_ptr), "ARCH-001 mpmath") == (
        _pylock_package_version(root, "mpmath")
    )


def verify_decision_pin_alignment(root: Path, decisions: DecisionMap) -> None:
    """Verify every code-constant and file-bound decision pin against live repository truth."""
    _verify_cov_001_pins(root, decisions["COV-001"])
    _verify_cov_001_dotnet_and_python_pins(root, decisions["COV-001"])
    _verify_prng_and_protocol_pins(root, decisions["PRNG-001"], decisions["PROTOCOL-001"])
    _verify_opt_state_codebooks(root, decisions["OPT-STATE-001"])
    _verify_opt_state_maximal_bounds(decisions["OPT-STATE-001"])
    _verify_arch_001_pins(root, decisions["ARCH-001"])


def _load_repository_decisions(root: Path) -> dict[str, dict[str, object]]:
    return {
        name: cast(
            dict[str, object],
            json.loads((root / f"spec/decisions/{name}.json").read_text(encoding="utf-8")),
        )
        for name in _DECISION_NAMES
    }


_RULE_MUTATION_CASES: tuple[tuple[str, str, object], ...] = (
    ("COV-001", "/toolchain/coverage/version", "0.0.0"),
    ("COV-001", "/denominator/cpp/raw_report/format_version", "9.9.9"),
    ("COV-001", "/denominator/julia/llvm_bridge/raw_report/format_version", "9.9.9"),
    ("COV-001", "/denominator/rust/raw_report/format_version", "9.9.9"),
    ("COV-001", "/denominator/julia/limitation/lcov_writer_sha256", "0" * 64),
    ("COV-001", "/toolchain/julia/writer_source/sha256", "0" * 64),
    ("COV-001", "/toolchain/julia/writer_source/package_file", "src/other.jl"),
    ("COV-001", "/toolchain/julia/writer_source/package_file", "wrong-directory/lcov.jl"),
    ("COV-001", "/toolchain/coverlet_msbuild/version", "0.0.0"),
    ("COV-001", "/toolchain/coverlet_msbuild/artifact", "coverlet.other.nupkg"),
    ("COV-001", "/toolchain/coverlet_msbuild/byte_count", 1),
    ("COV-001", "/toolchain/coverlet_msbuild/sha256", "0" * 64),
    ("COV-001", "/toolchain/dotnet/sdk_version", "0.0.0"),
    ("COV-001", "/toolchain/python/version", "3.0"),
    ("PRNG-001", "/normative_value/normal_conversion/strict_math_kat_identity/byte_count", 1),
    ("PRNG-001", "/normative_value/normal_conversion/strict_math_kat_identity/sha256", "0" * 64),
    ("PROTOCOL-001", f"{_PROTO_ROWS}/normal_random_numbers_kat/input", "tampered strict-math"),
    ("PROTOCOL-001", f"{_PROTO_ROWS}/initialization_kat/input", "tampered initialization"),
    ("OPT-STATE-001", f"{_OPT_CODEC}/unsigned_construction_provenance/payload_sha256", "0" * 64),
    ("OPT-STATE-001", f"{_OPT_MUON_CB}/text_bytes", 1),
    ("OPT-STATE-001", f"{_OPT_MUON_CB}/text_sha256", "0" * 64),
    ("OPT-STATE-001", f"{_OPT_MUON_CB}/packed_bytes", 1),
    ("OPT-STATE-001", f"{_OPT_MUON_CB}/packed_sha256", "0" * 64),
    (
        "OPT-STATE-001",
        "/normative_value/state/compatibility_projection/maximum_canonical_utf8_byte_count",
        1,
    ),
    (
        "OPT-STATE-001",
        "/normative_value/state/compatibility_projection/maximal_encoding_known_answer/canonical_sha256",
        "0" * 64,
    ),
    ("OPT-STATE-001", "/normative_value/state/descriptor/maximum_canonical_utf8_byte_count", 1),
    (
        "OPT-STATE-001",
        "/normative_value/state/descriptor/maximal_encoding_known_answer/canonical_sha256",
        "0" * 64,
    ),
    (
        "OPT-STATE-001",
        f"{_OPT_MUON_MAX}/muon_hybrid32/compatibility_maximum_canonical_utf8_byte_count",
        1,
    ),
    (
        "OPT-STATE-001",
        f"{_OPT_MUON_MAX}/muon_hybrid32/maximal_compatibility_known_answer/canonical_sha256",
        "0" * 64,
    ),
    (
        "OPT-STATE-001",
        f"{_OPT_MUON_MAX}/muon_hybrid32/descriptor_maximum_canonical_utf8_byte_count",
        1,
    ),
    (
        "OPT-STATE-001",
        f"{_OPT_MUON_MAX}/muon_hybrid32/maximal_descriptor_known_answer/canonical_sha256",
        "0" * 64,
    ),
    (
        "OPT-STATE-001",
        f"{_OPT_MUON_MAX}/muon_hybrid_blockwise8bit/compatibility_maximum_canonical_utf8_byte_count",
        1,
    ),
    (
        "OPT-STATE-001",
        f"{_OPT_MUON_MAX}/muon_hybrid_blockwise8bit/maximal_compatibility_known_answer/canonical_sha256",
        "0" * 64,
    ),
    (
        "OPT-STATE-001",
        f"{_OPT_MUON_MAX}/muon_hybrid_blockwise8bit/descriptor_maximum_canonical_utf8_byte_count",
        1,
    ),
    (
        "OPT-STATE-001",
        f"{_OPT_MUON_MAX}/muon_hybrid_blockwise8bit/maximal_descriptor_known_answer/canonical_sha256",
        "0" * 64,
    ),
    (
        "ARCH-001",
        "/normative_value/canonical_reference_binary32_boundary/external_version",
        "0.0.0",
    ),
)


def test_should_align_all_decision_pins_when_verified_against_live_repository() -> None:
    # Given: the live protected decision files and repository assets.
    decisions = _load_repository_decisions(_ROOT)
    # When: every code-constant and file-bound pin is verified against live repository truth.
    # Then: every aligned pin matches without error.
    verify_decision_pin_alignment(_ROOT, decisions)


@pytest.mark.parametrize(
    ("decision_name", "pointer", "mutated_value"),
    _RULE_MUTATION_CASES,
    ids=(
        "cov-coverage-version", "cov-cpp-format", "cov-julia-format", "cov-rust-format",
        "cov-julia-limitation-sha", "cov-julia-writer-sha", "cov-julia-writer-file",
        "cov-julia-writer-dir", "cov-coverlet-version", "cov-coverlet-artifact",
        "cov-coverlet-bytes", "cov-coverlet-sha", "cov-dotnet-sdk-version", "cov-python-version",
        "prng-strict-math-bytes", "prng-strict-math-sha", "proto-normal-kat-input",
        "proto-init-kat-input", "opt-unsigned-prov-sha", "opt-muon-cb-text-bytes",
        "opt-muon-cb-text-sha", "opt-muon-cb-packed-bytes", "opt-muon-cb-packed-sha",
        "opt-compat-max-bytes", "opt-compat-max-sha", "opt-desc-max-bytes", "opt-desc-max-sha",
        "opt-muon32-compat-bytes", "opt-muon32-compat-sha", "opt-muon32-desc-bytes",
        "opt-muon32-desc-sha", "opt-muon8-compat-bytes", "opt-muon8-compat-sha",
        "opt-muon8-desc-bytes", "opt-muon8-desc-sha", "arch-mpmath-version",
    ),
)  # fmt: skip
def test_should_reject_rule_only_drift_when_decision_pin_is_mutated(
    decision_name: str, pointer: str, mutated_value: object
) -> None:
    # Given: live repository files with exactly one decision JSON pin mutated in memory.
    decisions = _load_repository_decisions(_ROOT)
    mutated = {
        **decisions,
        decision_name: _mutate_pointer(decisions[decision_name], pointer, mutated_value),
    }
    # When: the alignment verifier compares the mutated decision against live truth.
    # Then: rule-only drift is refused.
    with pytest.raises((AssertionError, ValueError)):
        verify_decision_pin_alignment(_ROOT, mutated)


def test_should_reject_target_only_drift_when_code_or_corpus_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: unchanged live decision files paired with drifted code constants and drifted files.
    decisions = _load_repository_decisions(_ROOT)
    monkeypatch.setattr(coverage_cpp, "CPP_LLVM_EXPORT_VERSION", "9.9.9")
    # When: unchanged decisions are compared against the drifted constant and tampered corpus.
    with pytest.raises(AssertionError):
        verify_decision_pin_alignment(_ROOT, decisions)

    # Restore the constant and stage a tampered strict-math corpus copy for file-only drift.
    monkeypatch.undo()
    tampered_corpus = (
        tmp_path / "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json"
    )
    tampered_corpus.parent.mkdir(parents=True)
    tampered_corpus.write_bytes(b"tampered")
    # Then: both constant-only and file-only target drift raise AssertionError.
    with pytest.raises(AssertionError):
        _verify_prng_and_protocol_pins(tmp_path, decisions["PRNG-001"], decisions["PROTOCOL-001"])
