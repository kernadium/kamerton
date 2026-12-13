"""Fail-closed tests for the NUMERICS-001 pinned_generation_profile verifier (Q9)."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality import cli
from kamerton_quality.decision_contracts.decision_contract_errors import DecisionContractError
from kamerton_quality.decision_contracts.numerics_profile_check import (
    InstalledNumericsProfile,
    probe_installed_numerics_profile,
    validate_numerics_generation_profile,
    validate_numerics_profile_against_observation,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SAMPLE_SHA256 = "a" * 64
_DRIFT_SHA256 = "b" * 64


def _clean_document() -> dict[str, Any]:
    raw = json.loads((_REPOSITORY_ROOT / "spec/decisions/NUMERICS-001.json").read_bytes())
    document = cast(dict[str, Any], raw)
    document["normative_value"]["pinned_generation_profile"].pop("source_identity_sha256", None)
    return document


def _matching_observation(document: dict[str, Any]) -> InstalledNumericsProfile:
    profile = document["normative_value"]["pinned_generation_profile"]
    library = profile["blas_library"]
    return InstalledNumericsProfile(
        implementation="cpython",
        profile_id=profile["profile_id"],
        cpython=profile["cpython"],
        numpy=profile["numpy"],
        pylock_numpy=profile["numpy"],
        quality_lock_numpy=profile["numpy"],
        glibc=profile["glibc"],
        blas_build=profile["blas_build"],
        blas_library_path=library["path"],
        blas_library_byte_count=library["byte_count"],
        blas_library_sha256=library["sha256"],
        blas_runtime=profile["blas_runtime"],
        controls=dict(profile["controls"]),
        dispatch=dict(profile["dispatch"]),
    )


def _document_matching_probe(observed: InstalledNumericsProfile) -> dict[str, Any]:
    document = copy.deepcopy(_clean_document())
    profile = document["normative_value"]["pinned_generation_profile"]
    profile["profile_id"] = observed.profile_id
    profile["cpython"] = observed.cpython
    profile["numpy"] = observed.numpy
    profile["glibc"] = observed.glibc
    profile["blas_build"] = observed.blas_build
    profile["blas_library"] = {
        "byte_count": observed.blas_library_byte_count,
        "path": observed.blas_library_path,
        "sha256": observed.blas_library_sha256,
    }
    profile["blas_runtime"] = observed.blas_runtime
    profile["controls"] = dict(observed.controls)
    profile["dispatch"] = dict(observed.dispatch)
    return document


def test_should_pass_live_probe_when_numerics_profile_matches_installed_files(
    tmp_path: Path,
) -> None:
    # Given: a canonical NUMERICS-001 document whose entries match the live host's installed files,
    # plus a drifted copy with an altered glibc version.
    base_controls = _clean_document()["normative_value"]["pinned_generation_profile"]["controls"]
    host_observed = probe_installed_numerics_profile(_REPOSITORY_ROOT, base_controls)
    document = _document_matching_probe(host_observed)
    decision_path = tmp_path / "NUMERICS-001.json"
    decision_path.write_bytes(rfc8785.dumps(document))
    drifted = copy.deepcopy(document)
    drifted["normative_value"]["pinned_generation_profile"]["glibc"] = "0.0"
    drifted_path = tmp_path / "drifted-NUMERICS-001.json"
    drifted_path.write_bytes(rfc8785.dumps(drifted))
    # When: the real live verifier and CLI probe the installed .venv, OpenBLAS library, and locks.
    observed = validate_numerics_generation_profile(_REPOSITORY_ROOT, decision_path=decision_path)
    exit_code = cli.main(
        [
            "check-numerics-profile",
            "--repository-root",
            str(_REPOSITORY_ROOT),
            "--decision",
            str(decision_path),
        ]
    )
    drift_exit = cli.main(
        [
            "check-numerics-profile",
            "--repository-root",
            str(_REPOSITORY_ROOT),
            "--decision",
            str(drifted_path),
        ]
    )
    # Then: exact match passes on any Linux host and mutated entries fail closed.
    assert observed == host_observed
    assert exit_code == 0
    assert drift_exit == 1


@pytest.mark.parametrize(
    ("extra_key", "extra_value"),
    (
        pytest.param("source_identity_sha256", _SAMPLE_SHA256, id="source-identity-sha256"),
        pytest.param("unchecked_note", "ignored", id="arbitrary-extra-key"),
    ),
)
def test_should_fail_closed_when_profile_contains_an_unchecked_key(
    tmp_path: Path, extra_key: str, extra_value: str
) -> None:
    # Given: a NUMERICS-001 document carrying a profile key that no verifier compares.
    document = _clean_document()
    document["normative_value"]["pinned_generation_profile"][extra_key] = extra_value
    decision_path = tmp_path / "NUMERICS-001.json"
    decision_path.write_bytes(rfc8785.dumps(document))
    # When: the verifier audits the document directly and via CLI.
    with pytest.raises(DecisionContractError) as caught:
        validate_numerics_generation_profile(_REPOSITORY_ROOT, decision_path=decision_path)
    exit_code = cli.main(
        [
            "check-numerics-profile",
            "--repository-root",
            str(_REPOSITORY_ROOT),
            "--decision",
            str(decision_path),
        ]
    )
    # Then: unchecked keys fail closed immediately instead of passing silently.
    assert caught.value.rule_id == "NUMERICS_PROFILE_UNCHECKED_KEY"
    assert extra_key in str(caught.value)
    assert exit_code == 1


@pytest.mark.parametrize(
    ("field", "mutated_value", "expected_fragment"),
    (
        pytest.param("implementation", "pypy", "requires CPython", id="non-cpython"),
        pytest.param("profile_id", "wrong_profile_v0", "profile_id", id="profile-id"),
        pytest.param("cpython", "3.13", "cpython", id="cpython-minor"),
        pytest.param("numpy", "2.5.2", "numpy (installed)", id="installed-numpy"),
        pytest.param("pylock_numpy", "2.5.2", "numpy (pylock.toml)", id="pylock-numpy"),
        pytest.param(
            "quality_lock_numpy", "2.5.2", "numpy (quality.lock.txt)", id="quality-lock-numpy"
        ),
        pytest.param("glibc", "2.43", "glibc", id="glibc-version"),
        pytest.param("blas_build", "OpenBLAS 0.0.0", "blas_build", id="blas-build"),
        pytest.param(
            "blas_library_path", "numpy.libs/libother.so", "blas_library.path", id="blas-lib-path"
        ),
        pytest.param("blas_library_byte_count", 123, "blas_library.byte_count", id="blas-lib-size"),
        pytest.param(
            "blas_library_sha256", _DRIFT_SHA256, "blas_library.sha256", id="blas-lib-sha256"
        ),
        pytest.param("blas_runtime", "scipy-openblas 0.0.0", "blas_runtime", id="blas-runtime"),
    ),
)
def test_should_fail_closed_when_any_scalar_profile_entry_drifts(
    field: str, mutated_value: object, expected_fragment: str
) -> None:
    # Given: a clean NUMERICS-001 document and an installed observation differing in one entry.
    document = _clean_document()
    changes: dict[str, Any] = {field: mutated_value}
    observed = replace(_matching_observation(document), **changes)
    # When: the verifier compares the profile against the drifted observation.
    with pytest.raises(DecisionContractError) as caught:
        validate_numerics_profile_against_observation(document, observed)
    # Then: the drift fails closed and names the exact mismatched field.
    assert caught.value.rule_id == "NUMERICS_PROFILE_DRIFT"
    assert expected_fragment in str(caught.value)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    (
        pytest.param("controls", "OPENBLAS_CORETYPE", "SkylakeX", id="controls-coretype"),
        pytest.param("controls", "OPENBLAS_NUM_THREADS", "2", id="controls-threads"),
        pytest.param("dispatch", "add_float64", "X86_V4", id="dispatch-add"),
        pytest.param("dispatch", "exp_float64", "X86_V2", id="dispatch-exp"),
        pytest.param("dispatch", "log_float64", "X86_V4", id="dispatch-log"),
    ),
)
def test_should_fail_closed_when_controls_or_dispatch_entries_drift(
    section: str, key: str, value: str
) -> None:
    # Given: a clean NUMERICS-001 document and an observation with one mutated map entry.
    document = _clean_document()
    observed = _matching_observation(document)
    if section == "controls":
        mutated_controls = dict(observed.controls)
        mutated_controls[key] = value
        drifted = replace(observed, controls=mutated_controls)
    else:
        mutated_dispatch = dict(observed.dispatch)
        mutated_dispatch[key] = value
        drifted = replace(observed, dispatch=mutated_dispatch)
    # When: the verifier compares the profile against the drifted map.
    with pytest.raises(DecisionContractError) as caught:
        validate_numerics_profile_against_observation(document, drifted)
    # Then: the verifier rejects the drift fail-closed.
    assert caught.value.rule_id == "NUMERICS_PROFILE_DRIFT"
    assert section in str(caught.value)


def test_should_fail_closed_when_required_profile_key_is_missing() -> None:
    # Given: a NUMERICS-001 document missing the required glibc entry.
    document = copy.deepcopy(_clean_document())
    del document["normative_value"]["pinned_generation_profile"]["glibc"]
    observed = _matching_observation(_clean_document())
    # When: the verifier validates the incomplete profile.
    with pytest.raises(DecisionContractError) as caught:
        validate_numerics_profile_against_observation(document, observed)
    # Then: the missing key fails closed under NUMERICS_PROFILE_SCHEMA.
    assert caught.value.rule_id == "NUMERICS_PROFILE_SCHEMA"
    assert "glibc" in str(caught.value)


def test_should_fail_closed_when_repository_lockfile_is_missing(tmp_path: Path) -> None:
    # Given: an empty synthetic repository root lacking suite_authority.py and lockfiles.
    document = _clean_document()
    controls = document["normative_value"]["pinned_generation_profile"]["controls"]
    # When: the live probe attempts to read installed repository files.
    with pytest.raises(DecisionContractError) as caught:
        probe_installed_numerics_profile(tmp_path, controls)
    # Then: missing files fail closed under NUMERICS_PROFILE_FILE.
    assert caught.value.rule_id == "NUMERICS_PROFILE_FILE"


@pytest.mark.parametrize(
    "vector",
    (
        pytest.param("pythonpath", id="spoofed-pythonpath"),
        pytest.param("cwd", id="spoofed-cwd"),
    ),
)
def test_should_ignore_spoofed_pythonpath_or_cwd_when_isolated_probe_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vector: str
) -> None:
    # Given: a clean baseline observation from this host, a spoofed numpy package injected via
    # PYTHONPATH or cwd, and NUMERICS-001 documents for both the clean host and spoofed "9.9.9".
    base_controls = _clean_document()["normative_value"]["pinned_generation_profile"]["controls"]
    baseline = probe_installed_numerics_profile(_REPOSITORY_ROOT, base_controls)
    spoof_root = tmp_path / "spoof_site"
    spoof_pkg = spoof_root / "numpy"
    spoof_pkg.mkdir(parents=True)
    (spoof_pkg / "__init__.py").write_text(
        'raise RuntimeError("spoofed numpy must never be imported under -I")\n',
        encoding="utf-8",
    )
    spoof_dist = spoof_root / "numpy-9.9.9.dist-info"
    spoof_dist.mkdir(parents=True)
    (spoof_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: numpy\nVersion: 9.9.9\n",
        encoding="utf-8",
    )
    if vector == "pythonpath":
        monkeypatch.setenv("PYTHONPATH", str(spoof_root))
    else:
        monkeypatch.chdir(spoof_root)
    clean_doc = _document_matching_probe(baseline)
    clean_path = tmp_path / "clean-NUMERICS-001.json"
    clean_path.write_bytes(rfc8785.dumps(clean_doc))
    spoof_doc = copy.deepcopy(clean_doc)
    spoof_doc["normative_value"]["pinned_generation_profile"]["numpy"] = "9.9.9"
    spoof_path = tmp_path / "spoof-NUMERICS-001.json"
    spoof_path.write_bytes(rfc8785.dumps(spoof_doc))
    # When: the -I -B isolated probe audits both the real host and spoofed profile claims.
    observed = validate_numerics_generation_profile(_REPOSITORY_ROOT, decision_path=clean_path)
    with pytest.raises(DecisionContractError) as caught:
        validate_numerics_generation_profile(_REPOSITORY_ROOT, decision_path=spoof_path)
    # Then: the child probe ignores PYTHONPATH and cwd, matching the clean host observation.
    assert observed == baseline
    assert observed.numpy != "9.9.9"
    assert caught.value.rule_id == "NUMERICS_PROFILE_DRIFT"
    assert "numpy (installed)" in str(caught.value)
