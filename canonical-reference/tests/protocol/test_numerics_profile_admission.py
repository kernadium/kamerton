"""Focused boundaries for the committed NUMERICS CPython generation profile."""

import sys
from pathlib import Path

import pytest
import rfc8785
from pytest import MonkeyPatch

import kamerton_canonical.runner.suite.numerics_profile_admission as admission_module
from kamerton_canonical.errors import CanonicalReferenceError
from tests.suite.suite_authority_test_support import (
    REFERENCE_REVISION,
    attestation_payload,
    build_test_generation_identity,
    install_in_memory_committed_source,
)
from tests.suite.suite_authority_test_support import source_root as make_source_root


class WhenCommittedCpythonPinIsEnforced:
    @staticmethod
    def _write_numerics(root: Path, version: str) -> None:
        path = root / "spec" / "decisions" / "NUMERICS-001.json"
        path.write_bytes(
            rfc8785.dumps(
                {
                    "decision_id": "NUMERICS-001",
                    "normative_value": {"pinned_generation_profile": {"cpython": version}},
                    "revision": 1,
                }
            )
        )

    @pytest.mark.parametrize(
        "observed_patch",
        [8, 10, 99],
        ids=("patch-8", "patch-10", "patch-99"),
    )
    def should_admit_every_patch_of_the_committed_cpython_minor_version(
        self, tmp_path: Path, monkeypatch: MonkeyPatch, observed_patch: int
    ) -> None:
        # Given: committed authority pins CPython 3.14 and the process runs some 3.14 patch
        root = make_source_root(tmp_path / "final")
        self._write_numerics(root, "3.14")
        install_in_memory_committed_source(monkeypatch)
        monkeypatch.setattr(
            admission_module,
            "_running_interpreter_identity",
            lambda: ("cpython", (3, 14, observed_patch)),
        )

        # When: generation derives its identity from the committed decision set
        identity = build_test_generation_identity(
            source_root=root,
            reference_revision=REFERENCE_REVISION,
            runtime_attestation_payload=attestation_payload(),
        )

        # Then: the patch is not compared, and the identity names its semantic input
        assert "spec/decisions/NUMERICS-001.json" in identity.input_files
        assert identity.generator_id == "canonical_golden_generator_v1"

    @pytest.mark.parametrize(
        "observed",
        [
            ("pypy", (3, 14, 8)),
            ("cpython", (3, 13, 9)),
            ("cpython", (3, 15, 0)),
        ],
        ids=("foreign_implementation", "older_minor", "newer_minor"),
    )
    def should_refuse_a_foreign_implementation_or_minor_version(
        self,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        observed: tuple[str, tuple[int, int, int]],
    ) -> None:
        # Given: committed authority pins CPython 3.14 but the process identity differs
        root = make_source_root(tmp_path / "final")
        self._write_numerics(root, "3.14")
        install_in_memory_committed_source(monkeypatch)
        monkeypatch.setattr(
            admission_module,
            "_running_interpreter_identity",
            lambda: observed,
        )

        # When: generation attempts to derive an identity
        # Then: it refuses before any case or KAT material is produced
        with pytest.raises(CanonicalReferenceError, match=r"requires CPython 3\.14;"):
            build_test_generation_identity(
                source_root=root,
                reference_revision=REFERENCE_REVISION,
                runtime_attestation_payload=attestation_payload(),
            )


def _running_cpython_minor_version() -> str:
    return ".".join(str(part) for part in sys.version_info[:2])


@pytest.mark.parametrize(
    ("decision", "message"),
    [
        pytest.param({"revision": 0}, "revision is invalid", id="zero-revision"),
        pytest.param({"revision": "1"}, "revision is invalid", id="text-revision"),
        pytest.param(
            {"revision": 1, "normative_value": []},
            "normative value is invalid",
            id="list-normative",
        ),
        pytest.param(
            {"revision": 1, "normative_value": {"pinned_generation_profile": "3.14.8"}},
            "pinned generation profile is invalid",
            id="text-profile",
        ),
        pytest.param(
            {"revision": 1, "normative_value": {"pinned_generation_profile": {"cpython": 3}}},
            "CPython pin is invalid",
            id="numeric-pin",
        ),
        pytest.param(
            {
                "revision": 1,
                "normative_value": {"pinned_generation_profile": {"cpython": "3.14.8"}},
            },
            "CPython pin is invalid",
            id="patch-pin",
        ),
        pytest.param(
            {
                "revision": 1,
                "normative_value": {"pinned_generation_profile": {"cpython": "3.014"}},
            },
            "CPython pin is invalid",
            id="zero-padded-pin",
        ),
    ],
)
def test_should_refuse_the_decision_when_its_revision_profile_or_pin_is_malformed(
    decision: dict[str, object], message: str
) -> None:
    # Given: a NUMERICS-001 document whose revision, profile or CPython pin is malformed.
    # When: generation admission reads the pinned interpreter profile.
    # Then: the malformed authority is refused before the running interpreter is compared.
    with pytest.raises(CanonicalReferenceError, match=message):
        admission_module.require_pinned_cpython(decision)


def test_should_admit_generation_when_the_pin_names_the_actual_running_interpreter() -> None:
    # Given: authority pinning the minor version of the interpreter that executes this test.
    pin = _running_cpython_minor_version()
    decision: dict[str, object] = {
        "revision": 1,
        "normative_value": {"pinned_generation_profile": {"cpython": pin}},
    }
    # When: admission observes the real process identity rather than a substituted one.
    admission_module.require_pinned_cpython(decision)
    # Then: the observed implementation is CPython with the pinned minor version.
    assert sys.implementation.name == "cpython"
