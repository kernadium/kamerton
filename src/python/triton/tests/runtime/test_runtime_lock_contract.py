"""Given/When/Then contract: the ROCm runtime lock agrees with everything python_triton declares.

The committed lock must parse (sorted, unique, one sha256 per pin) and agree with the declared
build backend, the producer identity's recorded distributions, the test-support lock and the
toolchain every hardware-debt entry was measured with. Each rule is proven on a mutation.
"""

from __future__ import annotations

import tomllib
from typing import Final

import pytest
from kamerton_python_shared.producer_records.torch_runtime import TORCH_ROCM_PACKAGES

from tests.runtime.hardware_debt_test_support import PROJECT, REGISTRY_PATH, parse_registry
from tests.runtime.runtime_lock_test_support import (
    RUNTIME_LOCK_PATH,
    TEST_SUPPORT_LOCK_PATH,
    RuntimeLockError,
    lock_alignment_findings,
    parse_runtime_lock,
)

_LOCK: Final = RUNTIME_LOCK_PATH.read_text(encoding="utf-8")
_SETUPTOOLS: Final = "setuptools==84.2.1 \\\n"


# The lock finding that names the measured gfx1151 registry entry.
_MEASURED_TOOLCHAIN_FINDING = (
    "LOCK_MEASURED_TOOLCHAIN: python_triton.contraction_sensitive_inputs.gfx1151 "
)


def _build_requirement() -> str:
    declared = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))
    requirement: str = declared["build-system"]["requires"][0]
    return requirement


def _findings(lock_text: str) -> list[str]:
    return lock_alignment_findings(
        parse_runtime_lock(lock_text),
        build_requirement=_build_requirement(),
        producer_packages=TORCH_ROCM_PACKAGES,
        test_support=parse_runtime_lock(TEST_SUPPORT_LOCK_PATH.read_text(encoding="utf-8")),
        measured_toolchains={
            entry_id: entry.measured_toolchain
            for entry_id, entry in parse_registry(REGISTRY_PATH.read_bytes()).items()
        },
    )


class WhenTheCommittedRuntimeLockIsRead:
    def should_agree_with_every_declaration_of_the_engine(self) -> None:
        # Given: the committed runtime lock, build backend, producer, test-support lock and debt
        lock_text = _LOCK

        # When: every alignment rule is checked
        findings = _findings(lock_text)

        # Then: nothing disagrees, and the Triton and build-backend pins are the expected ones
        pins = parse_runtime_lock(lock_text)
        assert findings == []
        assert (pins["triton"].version, pins["setuptools"].version) == (
            "3.9.0+git0a6e13e6.rocm10.2.0",
            "84.2.1",
        )


class WhenTheRuntimeLockIsMalformed:
    @pytest.mark.parametrize(
        ("edit", "rule_id"),
        (
            pytest.param(("    --hash=sha256:", "    --hash=md5:"), "LOCK_ROW", id="not-sha256"),
            pytest.param(("filelock==4.3.3 \\\n", "filelock==4.3.3\n"), "LOCK_ROW", id="no-hash"),
            pytest.param(("fsspec==", "filelock=="), "LOCK_DUPLICATE", id="duplicate-name"),
            pytest.param(
                ("amd-torch-device-gfx1151==", "zeta-device=="), "LOCK_ORDER", id="unsorted"
            ),
        ),
    )
    def should_reject_the_lock_with_its_rule(self, edit: tuple[str, str], rule_id: str) -> None:
        # Given: the committed lock with one row broken
        assert edit[0] in _LOCK
        broken = _LOCK.replace(*edit, 1)

        # When: the broken lock is parsed
        with pytest.raises(RuntimeLockError) as rejected:
            parse_runtime_lock(broken)

        # Then: the rejection names the broken rule
        assert rejected.value.rule_id == rule_id


class WhenTheRuntimeLockDisagreesWithADeclaration:
    @pytest.mark.parametrize(
        ("edit", "finding"),
        (
            pytest.param(
                (_SETUPTOOLS, "setuptools==81.0.0 \\\n"),
                "LOCK_BUILD_BACKEND: setuptools==84.2.1 is not the locked setuptools",
                id="runtime-setuptools-differs",
            ),
            pytest.param(
                ("triton==3.9.0+git0a6e13e6.rocm10.2.0", "triton==3.10.0+git00000000.rocm10.2.0"),
                _MEASURED_TOOLCHAIN_FINDING
                + "measured triton 3.9.0+git0a6e13e6.rocm10.2.0, the lock pins "
                "3.10.0+git00000000.rocm10.2.0",
                id="triton-pin-moved",
            ),
            pytest.param(
                ("torch==2.15.0+rocm10.2.0", "torch==2.16.0+rocm10.2.0"),
                _MEASURED_TOOLCHAIN_FINDING
                + "measured torch 2.15.0+rocm10.2.0, the lock pins 2.16.0+rocm10.2.0",
                id="torch-pin-moved",
            ),
            pytest.param(
                ("pytest==9.2.0", "pytest==9.2.1"),
                "LOCK_TEST_SUPPORT: pytest 9.2.0 differs from the runtime lock",
                id="test-support-version-differs",
            ),
        ),
    )
    def should_name_the_disagreement(self, edit: tuple[str, str], finding: str) -> None:
        # Given: the committed lock with one pin moved away from its declaration
        assert edit[0] in _LOCK
        moved = _LOCK.replace(*edit, 1)

        # When: the alignment rules are checked
        findings = _findings(moved)

        # Then: exactly that disagreement is named
        assert findings == [finding]

    def should_name_a_producer_distribution_the_lock_omits(self) -> None:
        # Given: the committed pins without the rocm-sdk-core row the producer records
        pins = dict(parse_runtime_lock(_LOCK))
        del pins["rocm-sdk-core"]

        # When: the alignment rules are checked
        findings = lock_alignment_findings(
            pins,
            build_requirement=_build_requirement(),
            producer_packages=TORCH_ROCM_PACKAGES,
            test_support={},
            measured_toolchains={},
        )

        # Then: the omitted distribution is named
        assert findings == [
            "LOCK_PRODUCER_PACKAGE: rocm-sdk-core is recorded by the producer but not locked"
        ]
