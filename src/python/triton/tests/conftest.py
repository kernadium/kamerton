"""Session hooks: every python_triton test session starts from the environment it needs, and a
test that needs the Triton ROCm runtime carries the rocm mark.

The preconditions and their reasons live in tests/runtime/session_environment_test_support.py.
"""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest

from tests.runtime.device_observation_test_support import observed_target_identity
from tests.runtime.session_environment_test_support import (
    SessionEnvironment,
    prepare_session_environment,
    session_environment,
)

_SESSION_ENVIRONMENT = pytest.StashKey[SessionEnvironment]()
# A test that needs the Triton ROCm runtime skips itself where that runtime is absent, with one of
# these reasons (tests/kernels/kernel_view_test_support.py, tests/runtime/
# device_observation_test_support.py, tests/random_number_generation/
# parameter_initialization_test_support.py and two direct skips). Such a test carries the rocm
# mark, so that the host row deselects it and the device row runs it.
_RUNTIME_SKIP_REASONS = (
    "an executable Torch CUDA/ROCm device",
    "the Triton package is required",
    "no executable ROCm device was observed",
)


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_SESSION_ENVIRONMENT] = prepare_session_environment(session_environment())


def pytest_unconfigure(config: pytest.Config) -> None:
    prepared = config.stash.get(_SESSION_ENVIRONMENT, None)
    if prepared is not None:
        prepared.release()


def pytest_report_header(config: pytest.Config) -> list[str]:
    """Report the observed ROCm target identity in session headers so -ra logs record the GPU."""

    markexpr = str(getattr(config.option, "markexpr", "") or "")
    if "not rocm" in markexpr:
        return ["TRITON_DEVICE: deselected (not rocm)"]
    if os.environ.get("ROCR_VISIBLE_DEVICES") == "" and os.environ.get("HIP_VISIBLE_DEVICES") == "":
        return ["TRITON_DEVICE: masked (CPU-only environment)"]
    target = observed_target_identity()
    if target is None:
        return ["TRITON_DEVICE: unavailable (target_identity_observed=false)"]
    return [f"TRITON_DEVICE: target={target}"]


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Fail a test that skips for want of the Triton ROCm runtime but carries no rocm mark."""

    report = yield
    if (
        report.skipped
        and item.get_closest_marker("rocm") is None
        and any(reason in str(report.longrepr) for reason in _RUNTIME_SKIP_REASONS)
    ):
        report.outcome = "failed"
        report.longrepr = (
            f"{item.nodeid} needs the Triton ROCm runtime and must carry the rocm mark"
        )
    return report
