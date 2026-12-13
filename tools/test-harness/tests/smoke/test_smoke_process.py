"""Direct-child smoke process-boundary tests."""

from __future__ import annotations

import selectors
import subprocess
import sys
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
from kamerton_smoke import process as process_module
from kamerton_smoke.process import TerminationStage, run_direct_child

_EXPECTED_STDERR_BYTES = 121
_EXPECTED_STDOUT_BYTES = 101
_CHILD_HANG_GUARD_MS = 60_000
_RETAINED_OUTPUT_BOUND = 4
_TERMINATION_WAIT_CALLS = 2


def test_should_preserve_metacharacters_when_argv_is_literal(tmp_path: Path) -> None:
    # Given: an argument that would create a marker if interpreted by a shell.
    marker = tmp_path / "escaped"
    literal = f"$(touch {marker})"
    program = "import sys; print(sys.argv[1])"
    # When: the direct-child supervisor executes shell-free argv.
    result = run_direct_child(
        (sys.executable, "-c", program, literal), tmp_path, _CHILD_HANG_GUARD_MS, 1024
    )
    # Then: the literal reaches the child and no shell side effect occurs.
    assert result.exit_code == 0
    assert result.stdout.retained.decode().strip() == literal
    assert not marker.exists()
    assert result.termination_stage is TerminationStage.NONE


def test_should_bound_retained_prefix_when_output_exceeds_limit(tmp_path: Path) -> None:
    # Given: a child that emits more bytes than each diagnostic stream may retain.
    program = "import sys; print('o' * 100); print('e' * 120, file=sys.stderr)"
    # When: the supervisor drains both pipes with a four-byte bound.
    result = run_direct_child(
        (sys.executable, "-c", program),
        tmp_path,
        _CHILD_HANG_GUARD_MS,
        _RETAINED_OUTPUT_BOUND,
    )
    # Then: totals and full digests remain while retained memory is bounded.
    assert result.stdout.total_byte_count == _EXPECTED_STDOUT_BYTES
    assert result.stderr.total_byte_count == _EXPECTED_STDERR_BYTES
    assert len(result.stdout.retained) == _RETAINED_OUTPUT_BOUND
    assert len(result.stderr.retained) == _RETAINED_OUTPUT_BOUND
    assert result.stdout.truncated
    assert result.stderr.truncated


def test_should_terminate_direct_child_when_monotonic_deadline_expires(
    tmp_path: Path,
) -> None:
    # Given: one direct child that sleeps beyond a short deadline.
    program = "import time; time.sleep(30)"
    # When: the monotonic deadline expires.
    result = run_direct_child((sys.executable, "-c", program), tmp_path, 20, 100)
    # Then: timeout and direct-child termination are explicit; the separate mock test
    # below verifies the bounded TERM/KILL sequence without relying on host scheduling.
    assert result.timed_out
    assert result.exit_code is not None
    assert result.termination_stage in {TerminationStage.TERMINATE, TerminationStage.KILL}


def test_should_stop_after_one_kill_sequence_when_direct_child_stays_alive() -> None:
    # Given: a mocked direct child that remains alive after TERM and KILL grace periods.
    process_mock = Mock(spec=subprocess.Popen)
    process_mock.poll.return_value = None
    process_mock.wait.side_effect = (
        subprocess.TimeoutExpired("mock-child", 0.25),
        subprocess.TimeoutExpired("mock-child", 1.0),
    )
    selector_mock = Mock(spec=selectors.BaseSelector)
    selector_mock.get_map.return_value = {1: object()}
    # When: the already-expired monotonic deadline invokes bounded termination.
    timed_out, stage, output_complete = process_module._drain_until_complete(
        cast(subprocess.Popen[bytes], process_mock),
        cast(selectors.BaseSelector, selector_mock),
        {},
        0,
    )
    # Then: one TERM/KILL sequence returns an explicit incomplete diagnostic.
    assert timed_out
    assert stage is TerminationStage.KILL
    assert not output_complete
    process_mock.terminate.assert_called_once_with()
    process_mock.kill.assert_called_once_with()
    assert process_mock.wait.call_count == _TERMINATION_WAIT_CALLS


@pytest.mark.parametrize(
    ("argv", "hip"),
    (
        pytest.param((), False, id="no-child"),
        pytest.param(("/a/kamerton-engine-cpp_hip",), True, id="hip-path"),
        pytest.param(("kamerton-engine-cpp_hip",), True, id="hip-name"),
        pytest.param(("kamerton-engine-cpp_kokkos",), False, id="other-engine"),
        pytest.param(("python", "kamerton-engine-cpp_hip"), False, id="non-head"),
    ),
)
def test_should_pin_only_hip_when_a_literal_child_environment_is_selected(
    monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...], hip: bool
) -> None:
    # Given: hostile ambient values and the unchanged non-HIP environment.
    pins = {"ROCBLAS_USE_HIPBLASLT": "0", "ROCBLAS_USE_HIPBLASLT_BATCHED": "0"}
    for name in pins:
        monkeypatch.setenv(name, "1")
    expected = process_module.controlled_environment()
    if hip:
        expected.update(pins)
    # When: the literal executable head selects the child environment.
    actual = process_module.controlled_environment(argv)
    # Then: only the exact HIP executable receives both immutable pins.
    assert actual == expected


def test_should_supply_both_pins_when_the_direct_hip_child_is_launched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the HIP argv and an intercepted direct-child constructor.
    argv = ("/a/kamerton-engine-cpp_hip", "capabilities")
    constructor = Mock(return_value=Mock(spec=subprocess.Popen))
    monkeypatch.setattr(subprocess, "Popen", constructor)
    # When: the supervisor launches this exact executable without a shell.
    child, error = process_module._launch_child(argv, tmp_path)
    # Then: the actual launch map is the same controlled pinned map.
    assert child is constructor.return_value and error is None
    assert constructor.call_args.kwargs["env"] == process_module.controlled_environment(argv)
