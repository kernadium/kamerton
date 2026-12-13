"""Descriptor-level separation catches native writes as well as Python diagnostics."""

import os
import sys

import pytest
from kamerton_python_shared.runner.session_channels import capture_session_channels


@pytest.mark.parametrize("flush", [False, True], ids=["buffered-stdout", "flushed-stdout"])
def test_should_keep_library_output_on_stderr_when_binary_channels_are_captured(
    capfd: pytest.CaptureFixture[str], flush: bool
) -> None:
    # Given: The process's actual descriptor1 and Python stdout, not mocked writers.
    # When: A native-style write and Python diagnostic happen inside session isolation.
    original_stdout = sys.stdout
    with capture_session_channels() as (_incoming, outgoing):
        os.write(1, b"native diagnostic\n")
        print("Python diagnostic", flush=flush)
        outgoing.write(b"binary-control")
        outgoing.flush()
    captured = capfd.readouterr()
    # Then: Only the explicit control writer reaches stdout; ordinary diagnostics reach stderr.
    assert captured.out == "binary-control"
    assert captured.err == "native diagnostic\nPython diagnostic\n"
    assert sys.stdout is original_stdout


def test_should_restore_descriptors_when_preparation_fails(
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Given: Preparation raises before a usable loaded operation exists.
    # When: The captured scope unwinds through the failure.
    original_stdout = sys.stdout

    def _fail_in_capture() -> None:
        with capture_session_channels():
            print("Python preparation diagnostic", flush=False)
            raise RuntimeError("preparation failed")

    with pytest.raises(RuntimeError, match="preparation failed"):
        _fail_in_capture()
    assert sys.stdout is original_stdout
    os.write(1, b"ordinary stdout restored")
    print(" and Python stdout restored", flush=True)
    captured = capfd.readouterr()
    # Then: The caller can retain its ordinary process-level failure reporting behavior.
    assert captured.out == "ordinary stdout restored and Python stdout restored\n"
    assert captured.err == "Python preparation diagnostic\n"
