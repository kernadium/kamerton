"""Host-only controls for bounded decoder transport; no compiler/GPU launch."""

import resource
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_current_object_decodes as decoder


class TestDecoderTransport(unittest.TestCase):
    def test_should_retain_actual_version_when_tool_has_a_different_version_string(self) -> None:
        # Given: A successful tiny host tool, not the installed decoder or a GPU.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            # When: Its actual version output passes the same bounded transport.
            observed = decoder._run(
                [sys.executable, "-c", "print('independent decoder version 99')"],
                output,
                "version.txt",
            )
            # Then: Provenance is retained without an arbitrary exact-version pin.
            self.assertEqual(observed, b"independent decoder version 99\n")
            self.assertEqual((output / "version.txt").read_bytes(), observed)
            self.assertEqual((output / "version.txt.stderr").read_bytes(), b"")

    def test_should_refuse_and_retain_stderr_when_successful_tool_emits_diagnostics(self) -> None:
        # Given: An exit-zero tool with an unclassified diagnostic.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            # When: The complete stderr is written to bounded owned evidence.
            with self.assertRaisesRegex(RuntimeError, "emitted diagnostics.*non-waivable"):
                decoder._run(
                    [
                        sys.executable,
                        "-c",
                        "import sys; sys.stderr.write('warning: decode issue\\n')",
                    ],
                    output,
                    "diagnostic.txt",
                )
            # Then: No warning is suppressed or converted to successful qualification.
            self.assertEqual(
                (output / "diagnostic.txt.stderr").read_bytes(), b"warning: decode issue\n"
            )

    def test_should_refuse_and_retain_both_streams_when_tool_exits_nonzero(self) -> None:
        # Given: A tool that fails after producing bounded output on both streams.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            # When: The same execution owner observes the actual nonzero result.
            with self.assertRaisesRegex(RuntimeError, r"failed \(17\)"):
                decoder._run(
                    [
                        sys.executable,
                        "-c",
                        "import sys; print('partial'); sys.stderr.write('failed'); sys.exit(17)",
                    ],
                    output,
                    "failure.txt",
                )
            # Then: Failure and both actual streams survive for diagnosis.
            self.assertEqual((output / "failure.txt").read_bytes(), b"partial\n")
            self.assertEqual((output / "failure.txt.stderr").read_bytes(), b"failed")

    def test_should_lower_only_the_child_file_limit_when_remaining_budget_is_smaller(self) -> None:
        # Given: A stricter inherited file limit and a smaller remaining share.
        with (
            patch.object(resource, "getrlimit", return_value=(4096, 8192)),
            patch.object(resource, "setrlimit") as set_limit,
        ):
            # When: The child limit is selected without changing the parent's limits.
            decoder._limit_child_output(1024)
            # Then: Neither the inherited bound nor the remaining quota is raised.
            set_limit.assert_called_once_with(resource.RLIMIT_FSIZE, (1024, 1024))

    def test_should_stop_before_launch_when_retained_run_budget_is_exhausted(self) -> None:
        # Given: An owned run directory already beyond a tiny authored quota.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "retained").write_bytes(b"12345")
            # When: A further tool invocation attempts to enter the transport.
            with (
                patch.object(decoder, "_MAXIMUM_RETAINED_BYTES", 4),
                patch.object(decoder.subprocess, "run") as run,
                self.assertRaisesRegex(RuntimeError, "run bound"),
            ):
                decoder._run(["must-not-launch"], output, "extra.txt")
            # Then: No child or extra evidence files are created.
            run.assert_not_called()
            self.assertEqual([path.name for path in output.iterdir()], ["retained"])

    def test_should_refuse_truncated_output_when_child_exceeds_the_file_limit(self) -> None:
        # Given: A tiny test-only file cap, not a changed production resource policy.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            # When: A real tiny host child writes beyond that hard cap.
            with (
                patch.object(decoder, "_MAXIMUM_OUTPUT_BYTES", 64),
                self.assertRaisesRegex(RuntimeError, "failed"),
            ):
                decoder._run(
                    [sys.executable, "-c", "import sys; sys.stdout.write('x' * 128)"],
                    output,
                    "over-limit.txt",
                )
            # Then: Interrupted/truncated output is retained bounded, never accepted.
            self.assertLessEqual((output / "over-limit.txt").stat().st_size, 64)
            self.assertLessEqual((output / "over-limit.txt.stderr").stat().st_size, 64)


if __name__ == "__main__":
    unittest.main()
