"""Host-only orchestration and failure-aggregation checks for the Mojo Makefiles."""

from __future__ import annotations

import os
import signal
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]
_STUB_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
target="${@: -1}"
printf '%s\\n' "$target" >> "$MOJO_GATE_STUB_TRACE"
if [ "$target" = "${MOJO_GATE_STUB_FAIL:-}" ]; then
    exit 2
fi
exit 0
"""

_EXPECTED_CPU_GROUPS = [
    "test-mojo-build-metadata-host",
    "test",
    "test-strict",
    "test-session-transport",
    "test-max-query-transport-host",
    "test-max-link-file-hash-host",
    "test-native-process",
    "test-formatter-shim-aot",
    "test-configuration-codec-aot",
    "test-max-compiled-image-host",
    "test-max-compiled-candidate-host",
    "test-calibrated-comparisons-cpu",
]

_EXPECTED_CPU_ONLY_GROUPS = [
    "test-mojo-build-metadata-host",
    "test",
    "test-strict",
    "test-session-transport",
    "test-max-link-transport-cpu-only",
    "test-max-link-file-hash-cpu-only",
    "test-native-process",
    "test-formatter-shim-aot",
    "test-configuration-codec-aot",
    "test-max-compiled-image-host",
    "test-max-compiled-candidate-host",
    "test-calibrated-comparisons-cpu",
]


def _run_with_stub(
    target: str, fail_target: str | None = None, extra_args: tuple[str, ...] = ()
) -> tuple[int, list[str]]:
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        stub = directory / "stub-make.sh"
        trace = directory / "trace.txt"
        stub.write_text(_STUB_SCRIPT, encoding="utf-8")
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
        trace.write_text("", encoding="utf-8")
        env = dict(os.environ)
        env["MOJO_GATE_STUB_TRACE"] = str(trace)
        if fail_target is None:
            env.pop("MOJO_GATE_STUB_FAIL", None)
        else:
            env["MOJO_GATE_STUB_FAIL"] = fail_target
        result = subprocess.run(
            ("make", "-j", "10", "-f", "src/mojo/Makefile", f"MAKE={stub}", *extra_args, target),
            cwd=_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        invoked = [line for line in trace.read_text(encoding="utf-8").splitlines() if line]
        return result.returncode, invoked


class WhenMojoGateOrchestrationRunsUnderParallelMake(unittest.TestCase):
    def test_should_run_all_gate_groups_in_order_when_every_group_succeeds(self) -> None:
        # Given: Stubbed sub-make targets that all exit zero under outer make -j 10.
        # When: Each top-level gate target executes.
        top_rc, top_trace = _run_with_stub("test-mojo-gates")
        cpu_rc, cpu_trace = _run_with_stub("test-mojo-cpu-gates")
        cpu_serial_rc, cpu_serial_trace = _run_with_stub(
            "test-mojo-cpu-gates", extra_args=("MOJO_CPU_GATE_JOBS=1",)
        )
        gpu_rc, gpu_trace = _run_with_stub("test-mojo-gpu-gates")
        run_rc, run_trace = _run_with_stub("run-mojo-gpu-tests")
        # Then: CPU gates run the exact inventory (serial with =1); GPU gates stay strictly serial.
        self.assertEqual(top_rc, 0)
        self.assertEqual(top_trace, ["test-mojo-cpu-gates", "test-mojo-gpu-gates"])
        self.assertEqual(cpu_rc, 0)
        self.assertEqual(sorted(cpu_trace), sorted(_EXPECTED_CPU_GROUPS))
        self.assertEqual(len(cpu_trace), len(_EXPECTED_CPU_GROUPS))
        self.assertEqual(cpu_serial_rc, 0)
        self.assertEqual(cpu_serial_trace, _EXPECTED_CPU_GROUPS)
        self.assertEqual(gpu_rc, 0)
        self.assertEqual(
            gpu_trace,
            [
                "build-mojo-gpu-tests",
                "test-gpu",
                "test-gpu-strict",
                "run-mojo-gpu-strict-tests",
                "test-calibrated-comparisons-gpu",
            ],
        )
        self.assertEqual(run_rc, 0)
        self.assertEqual(
            run_trace,
            [
                "test-gpu",
                "test-gpu-strict",
                "run-mojo-gpu-strict-tests",
                "test-calibrated-comparisons-gpu",
            ],
        )

    def test_should_still_run_gpu_gates_when_cpu_gates_fail(self) -> None:
        # Given: The CPU gate group exits nonzero.
        # When: test-mojo-gates runs under outer make -j 10.
        returncode, trace = _run_with_stub("test-mojo-gates", fail_target="test-mojo-cpu-gates")
        # Then: GPU gates still run and the aggregate exits nonzero.
        self.assertNotEqual(returncode, 0)
        self.assertEqual(trace, ["test-mojo-cpu-gates", "test-mojo-gpu-gates"])

    def test_should_still_run_strict_and_later_cpu_groups_when_normal_cpu_tests_fail(self) -> None:
        # Given: The normal CPU test group exits nonzero.
        # When: test-mojo-cpu-gates runs under outer make -j 10.
        returncode, trace = _run_with_stub("test-mojo-cpu-gates", fail_target="test")
        # Then: Strict CPU tests and all remaining CPU groups still run and exit nonzero.
        self.assertNotEqual(returncode, 0)
        self.assertEqual(sorted(trace), sorted(_EXPECTED_CPU_GROUPS))
        self.assertEqual(len(trace), len(_EXPECTED_CPU_GROUPS))

    def test_should_dispatch_cpu_only_groups_without_rocm_targets_when_standalone_cpu_runs(
        self,
    ) -> None:
        # Given: Stubbed sub-make targets under test-mojo-cpu-only-gates.
        # When: CPU-only gates execute in parallel, serially, and with one failing group.
        par_rc, par_trace = _run_with_stub("test-mojo-cpu-only-gates")
        ser_rc, ser_trace = _run_with_stub(
            "test-mojo-cpu-only-gates", extra_args=("MOJO_CPU_GATE_JOBS=1",)
        )
        fail_rc, fail_trace = _run_with_stub("test-mojo-cpu-only-gates", fail_target="test")
        # Then: exact CPU-only target list runs without HSA/ROCm host targets, aggregating failures.
        self.assertEqual(par_rc, 0)
        self.assertEqual(sorted(par_trace), sorted(_EXPECTED_CPU_ONLY_GROUPS))
        self.assertEqual(len(par_trace), len(_EXPECTED_CPU_ONLY_GROUPS))
        self.assertEqual(ser_rc, 0)
        self.assertEqual(ser_trace, _EXPECTED_CPU_ONLY_GROUPS)
        self.assertNotIn("test-max-query-transport-host", ser_trace)
        self.assertNotIn("test-max-link-file-hash-host", ser_trace)
        self.assertNotEqual(fail_rc, 0)
        self.assertEqual(sorted(fail_trace), sorted(_EXPECTED_CPU_ONLY_GROUPS))

    def test_should_override_parent_test_jobs_when_cpu_gates_dispatch_submakes(self) -> None:
        # Given: A real submake probe invoked via test-mojo-cpu-gates under a conflicting
        # parent command-line override MOJO_TEST_JOBS=16 propagated through MAKEFLAGS.
        with tempfile.TemporaryDirectory() as folder:
            child_makefile = Path(folder) / "probe_child.mk"
            child_makefile.write_text(
                "MOJO_TEST_JOBS ?= default\n"
                "MOJO_BUILD_JOBS ?= default\n"
                ".DEFAULT:\n"
                '\t@printf "%s %s %s %s\\n" "$@" "$(MOJO_TEST_JOBS)" '
                '"$(origin MOJO_TEST_JOBS)" "$(MOJO_BUILD_JOBS)"\n',
                encoding="utf-8",
            )
            # When: test-mojo-cpu-gates schedules parallel submakes with MOJO_CPU_GATE_JOBS=4.
            result = subprocess.run(
                (
                    "make",
                    "--no-print-directory",
                    "-f",
                    "src/mojo/Makefile",
                    f"MOJO_MAKEFILE={child_makefile}",
                    "MOJO_CPU_GATE_JOBS=4",
                    "MOJO_TEST_JOBS=16",
                    "MOJO_BUILD_JOBS=8",
                    "test-mojo-cpu-gates",
                ),
                cwd=_ROOT,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            # Then: Each submake receives its budgeted sub_test cap (2 for heavy, 1 for light)
            # and MOJO_BUILD_JOBS=1 as command-line overrides, never the parent's 16 or 8.
            self.assertEqual(result.returncode, 0, result.stderr)
            observed = {
                parts[0]: (parts[1], " ".join(parts[2:-1]), parts[-1])
                for line in result.stdout.splitlines()
                if (parts := line.split())
            }
            self.assertEqual(sorted(observed), sorted(_EXPECTED_CPU_GROUPS))
            for group in _EXPECTED_CPU_GROUPS:
                expected_jobs = "2" if group in {"test", "test-strict"} else "1"
                self.assertEqual(observed[group], (expected_jobs, "command line", "1"), group)

    def test_should_skip_only_dependent_aot_run_when_gpu_aot_build_fails(self) -> None:
        # Given: The GPU strict AOT build fails.
        # When: test-mojo-gpu-gates runs under outer make -j 10.
        returncode, trace = _run_with_stub(
            "test-mojo-gpu-gates", fail_target="build-mojo-gpu-tests"
        )
        # Then: Independent JIT modes still run, dependent AOT run is skipped, and exit is nonzero.
        self.assertNotEqual(returncode, 0)
        self.assertEqual(trace, ["build-mojo-gpu-tests", "test-gpu", "test-gpu-strict"])

    def test_should_still_run_strict_jit_and_aot_when_normal_gpu_jit_fails(self) -> None:
        # Given: The normal GPU JIT group exits nonzero.
        # When: test-mojo-gpu-gates and run-mojo-gpu-tests run under outer make -j 10.
        gate_rc, gate_trace = _run_with_stub("test-mojo-gpu-gates", fail_target="test-gpu")
        run_rc, run_trace = _run_with_stub("run-mojo-gpu-tests", fail_target="test-gpu")
        # Then: Strict JIT and strict AOT still execute sequentially and both targets exit nonzero.
        self.assertNotEqual(gate_rc, 0)
        self.assertEqual(
            gate_trace,
            [
                "build-mojo-gpu-tests",
                "test-gpu",
                "test-gpu-strict",
                "run-mojo-gpu-strict-tests",
                "test-calibrated-comparisons-gpu",
            ],
        )
        self.assertNotEqual(run_rc, 0)
        self.assertEqual(
            run_trace,
            [
                "test-gpu",
                "test-gpu-strict",
                "run-mojo-gpu-strict-tests",
                "test-calibrated-comparisons-gpu",
            ],
        )

    def test_should_enforce_timeout_and_forward_stop_signal_when_gpu_capture_wrapper_runs(
        self,
    ) -> None:
        # Given: A probe Makefile including src/mojo/Makefile's timed GPU command macro.
        probe_child = (
            "import os, pathlib, signal, time; "
            "lines = pathlib.Path('/proc/self/status').read_text().splitlines(); "
            "sigign = [l.split()[1] for l in lines if l.startswith('SigIgn:')][0]; "
            "on_term = lambda s, f: (os.write(1, b'CHILD_GOT_TERM\\n'), os._exit(42)); "
            "signal.signal(signal.SIGTERM, on_term); "
            "os.write(1, f'READY {sigign}\\n'.encode()); "
            "time.sleep(30)"
        )
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            scratch = directory / "scratch"
            scratch.mkdir()
            probe_makefile = directory / "probe.mk"
            probe_cmd = f'"{sys.executable}" -c "$(PROBE_CODE)"'
            probe_makefile.write_text(
                "include src/mojo/Makefile\n"
                "probe-timed:\n"
                "\t@set -eu; \\\n"
                f"\t$(call mojo_run_timed_gpu_command,$(PROBE_TIMEOUT),{probe_cmd},"
                f'rm -rf "{scratch}") true\n',
                encoding="utf-8",
            )
            # When: A planted SIGTERM is delivered to make while the timed child runs.
            process = subprocess.Popen(
                (
                    "make",
                    "--no-print-directory",
                    "-f",
                    str(probe_makefile),
                    "MOJO_CALIBRATED_GPU_KILL_AFTER_SECONDS=2",
                    "PROBE_TIMEOUT=60",
                    f"PROBE_CODE={probe_child}",
                    "probe-timed",
                ),
                cwd=_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            assert process.stdout is not None
            ready_line = process.stdout.readline().strip()
            os.kill(process.pid, signal.SIGTERM)
            stdout, _stderr = process.communicate(timeout=10)
            # Then: INT and QUIT stay unignored, TERM reaches the child, and cleanup runs.
            self.assertTrue(ready_line.startswith("READY "), ready_line)
            sigign_mask = int(ready_line.split()[1], 16)
            self.assertEqual(
                sigign_mask & ((1 << (signal.SIGINT - 1)) | (1 << (signal.SIGQUIT - 1))), 0
            )
            self.assertIn("CHILD_GOT_TERM", stdout)
            self.assertNotEqual(process.returncode, 0)
            self.assertFalse(scratch.exists())

            # When: A child exceeds the configured timeout without an external stop signal.
            scratch.mkdir()
            timed_out = subprocess.run(
                (
                    "make",
                    "--no-print-directory",
                    "-f",
                    str(probe_makefile),
                    "MOJO_CALIBRATED_GPU_KILL_AFTER_SECONDS=1",
                    "PROBE_TIMEOUT=1",
                    f"PROBE_CODE={probe_child}",
                    "probe-timed",
                ),
                cwd=_ROOT,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            # Then: The timer sends TERM to the child, exits nonzero, and cleans up.
            self.assertNotEqual(timed_out.returncode, 0)
            self.assertIn("CHILD_GOT_TERM", timed_out.stdout)
            self.assertFalse(scratch.exists())


if __name__ == "__main__":
    unittest.main()
