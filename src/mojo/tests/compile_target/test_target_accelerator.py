"""Host-only checks of the Makefile's accelerator selection; no compiler or GPU runs.

Each case builds a fake KFD topology folder and asks make itself for the selected
target and the guard results, so the tests run the same on machines with and
without a GPU.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]
_MAKE = ("make", "--no-print-directory", "-f", "src/mojo/Makefile")


def _topology(folder: Path, versions: tuple[int, ...]) -> Path:
    """Write one KFD node per value; 0 is a CPU node, as the kernel reports it."""
    nodes = folder / "nodes"
    for index, version in enumerate(versions):
        node = nodes / str(index)
        node.mkdir(parents=True)
        (node / "properties").write_text(
            f"cpu_cores_count 0\nsimd_count 80\ngfx_target_version {version}\n"
        )
    nodes.mkdir(parents=True, exist_ok=True)
    return nodes


def _clean_make_env() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if name not in {"MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MOJO_STANDALONE_CPU"}
    }


def _with_default_mode(arguments: tuple[str, ...]) -> tuple[str, ...]:
    if any(arg.startswith("MOJO_STANDALONE_CPU=") for arg in arguments):
        return arguments
    return ("MOJO_STANDALONE_CPU=0", *arguments)


def _variables(
    arguments: tuple[str, ...], *, target: str = "verify-mojo-cpu-target", default_mode: bool = True
) -> dict[str, str]:
    effective = _with_default_mode(arguments) if default_mode else arguments
    database = subprocess.run(
        (*_MAKE, *effective, "-p", "-q", "-n", target),
        cwd=_ROOT,
        env=_clean_make_env(),
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    values = {}
    for line in database.splitlines():
        for op in (" := ", " = "):
            name, separator, value = line.partition(op)
            if separator and name in {
                "MOJO_MAX_TARGET_FLAGS",
                "MOJO_CPU_TARGET_FLAGS",
                "MOJO_STANDALONE_NO_GPU_ENV",
                "ROCM_PATH",
            }:
                values[name] = value
                break
    return values


def _guard(target: str, arguments: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        (*_MAKE, "-s", *_with_default_mode(arguments), target),
        cwd=_ROOT,
        env=_clean_make_env(),
        capture_output=True,
        text=True,
        check=False,
    )


# Fixture gfx_target_version values (major * 10000 + minor * 100 + stepping) and their names.
# hardware: runtime_query MOJO_DETECTED_ACCELERATORS. Fixture answers of the KFD topology query.
_NAMES = {110501: "gfx1151", 90010: "gfx90a", 120001: "gfx1201", 110000: "gfx1100"}
_DETECTION_CASES = (
    ("one-gpu-beside-a-cpu-node", (0, 110501), _NAMES[110501]),
    ("hexadecimal-stepping", (0, 90010), _NAMES[90010]),
    ("two-digit-major", (120001,), _NAMES[120001]),
    ("same-architecture-twice", (110501, 110501), _NAMES[110501]),
)


class WhenTheMachineHasOneGpuArchitecture(unittest.TestCase):
    def test_should_target_the_detected_architecture_when_no_override_is_given(self) -> None:
        for case_id, versions, expected in _DETECTION_CASES:
            with self.subTest(case_id=case_id), tempfile.TemporaryDirectory() as folder:
                # Given: A KFD topology with one distinct GPU architecture.
                nodes = _topology(Path(folder), versions)
                # When: Make selects the compile target without an override.
                values = _variables((f"KFD_TOPOLOGY_NODES={nodes}",))
                # Then: GPU and CPU-only compiles both name it explicitly.
                flag = f"--target-accelerator={expected}"
                self.assertEqual(values["MOJO_MAX_TARGET_FLAGS"], flag)
                self.assertEqual(values["MOJO_CPU_TARGET_FLAGS"], flag)

    def test_should_target_the_override_when_one_is_given(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            # Given: A detected architecture and an explicit, different override.
            nodes = _topology(Path(folder), (0, 110501))
            # When: Make selects the compile target.
            override = _NAMES[110000]
            values = _variables(
                (f"KFD_TOPOLOGY_NODES={nodes}", f"MOJO_MAX_TARGET_ACCELERATOR={override}")
            )
            # Then: The override wins for every compile.
            self.assertEqual(values["MOJO_MAX_TARGET_FLAGS"], f"--target-accelerator={override}")
            self.assertEqual(values["MOJO_CPU_TARGET_FLAGS"], f"--target-accelerator={override}")


class WhenTheTargetCannotBeChosen(unittest.TestCase):
    def test_should_refuse_every_compile_when_two_architectures_are_present(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            # Given: Two different GPU architectures and no override.
            nodes = _topology(Path(folder), (0, 110501, 110000))
            # When: The guard every compile depends on runs.
            result = _guard("verify-mojo-cpu-target", (f"KFD_TOPOLOGY_NODES={nodes}",))
            # Then: It refuses and asks for the override instead of guessing.
            self.assertNotEqual(result.returncode, 0)
            found = f"{_NAMES[110000]} {_NAMES[110501]}"
            self.assertIn(f"several GPU architectures found ({found})", result.stderr)

    def test_should_refuse_cpu_compiles_when_a_device_exists_without_a_topology(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            # Given: A GPU device node but no readable topology.
            device = Path(folder) / "kfd"
            device.touch()
            arguments = (f"KFD_TOPOLOGY_NODES={folder}/missing", f"KFD_DEVICE={device}")
            # When: The CPU-only compile guard runs.
            result = _guard("verify-mojo-cpu-target", arguments)
            # Then: It refuses, because an untargeted compile would open the device.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("so compiles do not open the GPU", result.stderr)


class WhenTheRecipesAreRead(unittest.TestCase):
    def test_should_name_a_target_in_every_compile_when_a_recipe_invokes_mojo(self) -> None:
        # Given: Every mojo build or run line of the Mojo makefiles.
        compiles = [
            (path, number, line)
            for path in ("src/mojo/Makefile", "src/mojo/quality-gates.mk")
            for number, line in enumerate((_ROOT / path).read_text().splitlines(), 1)
            if '"$(MOJO)" build' in line or '"$(MOJO)" run' in line
        ]
        # When: Each line is checked for an explicit target.
        untargeted = [
            f"{path}:{number}"
            for path, number, line in compiles
            if "$(MOJO_MAX_TARGET_FLAGS)" not in line and "$(MOJO_CPU_TARGET_FLAGS)" not in line
        ]
        # Then: Lines were found, and none leaves the compiler to probe a GPU.
        self.assertGreater(len(compiles), 0)
        self.assertEqual(untargeted, [])

    def test_should_check_the_gpu_target_when_a_recipe_compiles_gpu_code(self) -> None:
        # Given: Make's own rule database, with prerequisites and recipe lines.
        database = subprocess.run(
            (*_MAKE, "-p", "-q", "-n", "verify-mojo-cpu-target"),
            cwd=_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        rules: dict[str, tuple[str, list[str]]] = {}
        target = None
        for line in database.splitlines():
            if line.startswith("\t") and target is not None:
                rules[target][1].append(line)
            elif line and not line.startswith(("#", " ")) and ": " in line and "=" not in line:
                target, prerequisites = line.split(": ", 1)
                rules.setdefault(target, (prerequisites, []))
            elif not line:
                target = None
        # When: Each rule that compiles for the GPU target is checked.
        gpu_rules = {
            name: rule
            for name, rule in rules.items()
            if any("$(MOJO_MAX_TARGET_FLAGS)" in line for line in rule[1])
        }
        unguarded = [
            name
            for name, (prerequisites, recipe) in gpu_rules.items()
            if "verify-mojo-target-accelerator" not in prerequisites.split()
            and "\t$(mojo_require_target_accelerator)" not in recipe
        ]
        # Then: Every GPU recipe refuses an unknown target before it compiles.
        self.assertGreater(len(gpu_rules), 0)
        self.assertEqual(unguarded, [])

    def test_should_keep_native_process_fixture_on_cpu_target_when_no_gpu_guard_runs(self) -> None:
        # Given: Make's own rule database for the CPU-gate native process fixture.
        database = subprocess.run(
            (*_MAKE, "-p", "-q", "-n", "verify-mojo-cpu-target"),
            cwd=_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        prerequisites = ""
        recipe: list[str] = []
        in_rule = False
        for line in database.splitlines():
            if line.startswith("build-native-process-fixture: "):
                prerequisites = line.split(": ", 1)[1]
                in_rule = True
            elif in_rule and line.startswith("\t"):
                recipe.append(line)
            elif in_rule and not line:
                break
        # When: Its prerequisites and compile flags are checked for CPU-only isolation.
        # Then: It uses the CPU target flag without the GPU guard or divergent compile defines.
        self.assertNotIn("verify-mojo-target-accelerator", prerequisites.split())
        self.assertTrue(any("$(MOJO_CPU_TARGET_FLAGS)" in line for line in recipe))
        self.assertFalse(any("KAMERTON_CPU_ONLY_PROCESS" in line for line in recipe))
        self.assertFalse(any("$(MOJO_MAX_TARGET_FLAGS)" in line for line in recipe))


class WhenTheMachineHasNoGpu(unittest.TestCase):
    def test_should_compile_cpu_code_for_no_accelerator_when_no_gpu_is_present(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            # Given: No topology and no device node, as on a machine without a GPU.
            arguments = (
                f"KFD_TOPOLOGY_NODES={folder}/missing",
                f"KFD_DEVICE={folder}/missing-device",
            )
            # When: Make selects flags and the CPU-only guard runs.
            values = _variables(arguments)
            result = _guard("verify-mojo-cpu-target", arguments)
            # Then: CPU-only compiles proceed with no accelerator flag.
            self.assertEqual(values["MOJO_CPU_TARGET_FLAGS"], "")
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_should_refuse_gpu_code_and_name_the_override_when_no_gpu_is_present(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            # Given: No topology and no device node.
            arguments = (
                f"KFD_TOPOLOGY_NODES={folder}/missing",
                f"KFD_DEVICE={folder}/missing-device",
            )
            # When: The GPU-code guard runs.
            result = _guard("verify-mojo-target-accelerator", arguments)
            # Then: It refuses and names the cross-compile override.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("set MOJO_MAX_TARGET_ACCELERATOR", result.stderr)

    def test_should_defer_rocm_check_to_rocm_targets_when_standalone_cpu_is_selected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            # Given: Visible multi-GPU KFD topology, a KFD device, and NO ROCM_PATH / hipconfig.
            nodes = _topology(Path(folder), (0, 110501, 110000))
            device = Path(folder) / "kfd"
            device.touch()
            arguments = (
                "MOJO_STANDALONE_CPU=1",
                "ROCM_PATH=",
                f"KFD_TOPOLOGY_NODES={nodes}",
                f"KFD_DEVICE={device}",
            )
            # When: Make evaluates flags, runs the CPU guard, and runs verify-rocm-sdk.
            values = _variables(arguments)
            cpu_guard = _guard("verify-mojo-cpu-target", arguments)
            no_rocm_env = {name: value for name, value in os.environ.items() if name != "ROCM_PATH"}
            rocm_guard = subprocess.run(
                (*_MAKE, "-s", "ROCM_PATH=", "verify-rocm-sdk"),
                cwd=_ROOT,
                env=no_rocm_env,
                capture_output=True,
                text=True,
                check=False,
            )
            # Then: standalone CPU forces empty targets without opening KFD or demanding ROCm,
            # while ROCm-consuming targets still fail closed via verify-rocm-sdk.
            self.assertEqual(values["MOJO_MAX_TARGET_FLAGS"], "")
            self.assertEqual(values["MOJO_CPU_TARGET_FLAGS"], "")
            self.assertEqual(values["ROCM_PATH"], "")
            self.assertEqual(cpu_guard.returncode, 0, cpu_guard.stderr)
            self.assertNotEqual(rocm_guard.returncode, 0)
            self.assertIn("ROCM_PATH is empty", rocm_guard.stderr)

            # And outer standalone goals (e.g. Release-cpu) skip KFD topology and hipconfig too.
            outer_release_cpu = _variables(
                (f"KFD_TOPOLOGY_NODES={nodes}", f"KFD_DEVICE={device}"),
                target="Release-cpu",
                default_mode=False,
            )
            self.assertEqual(outer_release_cpu["MOJO_MAX_TARGET_FLAGS"], "")
            self.assertEqual(outer_release_cpu["MOJO_CPU_TARGET_FLAGS"], "")
            self.assertEqual(outer_release_cpu["ROCM_PATH"], "")
            self.assertIn(
                "ROCR_VISIBLE_DEVICES=-1", outer_release_cpu["MOJO_STANDALONE_NO_GPU_ENV"]
            )

            ordinary = _variables((f"KFD_TOPOLOGY_NODES={nodes}",))
            self.assertEqual(ordinary["MOJO_STANDALONE_NO_GPU_ENV"], "")


def _write_fake_mojo(folder: Path, *, mode: str, expected_version: str) -> Path:
    script = folder / "fake-mojo.py"
    script.write_text(
        f"""#!/usr/bin/env python3
import os, sys

mode = {mode!r}
args = sys.argv[1:]
for key, expected in (
    ("ROCR_VISIBLE_DEVICES", "-1"),
    ("HIP_VISIBLE_DEVICES", "-1"),
    ("CUDA_VISIBLE_DEVICES", ""),
):
    observed = os.environ.get(key)
    if observed != expected:
        sys.stderr.write(f"mask_mismatch:{{key}}={{observed!r}}!=expected:{{expected!r}}\\n")
        sys.exit(9)

if args == ["--version"]:
    sys.stdout.write({expected_version!r} + "\\n")
    sys.exit(0)

if "--print-effective-target" in args:
    triple_line = "  --target-triple x86_64-unknown-linux-gnu\\n"
    accel_line = "  --target-accelerator amdgpu:gfx1151\\n"
    if mode == "ok":
        sys.stdout.write("Effective target configuration:\\n" + triple_line)
        sys.exit(0)
    if mode == "nonzero-empty":
        sys.exit(2)
    if mode == "nonzero-with-triple":
        sys.stdout.write("Effective target configuration:\\n" + triple_line)
        sys.exit(2)
    if mode == "empty-zero":
        sys.exit(0)
    if mode == "malformed-zero":
        sys.stdout.write("Effective target configuration:\\n  --target-cpu znver5\\n")
        sys.exit(0)
    if mode == "accel-stdout":
        sys.stdout.write(triple_line + accel_line)
        sys.exit(0)
    if mode == "accel-stderr":
        sys.stdout.write(triple_line)
        sys.stderr.write(accel_line)
        sys.exit(0)
sys.exit(7)
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


class WhenStandaloneVerifyToolchainProbesTarget(unittest.TestCase):
    def test_should_propagate_override_exports_and_enforce_fail_closed_probe_when_standalone(
        self,
    ) -> None:
        # Given: Expected Mojo version and contradictory parent GPU visibility variables.
        makefile_text = (_ROOT / "src/mojo/Makefile").read_text(encoding="utf-8")
        expected_version = next(
            line.split(":=", 1)[1].strip()
            for line in makefile_text.splitlines()
            if line.startswith("EXPECTED_MOJO_VERSION :=")
        )
        cases = (
            ("ok", True, ""),
            ("nonzero-empty", False, "effective-target probe failed"),
            ("nonzero-with-triple", False, "effective-target probe failed"),
            ("empty-zero", False, "no valid target triple"),
            ("malformed-zero", False, "no valid target triple"),
            ("accel-stdout", False, "unexpected accelerator target"),
            ("accel-stderr", False, "unexpected accelerator target"),
        )
        for mode, should_pass, expected_error in cases:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                fake = _write_fake_mojo(Path(folder), mode=mode, expected_version=expected_version)
                env = {
                    **_clean_make_env(),
                    "ROCR_VISIBLE_DEVICES": "0",
                    "HIP_VISIBLE_DEVICES": "0",
                    "CUDA_VISIBLE_DEVICES": "0",
                }
                # When: verify-toolchain runs under MOJO_STANDALONE_CPU=1 with the fake compiler.
                result = subprocess.run(
                    (*_MAKE, "-s", "MOJO_STANDALONE_CPU=1", f"MOJO={fake}", "verify-toolchain"),
                    cwd=_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                # Then: masks reach both --version and the probe, and every probe failure refuses.
                if should_pass:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0, mode)
                    self.assertIn(expected_error, result.stderr)
                    self.assertNotIn("mask_mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
