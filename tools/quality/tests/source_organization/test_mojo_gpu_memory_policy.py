"""Permanent CPU-only enforcement for Mojo GPU memory-manager policy defaults."""

from __future__ import annotations

import re
import subprocess
import unittest
from dataclasses import dataclass
from pathlib import Path

from tools.quality.tests.native_toolchains.fixture_host_paths import (
    fixture_executable,
    fixture_rocm_env,
)

_ROOT = Path(__file__).resolve().parents[4]
_ENV_KEY = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT"
_C_POLICY_SYMBOL = "kamerton_mojo_max_gpu_apply_default_memory_policy"
_C_POLICY_PATH = "src/mojo/native/max_gpu_memory_policy.h"
_C_TRANSPORT_PATH = "src/mojo/native/max_gpu_query_transport.c"
_C_CPU_TRANSPORT_PATH = "src/mojo/native/max_gpu_query_transport_cpu_only.c"
_CAPABILITY_QUERY_PATH = "src/mojo/kamerton_mojo/engine/max_gpu/max_gpu_capability_query.mojo"
_VISIBILITY_QUERY_PATH = "src/mojo/kamerton_mojo/engine/max_gpu/max_gpu_visibility_query.mojo"
_NATIVE_PATHS_PATH = "src/mojo/kamerton_mojo/runner/native/native_paths.mojo"
_NATIVE_PROCESS_PATH = "src/mojo/kamerton_mojo/runner/native/native_process.mojo"
_SESSION_PROCESS_PATH = "src/mojo/kamerton_mojo/runner/session/process.mojo"
_GATE_FILES = ("src/mojo/Makefile", "src/mojo/quality-gates.mk", "spec/quality-gates.json")
_MIN_GPU_TEST_PROGRAMS = 35
_MIN_OPEN_CONTEXT_OVERLOADS = 2

_MOJO_MASK_RE = re.compile(
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|#[^\n]*'
)
_MOJO_COMMENT_RE = re.compile(r"#[^\n]*")
_DEF_HEADER_RE = re.compile(r"^([ \t]*)def\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_DEVICE_CONTEXT_CTOR_RE = re.compile(r"\bDeviceContext\s*\(")
_DEVICE_CONTEXT_ATTR_RE = re.compile(r"\bDeviceContext\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)(\s*\()?")
_DIRECT_BUFFER_OR_DRIVER_RE = re.compile(
    r"\b(?:DeviceBuffer|HostBuffer)\s*\(|\bmax\.driver\b|\bDeviceContext\s+as\b"
)
_C_SETENV_RE = re.compile(
    r'setenv\s*\(\s*"MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT"\s*,\s*"0"\s*,\s*0\s*\)'
)
_EXTERNAL_POLICY_CALL_RE = re.compile(
    r'external_call\s*\[\s*"kamerton_mojo_max_gpu_apply_default_memory_policy"\s*,\s*Int32\s*\]\s*\(\s*\)'
)


@dataclass(frozen=True, slots=True)
class _MojoFunction:
    name: str
    indent: int
    start_line: int
    end_line: int
    body_lines: tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class _GuardSpec:
    expected_path: str
    expected_fn: str
    missing_guard_code: str
    unguarded_code: str


_CTOR_GUARD = _GuardSpec(
    _CAPABILITY_QUERY_PATH,
    "open_max_gpu_device_context",
    "missing_guard_before_ctor",
    "unguarded_device_context_ctor",
)
_QUERY_GUARD = _GuardSpec(
    _VISIBILITY_QUERY_PATH,
    "query_max_visible_device_count",
    "missing_guard_before_query",
    "unguarded_device_context_number_of_devices",
)


def _mask_non_code(text: str) -> str:
    """Replace Mojo strings and comments with spaces while keeping line numbers intact."""
    return _MOJO_MASK_RE.sub(
        lambda match: "".join("\n" if ch == "\n" else " " for ch in match.group(0)), text
    )


def _signature_end_index(lines: list[str], start: int) -> int:
    depth = 0
    for cursor in range(start, len(lines)):
        for ch in lines[cursor]:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
        if depth == 0 and lines[cursor].rstrip().endswith(":"):
            return cursor
    return start


def _extract_functions(masked_text: str) -> list[_MojoFunction]:
    lines = masked_text.splitlines()
    functions: list[_MojoFunction] = []
    for index, line in enumerate(lines):
        header = _DEF_HEADER_RE.match(line)
        if not header:
            continue
        indent = len(header.group(1))
        sig_end = _signature_end_index(lines, index)
        end = sig_end + 1
        while end < len(lines):
            stripped = lines[end].lstrip(" \t")
            if stripped and (len(lines[end]) - len(stripped)) <= indent:
                break
            end += 1
        body = tuple((line_idx + 1, lines[line_idx]) for line_idx in range(sig_end + 1, end))
        functions.append(_MojoFunction(header.group(2), indent, index + 1, end, body))
    return functions


def _enclosing_function(functions: list[_MojoFunction], line_no: int) -> _MojoFunction | None:
    containing = [fn for fn in functions if fn.start_line <= line_no <= fn.end_line]
    return max(containing, key=lambda fn: (fn.indent, fn.start_line)) if containing else None


def _leading_unconditional_guard_line(function: _MojoFunction, symbol: str) -> int | None:
    """Return line number only when `symbol()` is the first unconditional body statement."""
    expected = re.compile(rf"^{re.escape(symbol)}\s*\(\s*\)\s*$")
    for line_no, text in function.body_lines:
        stripped = text.strip()
        if not stripped:
            continue
        indent = len(text) - len(text.lstrip(" \t"))
        return line_no if indent > function.indent and expected.match(stripped) else None
    return None


def _check_guarded_site(
    relative_path: str, line_no: int, functions: list[_MojoFunction], spec: _GuardSpec
) -> tuple[int, list[str]]:
    owner = _enclosing_function(functions, line_no)
    if relative_path != spec.expected_path or owner is None or owner.name != spec.expected_fn:
        return 0, [f"{relative_path}:{line_no}:{spec.unguarded_code}"]
    guard_line = _leading_unconditional_guard_line(
        owner, "apply_default_max_gpu_memory_manager_policy"
    )
    if guard_line is None or guard_line >= line_no:
        return 0, [f"{relative_path}:{line_no}:{spec.missing_guard_code}"]
    return 1, []


def _audit_device_context_file(relative_path: str, source: str) -> tuple[int, int, list[str]]:
    masked = _mask_non_code(source)
    functions = _extract_functions(masked)
    open_count = 0
    visibility_count = 0
    violations: list[str] = []
    for line_no, line in enumerate(masked.splitlines(), 1):
        if _DIRECT_BUFFER_OR_DRIVER_RE.search(line):
            violations.append(f"{relative_path}:{line_no}:unguarded_gpu_buffer_or_driver")
        if _DEVICE_CONTEXT_CTOR_RE.search(line):
            matched, issues = _check_guarded_site(relative_path, line_no, functions, _CTOR_GUARD)
            open_count += matched
            violations.extend(issues)
        for match in _DEVICE_CONTEXT_ATTR_RE.finditer(line):
            attr = match.group(1)
            if attr == "default_device_info" and match.group(2) is None:
                continue
            if attr != "number_of_devices":
                violations.append(f"{relative_path}:{line_no}:unguarded_device_context_{attr}")
                continue
            matched, issues = _check_guarded_site(relative_path, line_no, functions, _QUERY_GUARD)
            visibility_count += matched
            violations.extend(issues)
    return open_count, visibility_count, violations


def _audit_mojo_tree(files: dict[str, str]) -> tuple[int, int, list[str]]:
    total_open = 0
    total_visibility = 0
    violations: list[str] = []
    for relative_path, source in sorted(files.items()):
        open_count, visibility_count, issues = _audit_device_context_file(relative_path, source)
        total_open += open_count
        total_visibility += visibility_count
        violations.extend(issues)
    return total_open, total_visibility, violations


def _audit_entry_leading_guard(
    relative_path: str, source: str, function_name: str, guard_name: str
) -> list[str]:
    fn = next(
        (fn for fn in _extract_functions(_mask_non_code(source)) if fn.name == function_name), None
    )
    if fn is None:
        return [f"{relative_path}:missing_function:{function_name}"]
    if _leading_unconditional_guard_line(fn, guard_name) is None:
        return [f"{relative_path}:{function_name}:missing_unconditional_guard:{guard_name}"]
    return []


def _audit_single_source_policy(
    c_policy_source: str,
    capability_source: str,
    native_paths_source: str,
    shipping_files: dict[str, str],
) -> list[str]:
    violations: list[str] = []
    policy_idx = c_policy_source.find(f"{_C_POLICY_SYMBOL}(void)")
    if policy_idx < 0:
        violations.append(f"{_C_POLICY_PATH}:missing_{_C_POLICY_SYMBOL}")
    elif not _C_SETENV_RE.search(c_policy_source[policy_idx:]):
        violations.append(f"{_C_POLICY_PATH}:invalid_default_or_overwrite_policy")
    violations.extend(
        f"{transport}:missing_memory_policy_include"
        for transport in (_C_TRANSPORT_PATH, _C_CPU_TRANSPORT_PATH)
        if '#include "max_gpu_memory_policy.h"' not in shipping_files.get(transport, "")
    )
    for path, src in (
        (_CAPABILITY_QUERY_PATH, capability_source),
        (_NATIVE_PATHS_PATH, native_paths_source),
    ):
        if not _EXTERNAL_POLICY_CALL_RE.search(_MOJO_COMMENT_RE.sub("", src)):
            violations.append(f"{path}:missing_external_policy_delegation")
    violations.extend(
        f"{path}:duplicate_memory_policy_env_key"
        for path, src in sorted(shipping_files.items())
        if path != _C_POLICY_PATH and _ENV_KEY in src
    )
    return violations


def _read_make_gpu_database() -> tuple[dict[str, str], dict[str, list[str]]]:
    cmd = (
        str(fixture_executable("make")),
        "--no-print-directory",
        "-f",
        "src/mojo/Makefile",
        "-p",
        "-q",
        "-n",
        "verify-mojo-cpu-target",
    )
    completed = subprocess.run(
        cmd, cwd=_ROOT, env=fixture_rocm_env(), capture_output=True, text=True, check=False
    )
    variables: dict[str, str] = {}
    recipes: dict[str, list[str]] = {}
    active_target: str | None = None
    for raw in completed.stdout.splitlines():
        if raw.startswith("\t") and active_target is not None:
            recipes[active_target].append(raw)
        elif not raw:
            active_target = None
        elif not raw.startswith(("#", " ")):
            assign = re.match(r"^([A-Za-z0-9_]+)\s*:?=\s*(.*)$", raw)
            if assign:
                variables[assign.group(1)] = assign.group(2).strip()
            elif ":" in raw and "=" not in raw.split(":", 1)[0]:
                active_target = raw.split(":", 1)[0].strip()
                recipes.setdefault(active_target, [])
    return variables, recipes


def _audit_gpu_test_wiring(
    variables: dict[str, str], recipes: dict[str, list[str]], gate_texts: dict[str, str]
) -> tuple[int, list[str]]:
    violations: list[str] = []
    gpu_tests = variables.get("MOJO_GPU_TESTS", "").split()
    if _C_TRANSPORT_PATH not in variables.get("MAX_JIT_SUPPORT_SOURCES", "").split():
        violations.append("MAX_JIT_SUPPORT_SOURCES:missing_max_gpu_query_transport")
    violations.extend(
        f"{jit_target}:missing_jit_support_library"
        for jit_target in ("test-gpu", "test-gpu-strict")
        if "$(MAX_JIT_SUPPORT_LIBRARY)" not in "\n".join(recipes.get(jit_target, []))
    )
    calibrated = variables.get(
        "MOJO_CALIBRATED_GPU_CAPTURE_BINARY",
        "build/mojo/gpu-strict/calibrated_comparison_capture_gpu",
    )
    aot_targets = [*(f"build/mojo/gpu-strict/{Path(path).stem}" for path in gpu_tests), calibrated]
    violations.extend(
        f"{target}:missing_query_transport_object"
        for target in aot_targets
        if "$(MAX_QUERY_TRANSPORT_OBJECT)" not in "\n".join(recipes.get(target, []))
    )
    violations.extend(
        f"{path}:hardcodes_memory_policy_env_key"
        for path, text in sorted(gate_texts.items())
        if _ENV_KEY in text
    )
    return len(aot_targets), violations


def _tracked_files(*patterns: str) -> list[str]:
    completed = subprocess.run(
        (str(fixture_executable("git")), "ls-files", "--", *patterns),
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in completed.stdout.splitlines() if line]


class TestMojoGpuMemoryPolicy(unittest.TestCase):
    def test_should_guard_every_device_context_call_when_mojo_sources_are_audited(self) -> None:
        # Given: Tracked Mojo sources under src/mojo and planted bypass/conditional mutations.
        mojo_files = {
            path: (_ROOT / path).read_text(encoding="utf-8")
            for path in _tracked_files("src/mojo/*.mojo")
        }
        vis_src = mojo_files[_VISIBILITY_QUERY_PATH]
        conditional_vis_src = vis_src.replace(
            "    apply_default_max_gpu_memory_manager_policy()\n",
            "    if False:\n        apply_default_max_gpu_memory_manager_policy()\n",
            1,
        )
        planted_cases = (
            (
                "src/mojo/tests/max_gpu/synthetic_bypass_tests.mojo",
                "from max.gpu.host import DeviceContext\n"
                "def _bad() raises:\n    _ = DeviceContext()\n",
                "unguarded_device_context_ctor",
            ),
            (
                "src/mojo/tests/max_gpu/synthetic_query_tests.mojo",
                "from max.gpu.host import DeviceContext\n"
                'def _bad() -> Int:\n    return DeviceContext.number_of_devices(api="hip")\n',
                "unguarded_device_context_number_of_devices",
            ),
            (
                _CAPABILITY_QUERY_PATH,
                mojo_files[_CAPABILITY_QUERY_PATH].replace(
                    "    apply_default_max_gpu_memory_manager_policy()\n    return DeviceContext()",
                    "    return DeviceContext()",
                    1,
                ),
                "missing_guard_before_ctor",
            ),
            (
                _VISIBILITY_QUERY_PATH,
                vis_src.replace("    apply_default_max_gpu_memory_manager_policy()\n", "", 1),
                "missing_guard_before_query",
            ),
            (
                _VISIBILITY_QUERY_PATH,
                vis_src.replace(
                    "    apply_default_max_gpu_memory_manager_policy()\n"
                    '    return DeviceContext.number_of_devices(api="hip")',
                    '    var count = DeviceContext.number_of_devices(api="hip")\n'
                    "    apply_default_max_gpu_memory_manager_policy()\n"
                    "    return count",
                    1,
                ),
                "missing_guard_before_query",
            ),
            (_VISIBILITY_QUERY_PATH, conditional_vis_src, "missing_guard_before_query"),
        )
        # When: Live sources, conditional-only visibility guard, and all planted bypasses run.
        open_count, visibility_count, live_violations = _audit_mojo_tree(mojo_files)
        cond_open, cond_vis, cond_issues = _audit_device_context_file(
            _VISIBILITY_QUERY_PATH, conditional_vis_src
        )
        # Then: Live sources pass cleanly; conditional-only and unguarded bypasses all fail.
        self.assertGreaterEqual(open_count, _MIN_OPEN_CONTEXT_OVERLOADS)
        self.assertEqual(visibility_count, 1)
        self.assertEqual(live_violations, [])
        self.assertEqual((cond_open, cond_vis), (0, 0))
        self.assertEqual(len(cond_issues), 1)
        self.assertIn("missing_guard_before_query", cond_issues[0])
        for target_path, mutated_src, expected_code in planted_cases:
            _, _, caught = _audit_mojo_tree({**mojo_files, target_path: mutated_src})
            self.assertEqual(len(caught), 1, expected_code)
            self.assertIn(expected_code, caught[0])

    def test_should_apply_single_source_policy_when_shipping_and_session_entrypoints_start(
        self,
    ) -> None:
        # Given: Single-source C policy header, Mojo wrappers, native CLI entry, and session entry.
        c_policy = (_ROOT / _C_POLICY_PATH).read_text(encoding="utf-8")
        capability = (_ROOT / _CAPABILITY_QUERY_PATH).read_text(encoding="utf-8")
        native_paths = (_ROOT / _NATIVE_PATHS_PATH).read_text(encoding="utf-8")
        native_process = (_ROOT / _NATIVE_PROCESS_PATH).read_text(encoding="utf-8")
        session_process = (_ROOT / _SESSION_PROCESS_PATH).read_text(encoding="utf-8")
        shipping = {
            path: (_ROOT / path).read_text(encoding="utf-8")
            for path in _tracked_files("src/mojo/kamerton_mojo/*", "src/mojo/native/*")
        }
        guard = "apply_default_max_gpu_memory_manager_env"
        # When: Live entry guards, single-source C policy, and planted regressions are checked.
        native_issues = _audit_entry_leading_guard(
            _NATIVE_PROCESS_PATH, native_process, "run_native_engine_process", guard
        )
        session_issues = _audit_entry_leading_guard(
            _SESSION_PROCESS_PATH, session_process, "run_session", guard
        )
        policy_issues = _audit_single_source_policy(c_policy, capability, native_paths, shipping)
        dropped_session = _audit_entry_leading_guard(
            _SESSION_PROCESS_PATH,
            session_process.replace(f"    {guard}()\n", "", 1),
            "run_session",
            guard,
        )
        conditional_session = _audit_entry_leading_guard(
            _SESSION_PROCESS_PATH,
            session_process.replace(f"    {guard}()\n", f"    if False:\n        {guard}()\n", 1),
            "run_session",
            guard,
        )
        clobber_override = _audit_single_source_policy(
            c_policy.replace('"0", 0)', '"0", 1)', 1), capability, native_paths, shipping
        )
        duplicate_env = _audit_single_source_policy(
            c_policy,
            capability,
            native_paths,
            {**shipping, "src/mojo/kamerton_mojo/synthetic.mojo": f'"{_ENV_KEY}"\n'},
        )
        # Then: Single-source C policy with overwrite=0 guards both entries and mutations fail.
        self.assertEqual(native_issues, [])
        self.assertEqual(session_issues, [])
        self.assertEqual(policy_issues, [])
        self.assertEqual(len(dropped_session), 1)
        self.assertIn("missing_unconditional_guard", dropped_session[0])
        self.assertEqual(len(conditional_session), 1)
        self.assertIn("missing_unconditional_guard", conditional_session[0])
        self.assertEqual(len(clobber_override), 1)
        self.assertIn("invalid_default_or_overwrite_policy", clobber_override[0])
        self.assertEqual(len(duplicate_env), 1)
        self.assertIn("duplicate_memory_policy_env_key", duplicate_env[0])

    def test_should_link_memory_policy_and_keep_gates_pure_when_mojo_gpu_tests_are_audited(
        self,
    ) -> None:
        # Given: Make's evaluated GPU test recipes and the live Mojo gate/Makefile definitions.
        variables, recipes = _read_make_gpu_database()
        gate_texts = {path: (_ROOT / path).read_text(encoding="utf-8") for path in _GATE_FILES}
        tracked_mojo = set(_tracked_files("src/mojo/*.mojo"))
        gpu_sources = [
            *variables.get("MOJO_GPU_TESTS", "").split(),
            "src/mojo/tests/calibrated/calibrated_comparison_capture_gpu.mojo",
        ]
        # When: Live GPU test linkage, gate env purity, and planted wiring regressions are audited.
        covered_count, live_violations = _audit_gpu_test_wiring(variables, recipes, gate_texts)
        missing_sources = [path for path in gpu_sources if path not in tracked_mojo]
        missing_aot_link = {
            **recipes,
            "build/mojo/gpu-strict/max_gpu_loss_tests": [
                line.replace("$(MAX_QUERY_TRANSPORT_OBJECT)", "")
                for line in recipes["build/mojo/gpu-strict/max_gpu_loss_tests"]
            ],
        }
        missing_jit_link = {
            **recipes,
            "test-gpu": [
                line.replace("$(MAX_JIT_SUPPORT_LIBRARY)", "") for line in recipes["test-gpu"]
            ],
        }
        injected_gate = {
            **gate_texts,
            "src/mojo/Makefile": gate_texts["src/mojo/Makefile"] + f"\nexport {_ENV_KEY}=0\n",
        }
        _, aot_caught = _audit_gpu_test_wiring(variables, missing_aot_link, gate_texts)
        _, jit_caught = _audit_gpu_test_wiring(variables, missing_jit_link, gate_texts)
        _, gate_caught = _audit_gpu_test_wiring(variables, recipes, injected_gate)
        # Then: All GPU AOT and JIT test paths link the policy, gates stay pure, and gaps fail.
        self.assertGreater(covered_count, _MIN_GPU_TEST_PROGRAMS)
        self.assertEqual(missing_sources, [])
        self.assertEqual(live_violations, [])
        self.assertEqual(
            aot_caught,
            ["build/mojo/gpu-strict/max_gpu_loss_tests:missing_query_transport_object"],
        )
        self.assertEqual(jit_caught, ["test-gpu:missing_jit_support_library"])
        self.assertEqual(gate_caught, ["src/mojo/Makefile:hardcodes_memory_policy_env_key"])


if __name__ == "__main__":
    unittest.main()
