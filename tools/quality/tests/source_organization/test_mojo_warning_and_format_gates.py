"""Permanent enforcement checks for Mojo --Werror and formatting coverage."""

from __future__ import annotations

import json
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
_MOJO_MAKEFILES = ("src/mojo/Makefile", "src/mojo/quality-gates.mk")
_QUALITY_GATES_PATH = "spec/quality-gates.json"
_CLANG_TIDY_CONFIG = "src/mojo/.clang-tidy"
_MAKE_ARGS = ("--no-print-directory", "-f", "src/mojo/Makefile")
_MAKE_GATE_ARGC = 4
_MIN_MOJO_RECIPE_INVOCATIONS = 23
_MIN_EXPANDED_MOJO_RULES = 200
_MIN_C_COMPILER_INVOCATIONS = 10
_MOJO_INVOCATION_RE = re.compile(
    r'(?:"?\$\$?\(MOJO\)"?|(?:^|[\s;&|(,])["\']?mojo["\']?)\s+(?:build|run|package)\b'
    r'|(?:"?\$\$?\(MOJO\)"?|(?:^|[;&|(,])\s*["\']?mojo["\']?)\s+test\b'
)
_MOJO_TEMPLATE_INVOCATION_RE = re.compile(r'"?\$\$\(MOJO\)"?\s+(?:build|run|test|package)\b')
_C_TOOL_INVOCATION_RE = re.compile(r'"\$\((?:CC|CLANG_TIDY)\)"')
_STRAY_MOJO_RE = re.compile(
    r'(?:["\']mojo["\']\s*,\s*["\'](?:build|run|test|package)["\']'
    r"|\bmojo\s+(?:build|run|test|package)\b)"
)
_MOJO_GATE_KEYS = ("build", "typecheck", "test", "format", "lint")


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash-continued Makefile lines, preserving the opening line number."""
    raw_lines = text.splitlines()
    joined: list[tuple[int, str]] = []
    index = 0
    while index < len(raw_lines):
        start_line = index + 1
        current = raw_lines[index]
        while current.rstrip().endswith("\\") and index + 1 < len(raw_lines):
            index += 1
            current = current.rstrip()[:-1] + " " + raw_lines[index].strip()
        joined.append((start_line, current))
        index += 1
    return joined


def _mojo_invocations(relative_path: str, text: str) -> list[tuple[str, int, str]]:
    invocations: list[tuple[str, int, str]] = []
    for line_no, line in _logical_lines(text):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        if _MOJO_INVOCATION_RE.search(stripped):
            invocations.append((relative_path, line_no, stripped))
    return invocations


def _mojo_werror_violations(path: str, line_no: int, command: str) -> list[str]:
    expected_var = (
        "$$(MOJO_WERROR_FLAGS)"
        if _MOJO_TEMPLATE_INVOCATION_RE.search(command)
        else "$(MOJO_WERROR_FLAGS)"
    )
    issues: list[str] = []
    if expected_var not in command:
        issues.append(f"{path}:{line_no}:missing_werror_switch")
    if "--Werror" in command:
        issues.append(f"{path}:{line_no}:literal_werror_bypasses_switch")
    return issues


def _audit_mojo_werror_recipes(files: dict[str, str]) -> tuple[int, list[str]]:
    total = 0
    violations: list[str] = []
    for relative_path, text in files.items():
        for path, line_no, command in _mojo_invocations(relative_path, text):
            total += 1
            violations.extend(_mojo_werror_violations(path, line_no, command))
    return total, violations


def _expanded_mojo_rules(recipes: dict[str, list[str]]) -> list[tuple[str, str]]:
    return [
        (target, line)
        for target, lines in recipes.items()
        for line in lines
        if _MOJO_INVOCATION_RE.search(line)
    ]


def _effective_override_werror_leaks(
    recipes: dict[str, list[str]], override_value: str
) -> list[str]:
    leaks: list[str] = []
    for target, line in _expanded_mojo_rules(recipes):
        effective = line.replace("$(MOJO_WERROR_FLAGS)", override_value)
        if "--Werror" in effective:
            leaks.append(target)
    return leaks


def _dry_run_mojo_command(
    target: str, assume_old: tuple[str, ...], extra_args: tuple[str, ...] = ()
) -> str:
    old_flags = [flag for prereq in assume_old for flag in ("-o", prereq)]
    cmd = (
        str(fixture_executable("make")),
        *_MAKE_ARGS,
        "-n",
        "-B",
        *old_flags,
        *extra_args,
        target,
    )
    return subprocess.run(
        cmd, cwd=_ROOT, env=fixture_rocm_env(), capture_output=True, text=True, check=True
    ).stdout


def _missing_c_werror(files: dict[str, str]) -> tuple[int, list[str]]:
    total = 0
    missing: list[str] = []
    for relative_path, text in files.items():
        for line_no, line in _logical_lines(text):
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            if _C_TOOL_INVOCATION_RE.search(stripped):
                total += 1
                if "-Werror" not in stripped:
                    missing.append(f"{relative_path}:{line_no}")
    return total, missing


def _query_make_database(
    extra_args: tuple[str, ...] = (),
) -> tuple[dict[str, str], dict[str, list[str]]]:
    cmd = (
        str(fixture_executable("make")),
        *_MAKE_ARGS,
        *extra_args,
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
    current_target: str | None = None
    for line in completed.stdout.splitlines():
        if line.startswith("\t") and current_target is not None:
            recipes[current_target].append(line)
            continue
        if not line:
            current_target = None
            continue
        if line.startswith(("#", " ")):
            continue
        for sep in (" := ", " = "):
            if sep in line and ":" not in line.split(sep, 1)[0]:
                name, value = line.split(sep, 1)
                variables[name.strip()] = value.strip()
                break
        else:
            if ":" in line and "=" not in line.split(":", 1)[0]:
                current_target = line.split(":", 1)[0].strip()
                recipes.setdefault(current_target, [])
    return variables, recipes


def _validate_quality_gates_mojo(
    component: dict[str, object],
    known_targets: set[str],
) -> list[str]:
    findings: list[str] = []
    gates_obj = component.get("gates")
    if not isinstance(gates_obj, dict):
        return ["mojo component missing gates mapping"]
    for gate_name in _MOJO_GATE_KEYS:
        commands_obj = gates_obj.get(gate_name)
        if not isinstance(commands_obj, list) or not commands_obj:
            findings.append(f"missing gate commands for mojo.{gate_name}")
            continue
        for command in commands_obj:
            findings.extend(_validate_one_gate_command(gate_name, command, known_targets))
    return findings


def _validate_one_gate_command(
    gate_name: str,
    command: object,
    known_targets: set[str],
) -> list[str]:
    if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
        return [f"invalid argv for mojo.{gate_name}"]
    if any(part.startswith("MOJO_WERROR_FLAGS=") for part in command):
        return [f"mojo.{gate_name} overrides MOJO_WERROR_FLAGS"]
    if command[:3] == ["make", "-f", "src/mojo/Makefile"] and len(command) == _MAKE_GATE_ARGC:
        target = command[3]
        if target not in known_targets:
            return [f"mojo.{gate_name} target not found in Makefile: {target}"]
        return []
    joined = " ".join(command)
    if _MOJO_INVOCATION_RE.search(joined) and "--Werror" not in command:
        return [f"raw mojo command missing --Werror in mojo.{gate_name}"]
    return [f"unexpected non-Makefile command in mojo.{gate_name}: {joined}"]


@dataclass(frozen=True, slots=True)
class _FormatCoverageInput:
    format_recipe: list[str]
    tracked_mojo: list[str]
    tracked_c: list[str]
    tracked_h: list[str]
    make_c_files: list[str]
    make_h_files: list[str]


def _validate_format_coverage(coverage: _FormatCoverageInput) -> list[str]:
    findings: list[str] = []
    mblack_lines = [line for line in coverage.format_recipe if '"$(MBLACK)"' in line]
    if not mblack_lines:
        findings.append("format-mojo missing mblack invocation")
    else:
        mblack = mblack_lines[0]
        required_tokens = ("--target-version mojo", "--check", r"--include '\.mojo$$'", "src/mojo")
        findings.extend(
            f"format-mojo mblack missing {token}"
            for token in required_tokens
            if token not in mblack
        )
    escaped_mojo = [path for path in coverage.tracked_mojo if not path.startswith("src/mojo/")]
    if escaped_mojo:
        findings.append(f".mojo files outside src/mojo format root: {escaped_mojo}")
    clang_lines = [line for line in coverage.format_recipe if '"$(CLANG_FORMAT)"' in line]
    if not clang_lines:
        findings.append("format-mojo missing clang-format invocation")
    else:
        clang_cmd = clang_lines[0]
        clang_tokens = ("--dry-run", "--Werror", "$(MOJO_C_FILES)", "$(MOJO_C_HEADERS)")
        findings.extend(
            f"format-mojo clang-format missing {token}"
            for token in clang_tokens
            if token not in clang_cmd
        )
    if sorted(coverage.make_c_files) != sorted(coverage.tracked_c):
        findings.append(
            f"MOJO_C_FILES drift: make={coverage.make_c_files} tracked={coverage.tracked_c}"
        )
    if sorted(coverage.make_h_files) != sorted(coverage.tracked_h):
        findings.append(
            f"MOJO_C_HEADERS drift: make={coverage.make_h_files} tracked={coverage.tracked_h}"
        )
    return findings


def _git_tracked_files(*prefixes: str) -> list[str]:
    completed = subprocess.run(
        (str(fixture_executable("git")), "ls-files", "--", *prefixes),
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in completed.stdout.splitlines() if line]


def _find_unflagged_mojo_in_text(relative_path: str, text: str) -> list[str]:
    violations: list[str] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        if _STRAY_MOJO_RE.search(stripped) and "--Werror" not in stripped:
            violations.append(f"{relative_path}:{line_no}")
    return violations


def _scan_tooling_for_unflagged_mojo(root: Path, tracked_paths: list[str]) -> list[str]:
    violations: list[str] = []
    for relative_path in tracked_paths:
        if relative_path in _MOJO_MAKEFILES:
            continue
        suffix = Path(relative_path).suffix
        if suffix not in {".py", ".mk", ".sh", ".json", ".cmake"}:
            continue
        text = (root / relative_path).read_text(encoding="utf-8")
        violations.extend(_find_unflagged_mojo_in_text(relative_path, text))
    return violations


class TestMojoWarningAndFormatGates(unittest.TestCase):
    def test_should_enforce_werror_on_all_mojo_recipes_when_makefiles_are_audited(self) -> None:
        # Given: The live Mojo Makefiles and clang-tidy configuration.
        files = {path: (_ROOT / path).read_text(encoding="utf-8") for path in _MOJO_MAKEFILES}
        tidy_config = (_ROOT / _CLANG_TIDY_CONFIG).read_text(encoding="utf-8")
        # When: Live recipes and planted removals or retained literal --Werror flags are audited.
        mojo_count, mojo_issues = _audit_mojo_werror_recipes(files)
        c_count, c_missing = _missing_c_werror(files)
        mutated_direct = {
            **files,
            "src/mojo/quality-gates.mk": files["src/mojo/quality-gates.mk"].replace(
                "$(MOJO_MAX_TARGET_FLAGS) $(MOJO_WERROR_FLAGS)",
                "$(MOJO_MAX_TARGET_FLAGS)",
                1,
            ),
        }
        mutated_template = {
            **files,
            "src/mojo/Makefile": files["src/mojo/Makefile"].replace(
                "$$(MOJO_CPU_TARGET_FLAGS) $$(MOJO_WERROR_FLAGS)",
                "$$(MOJO_CPU_TARGET_FLAGS)",
                1,
            ),
        }
        retained_direct = {
            **files,
            "src/mojo/quality-gates.mk": files["src/mojo/quality-gates.mk"].replace(
                "$(MOJO_MAX_TARGET_FLAGS) $(MOJO_WERROR_FLAGS)",
                "$(MOJO_MAX_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --Werror",
                1,
            ),
        }
        retained_template = {
            **files,
            "src/mojo/Makefile": files["src/mojo/Makefile"].replace(
                "$$(MOJO_CPU_TARGET_FLAGS) $$(MOJO_WERROR_FLAGS)",
                "$$(MOJO_CPU_TARGET_FLAGS) $$(MOJO_WERROR_FLAGS) --Werror",
                1,
            ),
        }
        _, direct_caught = _audit_mojo_werror_recipes(mutated_direct)
        _, template_caught = _audit_mojo_werror_recipes(mutated_template)
        _, retained_direct_caught = _audit_mojo_werror_recipes(retained_direct)
        _, retained_template_caught = _audit_mojo_werror_recipes(retained_template)
        # Then: Live recipes use only the switch variable, and omissions or literal flags fail.
        self.assertGreaterEqual(mojo_count, _MIN_MOJO_RECIPE_INVOCATIONS)
        self.assertEqual(mojo_issues, [])
        self.assertGreaterEqual(c_count, _MIN_C_COMPILER_INVOCATIONS)
        self.assertEqual(c_missing, [])
        self.assertIn("WarningsAsErrors: '*'", tidy_config)
        self.assertEqual(len(direct_caught), 1)
        self.assertTrue(direct_caught[0].endswith(":missing_werror_switch"))
        self.assertEqual(len(template_caught), 1)
        self.assertTrue(template_caught[0].endswith(":missing_werror_switch"))
        self.assertEqual(len(retained_direct_caught), 1)
        self.assertTrue(retained_direct_caught[0].endswith(":literal_werror_bypasses_switch"))
        self.assertEqual(len(retained_template_caught), 1)
        self.assertTrue(retained_template_caught[0].endswith(":literal_werror_bypasses_switch"))

    def test_should_enable_werror_by_default_and_expose_off_switch_when_make_expands(
        self,
    ) -> None:
        # Given: Make's evaluated rule database with defaults and with MOJO_WERROR_FLAGS=.
        default_vars, default_recipes = _query_make_database()
        override_vars, override_recipes = _query_make_database(("MOJO_WERROR_FLAGS=",))
        # When: Default rules, override rules, effective dry-runs, and a planted leak are checked.
        default_rules = _expanded_mojo_rules(default_recipes)
        missing_switch = [
            target for target, line in default_rules if "$(MOJO_WERROR_FLAGS)" not in line
        ]
        literal_default = [target for target, line in default_rules if "--Werror" in line]
        override_value = override_vars.get("MOJO_WERROR_FLAGS", "UNSET")
        override_leaks = _effective_override_werror_leaks(override_recipes, override_value)
        planted_override = {
            **override_recipes,
            "build/mojo/ordinary_session_transport_tests": [
                line.replace("$(MOJO_WERROR_FLAGS)", "$(MOJO_WERROR_FLAGS) --Werror", 1)
                for line in override_recipes["build/mojo/ordinary_session_transport_tests"]
            ],
        }
        planted_leaks = _effective_override_werror_leaks(planted_override, override_value)
        dry_run_specs = (
            ("build/mojo/ordinary_session_transport_tests", ("build/mojo/.mojo-inputs.sha256",)),
            ("build/mojo/cpu/execution_target_tests", ("build/mojo/.mojo-inputs.sha256",)),
            (
                "typecheck-mojo-engine",
                ("verify-mojo-target-accelerator", "verify-max-toolchain"),
            ),
        )
        # Then: Defaults emit --Werror via the switch, overrides drop it completely, leaks fail.
        self.assertEqual(default_vars.get("MOJO_WERROR_FLAGS"), "--Werror")
        self.assertEqual(override_value, "")
        self.assertGreaterEqual(len(default_rules), _MIN_EXPANDED_MOJO_RULES)
        self.assertEqual(missing_switch, [])
        self.assertEqual(literal_default, [])
        self.assertEqual(override_leaks, [])
        self.assertEqual(planted_leaks, ["build/mojo/ordinary_session_transport_tests"])
        for target, assume_old in dry_run_specs:
            base_args = ("MOJO_MAX_TARGET_ACCELERATOR=gfx1151",)
            default_cmd = _dry_run_mojo_command(target, assume_old, base_args)
            override_cmd = _dry_run_mojo_command(
                target, assume_old, (*base_args, "MOJO_WERROR_FLAGS=")
            )
            self.assertIn("--Werror", default_cmd, target)
            self.assertNotIn("--Werror", override_cmd, target)

    def test_should_enforce_werror_routes_when_quality_gates_spec_is_audited(self) -> None:
        # Given: The registered mojo component in spec/quality-gates.json and live Make targets.
        _, recipes = _query_make_database()
        known_targets = set(recipes)
        spec = json.loads((_ROOT / _QUALITY_GATES_PATH).read_text(encoding="utf-8"))
        mojo_component = next(
            row for row in spec["components"] if row.get("component_id") == "mojo"
        )
        # When: Live spec routes and planted negative controls are validated.
        live_findings = _validate_quality_gates_mojo(mojo_component, known_targets)
        raw_build_mutation = {
            **mojo_component,
            "gates": {
                **mojo_component["gates"],
                "build": [["mojo", "build", "src/mojo/kamerton-engine-mojo.mojo"]],
            },
        }
        override_mutation = {
            **mojo_component,
            "gates": {
                **mojo_component["gates"],
                "build": [["make", "-f", "src/mojo/Makefile", "MOJO_WERROR_FLAGS=", "Release"]],
            },
        }
        raw_caught = _validate_quality_gates_mojo(raw_build_mutation, known_targets)
        override_caught = _validate_quality_gates_mojo(override_mutation, known_targets)
        # Then: Live spec passes cleanly and both planted bypasses are rejected.
        self.assertEqual(live_findings, [])
        self.assertEqual(
            mojo_component["gates"]["format"],
            [["make", "-f", "src/mojo/Makefile", "format-mojo"]],
        )
        self.assertEqual(len(raw_caught), 1)
        self.assertIn("--Werror", raw_caught[0])
        self.assertEqual(len(override_caught), 1)
        self.assertIn("MOJO_WERROR_FLAGS", override_caught[0])

    def test_should_cover_all_mojo_and_native_c_files_when_format_gate_is_audited(self) -> None:
        # Given: Tracked .mojo/.c/.h files and Make's live format-mojo rule.
        variables, recipes = _query_make_database()
        tracked_mojo = _git_tracked_files("*.mojo")
        tracked_c = _git_tracked_files("src/mojo/*.c")
        tracked_h = _git_tracked_files("src/mojo/*.h")
        make_c = variables.get("MOJO_C_FILES", "").split()
        make_h = variables.get("MOJO_C_HEADERS", "").split()
        format_recipe = recipes.get("format-mojo", [])
        # When: Live coverage and planted escape controls are evaluated.
        live = _FormatCoverageInput(
            format_recipe=format_recipe,
            tracked_mojo=tracked_mojo,
            tracked_c=tracked_c,
            tracked_h=tracked_h,
            make_c_files=make_c,
            make_h_files=make_h,
        )
        live_findings = _validate_format_coverage(live)
        escaped_mojo = _validate_format_coverage(
            _FormatCoverageInput(
                format_recipe=format_recipe,
                tracked_mojo=[*tracked_mojo, "src/other/unformatted.mojo"],
                tracked_c=tracked_c,
                tracked_h=tracked_h,
                make_c_files=make_c,
                make_h_files=make_h,
            )
        )
        dropped_c = _validate_format_coverage(
            _FormatCoverageInput(
                format_recipe=format_recipe,
                tracked_mojo=tracked_mojo,
                tracked_c=tracked_c,
                tracked_h=tracked_h,
                make_c_files=make_c[:-1],
                make_h_files=make_h,
            )
        )
        no_check_flag = _validate_format_coverage(
            _FormatCoverageInput(
                format_recipe=[line.replace("--check", "") for line in format_recipe],
                tracked_mojo=tracked_mojo,
                tracked_c=tracked_c,
                tracked_h=tracked_h,
                make_c_files=make_c,
                make_h_files=make_h,
            )
        )
        # Then: Every tracked Mojo and native C/H source is covered, and escapes fail.
        self.assertGreater(len(tracked_mojo), 0)
        self.assertEqual(live_findings, [])
        self.assertEqual(len(escaped_mojo), 1)
        self.assertEqual(len(dropped_c), 1)
        self.assertEqual(len(no_check_flag), 1)

    def test_should_reject_stray_unflagged_mojo_commands_when_tooling_sources_are_scanned(
        self,
    ) -> None:
        # Given: Tracked tooling and Mojo host scripts outside the Mojo Makefiles.
        tracked = _git_tracked_files("src/mojo", "tools/quality/src", "tools/test-harness/src")
        planted_snippet = 'subprocess.run(["mojo", "build", "demo.mojo"], check=True)\n'
        # When: Live scripts and a planted unflagged invocation are scanned.
        violations = _scan_tooling_for_unflagged_mojo(_ROOT, tracked)
        planted_caught = _find_unflagged_mojo_in_text("synthetic/demo.py", planted_snippet)
        # Then: Zero live unflagged invocations exist and the planted one fails.
        self.assertEqual(violations, [])
        self.assertEqual(planted_caught, ["synthetic/demo.py:1"])


if __name__ == "__main__":
    unittest.main()
