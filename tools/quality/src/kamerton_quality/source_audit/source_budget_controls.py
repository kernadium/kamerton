"""Existing source-audit controls, once per checker/ceiling, wired to every component."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import tempfile
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from kamerton_build.adapters.cpp import rocm_root

from ..csharp.audit import audit_csharp_file, csharp_source_spans, mask_csharp_non_code
from ..gate_registry import QualityComponent, RegistryError, SourceBudgets
from ..manual_core.manual_core_optimizer_device_julia_lexical import lex_julia
from ..source_ownership.source_ownership_roots import HARDWARE_LIMITS_COMPONENT_ID
from ..test_contracts.cpp_test_contract import mask_cpp_non_code
from .mojo_c_source_audit import audit_mojo_c_file
from .mojo_source_audit import audit_mojo_file
from .mojo_source_spans import mojo_source_spans
from .source_audit import SourceFinding, audit_python_file
from .source_audit_cpp import CONTROL_PATHS, audit_cpp_file, cpp_declarations, cpp_source_paths
from .source_audit_julia import _parsed_spans, audit_julia_file
from .source_audit_rust import audit_rust_file
from .source_audit_rust_lexical import mask_rust_non_code, rust_source_spans
from .source_audit_spans import python_source_spans
from .source_exceptions import exception_count, hash_comments, masked_comments

CEILINGS = {
    "SOURCE_MODULE_SIZE": "source_lines",
    "SOURCE_FUNCTION_SIZE": "function_lines",
    "SOURCE_CLASS_SIZE": "class_lines",
    "SOURCE_COMPLEXITY": "mccabe",
}
_AUDITS: dict[str, tuple[str, Callable[[Path, SourceBudgets], list[SourceFinding]]]] = {
    "python": (".py", audit_python_file),
    "csharp": (".cs", audit_csharp_file),
    "rust": (".rs", audit_rust_file),
    "julia": (".jl", audit_julia_file),
    "mojo": (".mojo", audit_mojo_file),
    "c": (".c", audit_mojo_c_file),
    "cpp": (".cpp", audit_cpp_file),
}


def component_language(component: QualityComponent) -> str:
    if (
        component.path.parts[:2] == ("src", "cpp")
        or component.component_id == HARDWARE_LIMITS_COMPONENT_ID
    ):
        return "cpp"
    return {"dotnet": "csharp", "rust": "rust", "julia": "julia", "mojo": "mojo"}.get(
        component.path.parts[1]
        if len(component.path.parts) > 1 and component.path.parts[0] == "src"
        else "",
        "python",
    )


def budget_fixture(language: str, rule: str, budgets: SourceBudgets) -> str:
    """A minimal clean control or adjacent violation of the actual registered ceiling."""
    if rule == "SOURCE_MODULE_SIZE":
        declaration = (
            "additional_value_{index} = 1\n"
            if language in {"python", "julia"}
            else "var additional_value_{index}: Int = 1\n"
            if language == "mojo"
            else "const ADDITIONAL_VALUE_{index}: usize = 1;\n"
            if language == "rust"
            else "int additional_value_{index};\n"
        )
        return budget_fixture(language, "", budgets) + "".join(
            declaration.format(index=index) for index in range(budgets.source_lines)
        )
    repeats = getattr(budgets, CEILINGS[rule]) if rule else 1
    if language in {"python", "mojo", "julia"}:
        function = "function" if language == "julia" else "fn" if language == "mojo" else "def"
        ending = "end\n" if language == "julia" else ""
        argument = "value_name: Int" if language == "mojo" else "value_name"
        result = " -> Int" if language == "mojo" else ""
        colon = "" if language == "julia" else ":"
        header = f"{function} readable({argument}){result}{colon}\n"
        if rule == "SOURCE_CLASS_SIZE":
            keyword = "class" if language == "python" else "struct"
            body = (
                "    value_name = 1\n"
                if language == "python"
                else "    field_{index}::Int\n"
                if language == "julia"
                else "    var field_{index}: Int\n"
            )
            return (
                f"{keyword} Oversized{'' if language == 'julia' else ':'}\n"
                + "".join(body.format(index=index) for index in range(repeats))
                + ending
            )
        body = "    value_name = 1\n"
        if rule == "SOURCE_COMPLEXITY":
            body = "    if value_name == {index}" + (
                "\n        value_name = 1\n    end\n"
                if language == "julia"
                else ":\n        value_name = 1\n"
            )
        return (
            header
            + "".join(body.format(index=index) for index in range(repeats))
            + "    return value_name\n"
            + ending
        )
    if rule == "SOURCE_CLASS_SIZE":
        header = "struct Oversized {\n"
        field = "    field_{index}: usize,\n" if language == "rust" else "    int field_{index};\n"
        record = header + "".join(field.format(index=index) for index in range(repeats)) + "};\n"
        return record + (budget_fixture(language, "", budgets) if language == "c" else "")
    header = (
        "fn readable(mut value_name: usize) -> usize {\n"
        if language == "rust"
        else "public int Readable(int value_name) {\n"
        if language == "csharp"
        else "int readable(int value_name) {\n"
    )
    body = (
        "    value_name = 1;\n"
        if rule != "SOURCE_COMPLEXITY"
        else "    if (value_name == {index}) {{ value_name = 1; }}\n"
    )
    return (
        header
        + "".join(body.format(index=index) for index in range(repeats))
        + "    return value_name;\n}\n"
    )


def require_checker_control(
    directory: Path, language: str, rule: str, budgets: SourceBudgets
) -> None:
    suffix, audit = _AUDITS[language]
    path = directory / f"{language}_{rule}{suffix}"
    path.write_text(budget_fixture(language, "", budgets), encoding="utf-8")
    if audit(path, budgets):
        raise RegistryError(f"source budget clean control failed: {language}/{rule}")
    path.write_text(budget_fixture(language, rule, budgets), encoding="utf-8")
    if not any(finding.rule_id == rule for finding in audit(path, budgets)):
        raise RegistryError(f"source budget violation did not fire: {language}/{rule}")


def require_cpp_configuration(source: str, budgets: SourceBudgets) -> None:
    """Bind ordinary enablement independently of the forced-on native negative invocation."""
    match = re.search(
        r"\AChecks: >\n(?P<checks>(?:[ \t]+[^\n]*\n)+)WarningsAsErrors: ['\"]\*['\"]\n", source
    )
    if match is None or re.search(r"(?m)^InheritParentConfig:|[&*][A-Za-z_]", source):
        raise RegistryError("C++ ordinary clang-tidy configuration shape differs")
    enabled = False
    for pattern in match["checks"].replace("\n", "").replace(" ", "").split(","):
        if fnmatch.fnmatchcase("readability-function-size", pattern.removeprefix("-")):
            enabled = not pattern.startswith("-")
    options = re.findall(r"(?m)^\s+readability-function-size\.(\w+):\s*(.+)$", source)
    options = [(name, value.strip("'\"")) for name, value in options]
    # Function length is the code-line audit's; a native physical LineThreshold would compete.
    if (
        not enabled
        or dict(options) != {"BranchThreshold": str(budgets.mccabe)}
        or len(options) != len(dict(options))
    ):
        raise RegistryError("C++ ordinary function-size enablement or branch-only ceiling differs")


def _rocm_tidy_executable(
    root: Path, arguments: Sequence[str], caches: Sequence[Path], *, expected_toolchain: str
) -> str:
    """Resolve the exact registered SDK tool, including before the first CMake configure."""
    toolchains = {
        value.split("=", 1)[1] for value in arguments if value.startswith("-DCMAKE_TOOLCHAIN_FILE=")
    }
    toolchain = root / "src/cpp/configuration/cmake/rocm_toolchain.cmake"
    if toolchains != {expected_toolchain} or (toolchain.is_symlink() or not toolchain.is_file()):
        raise RegistryError("C++ ordinary ROCm toolchain binding differs")
    installation_root = rocm_root(os.environ)
    tools = {}
    for role in ("clang++", "clang-tidy"):
        executable = installation_root / "lib/llvm/bin" / role
        if not executable.is_file() or not executable.resolve(strict=True).is_relative_to(
            installation_root
        ):
            raise RegistryError(f"C++ ordinary {role} is missing or escapes ROCM_PATH")
        tools[role] = executable.resolve(strict=True)
    expected = {
        "KAMERTON_ROCM_ROOT": installation_root,
        "KAMERTON_CLANG_TIDY": tools["clang-tidy"],
        "CMAKE_CXX_COMPILER": tools["clang++"],
        "CMAKE_HIP_COMPILER": tools["clang++"],
    }
    pattern = (
        r"(?m)^(KAMERTON_ROCM_ROOT|KAMERTON_CLANG_TIDY|"
        r"CMAKE_CXX_COMPILER|CMAKE_HIP_COMPILER):[^=]+=(.*)$"
    )
    for cache in caches:
        if cache.is_file():
            for name, value in re.findall(pattern, cache.read_text()):
                if Path(value).resolve(strict=True) != expected[name]:
                    raise RegistryError(
                        "C++ cached tool/root differs from ROCM_PATH; configure fresh"
                    )
    return str(installation_root / "lib/llvm/bin/clang-tidy")


def cpp_tidy_executable(root: Path, component: QualityComponent) -> str:
    """Use the ordinary CMake consumer's explicit host, not a PATH discovery fallback."""

    arguments = tuple(
        argument
        for gate in ("build", "lint")
        for command in component.gates[gate]
        for argument in command
    )
    cache_paths = [
        root / argument / "CMakeCache.txt"
        for command in component.gates["lint"]
        for index, argument in enumerate(command)
        if index and command[index - 1] == "--build"
    ]
    if component.component_id in {"cpp_hip", "cpp_kokkos", HARDWARE_LIMITS_COMPONENT_ID} and any(
        argument.startswith("-DCMAKE_TOOLCHAIN_FILE=") for argument in arguments
    ):
        expected_toolchain = (
            "../../../../../src/cpp/configuration/cmake/rocm_toolchain.cmake"
            if component.component_id == HARDWARE_LIMITS_COMPONENT_ID
            else "../configuration/cmake/rocm_toolchain.cmake"
        )
        return _rocm_tidy_executable(
            root, arguments, cache_paths, expected_toolchain=expected_toolchain
        )
    explicit = [
        argument.split("=", 1)[1]
        for argument in arguments
        if argument.startswith("-DKAMERTON_CLANG_TIDY=")
    ]
    if component.component_id == "cpp_hip" and len(set(explicit)) == 1:
        return explicit[0]
    compilers = [
        argument.split("=", 1)[1]
        for argument in arguments
        if argument.startswith("-DCMAKE_CXX_COMPILER=")
    ]
    selected = [
        match[1]
        for cache in cache_paths
        if cache.is_file()
        for match in re.finditer(r"(?m)^KAMERTON_CLANG_TIDY:FILEPATH=(.+)$", cache.read_text())
    ]
    if len(set(selected)) == 1:
        return selected[0]
    native = component.component_id == HARDWARE_LIMITS_COMPONENT_ID
    cmake_path = "cmake/strict_gates.cmake" if native else "CMakeLists.txt"
    cmake = (root / component.path / cmake_path).read_text()
    if (
        component.component_id not in {"cpp_kokkos", HARDWARE_LIMITS_COMPONENT_ID}
        or len(set(compilers)) != 1
        or "NO_DEFAULT_PATH REQUIRED" not in cmake
        or ("HARDWARE_LIMITS_CLANG_TIDY" if native else "KAMERTON_CLANG_TIDY") not in cmake
    ):
        raise RegistryError("C++ ordinary clang-tidy host binding is missing")
    return str(Path(compilers[0]).parent / "clang-tidy")


def require_cpp_native_controls(root: Path, executable: str, budgets: SourceBudgets) -> None:
    config = root / "src/cpp/.clang-tidy"
    require_cpp_configuration(config.read_text(), budgets)
    for index, relative in enumerate(CONTROL_PATHS):
        process = subprocess.run(
            (
                executable,
                f"--config-file={config}",
                "--checks=-*,readability-function-size",
                "--warnings-as-errors=readability-function-size",
                str(root / relative),
                "--",
                "-std=c++23",
            ),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        output = process.stdout + process.stderr
        threshold = budgets.mccabe
        expected = re.search(rf"\b(?P<count>\d+) branches\b[^\n]*\(threshold {threshold}\)", output)
        if (index == 0 and (process.returncode != 0 or "readability-function-size" in output)) or (
            index
            and (
                process.returncode == 0
                or "[readability-function-size" not in output
                or expected is None
                or int(expected["count"]) <= threshold
            )
        ):
            raise RegistryError(f"C++ native source-budget control failed: {relative}: {output}")


def require_python_native_control(root: Path, directory: Path, budgets: SourceBudgets) -> None:
    config = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["ruff"]["lint"]
    selected = (*config.get("select", ()), *config.get("extend-select", ()))
    ignored = (
        *config.get("ignore", ()),
        *config.get("extend-ignore", ()),
        *(code for codes in config.get("per-file-ignores", {}).values() for code in codes),
    )
    if (
        config.get("mccabe", {}).get("max-complexity") != budgets.mccabe
        or not any("C901".startswith(code) or code == "ALL" for code in selected)
        or any("C901".startswith(code) or code == "ALL" for code in ignored)
    ):
        raise RegistryError("ordinary Ruff C901 enablement or ceiling differs")
    path = directory / "ruff_complexity.py"
    for rule in ("", "SOURCE_COMPLEXITY"):
        path.write_text(budget_fixture("python", rule, budgets), encoding="utf-8")
        process = subprocess.run(
            (
                str(root / ".venv/bin/ruff"),
                "check",
                "--no-cache",
                "--select",
                "C901",
                "--config",
                str(root / "pyproject.toml"),
                str(path),
            ),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if (not rule and process.returncode != 0) or (
            rule and (process.returncode == 0 or "C901" not in process.stdout + process.stderr)
        ):
            raise RegistryError(
                "Ruff native complexity control did not produce its expected C901 result"
            )


def require_source_budget_controls(
    root: Path, components: Sequence[QualityComponent]
) -> Mapping[str, object]:
    observations: dict[tuple[str, SourceBudgets, str], bool] = {}
    native: set[tuple[str, SourceBudgets]] = set()
    wired: dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="kamerton-source-controls-") as temporary:
        directory = Path(temporary)
        for component in components:
            language, budgets = component_language(component), component.source_budgets
            for checker in (language, "c") if language == "mojo" else (language,):
                for rule in CEILINGS:
                    if checker == "cpp" and rule == "SOURCE_COMPLEXITY":
                        continue
                    key = checker, budgets, rule
                    if key not in observations:
                        require_checker_control(directory, checker, rule, budgets)
                        observations[key] = True
            if language == "cpp":
                executable = cpp_tidy_executable(root, component)
                if (executable, budgets) not in native:
                    require_cpp_native_controls(root, executable, budgets)
                    native.add((executable, budgets))
            if language == "python" and ("ruff", budgets) not in native:
                require_python_native_control(root, directory, budgets)
                native.add(("ruff", budgets))
            wired[component.component_id] = {
                rule: getattr(budgets, field) for rule, field in CEILINGS.items()
            }
    return {
        "components": wired,
        "checker_ceiling_count": len(observations),
        "native_profile_count": len(native),
    }


def _exception_inputs(
    path: Path,
) -> tuple[tuple[tuple[int, str], ...], tuple[tuple[str, int], ...]]:
    source = path.read_text(encoding="utf-8")
    if path.suffix in {".py", ".mojo"}:
        spans = python_source_spans(path) if path.suffix == ".py" else mojo_source_spans(source)
        return hash_comments(source), tuple((span.kind, span.line_number) for span in spans)
    if path.suffix == ".jl":
        _code, commentless, _valid, _offset = lex_julia(source)
        parsed, _failures = _parsed_spans((path,))
        return masked_comments(commentless, source), tuple(
            (span.kind, span.line_number) for span in parsed[path]
        )
    masker = (
        mask_rust_non_code
        if path.suffix == ".rs"
        else mask_csharp_non_code
        if path.suffix == ".cs"
        else mask_cpp_non_code
    )
    code = masker(source)
    comments = masked_comments(code, masker(source, preserve_comments=True))
    if path.suffix in {".rs", ".cs"}:
        native_spans = (
            rust_source_spans(code) if path.suffix == ".rs" else csharp_source_spans(code)
        )
        return comments, tuple(
            ("class" if span.kind == "type" else span.kind, span.line_number)
            for span in native_spans
        )
    return comments, cpp_declarations(code)


def component_exception_counts(
    root: Path, components: Sequence[QualityComponent]
) -> Mapping[str, object]:
    result: dict[str, object] = {}
    ids = tuple(component.component_id for component in components)
    for component in components:
        language = component_language(component)
        paths = (
            cpp_source_paths(root, ids)
            if language == "cpp"
            else tuple(
                path
                for path in (root / component.path).rglob("*")
                if path.is_file()
                and not path.is_symlink()
                and path.suffix in {".py", ".cs", ".rs", ".jl", ".mojo", ".c", ".h"}
                and not any(
                    part in {"build", "bin", "obj", ".venv", "target", "__pycache__"}
                    for part in path.relative_to(root / component.path).parts
                )
            )
        )
        if component.component_id == "python_triton":
            paths = (*paths, *(root / "src/python/shared/src").rglob("*.py"))
        counts = {
            str(path.relative_to(root)): exception_count(path, *_exception_inputs(path))
            for path in paths
            if "source-exception:" in path.read_text(encoding="utf-8")
        }
        result[component.component_id] = {
            "count": sum(counts.values()),
            "paths": {path: count for path, count in counts.items() if count},
            "scope": str(component.path),
            "shared_sites_count_once_per_component": True,
        }
    return result
