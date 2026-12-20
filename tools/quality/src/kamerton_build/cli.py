"""One native-project front door; inspection requires no project dependencies."""

from __future__ import annotations

import argparse
import importlib
import io
import json
import shlex
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, NoReturn, cast

from . import (
    doctor,
    execution,
    fail_fast_errors,
    generate,
    gpu_authority,
    gpu_routing,
    native_rows,
)
from .registry import SCHEMA, BuildError, Registry


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise BuildError(message + "; use --help.", 2)


# The checkout these tools belong to: its VERSION file and its benchmark definition.
CHECKOUT = Path(__file__).resolve().parents[4]
BENCHMARK_DEFINITION = "benchmarks/benchmark-definition.json"


def version_text(root: Path) -> str:
    """The code version (the root VERSION file) and the benchmark version, which has its own
    number (recorded in the benchmark definition)."""
    code = (root / "VERSION").read_text(encoding="utf-8").strip()
    definition = json.loads((root / BENCHMARK_DEFINITION).read_bytes())
    return f"kamerton {code}, benchmark {definition['benchmark_version']}"


class _ShowVersion(argparse.Action):
    """Print the checkout's versions and exit, before any verb is required."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> None:
        del namespace, values, option_string
        print(version_text(CHECKOUT))
        parser.exit()


_VERB_HELP = {
    "doctor": "inspect tools without installing project dependencies",
    "setup": "the only command permitted to download packages",
    "build": "build selected native projects offline",
    "test": "run selected native tests offline",
    "check": "scoped checks or integrated development/release verification",
    "format": "apply native formatters, sort affected lists and check literal extents",
    "bench": "forward arguments to the benchmark command line",
    "clean": "reserved; safe cleanup is not implemented",
    "list": "show engines, literal native commands and sparse closure",
    "gpu-status": "show who holds the GPU authority, since when, and who waits",
}


def _add_gpu_arguments(child: argparse.ArgumentParser) -> None:
    child.add_argument(
        "--gpu-time-limit",
        type=float,
        metavar="SECONDS",
        help=f"end a command holding the GPU authority ({gpu_authority.SWITCH}) after this "
        f"long; default {gpu_authority.DECLARED_COMMAND_LIMIT_SECONDS} for a command its "
        f"row declares GPU, {gpu_authority.WHOLE_ROW_LIMIT_SECONDS} for any other",
    )
    child.add_argument(
        "--gpu-priority",
        type=int,
        metavar="N",
        help="order among jobs waiting for the GPU authority: higher goes first, "
        "equal numbers by arrival; default 0",
    )


def _add_gpu_mode_arguments(child: argparse.ArgumentParser) -> None:
    mode = child.add_mutually_exclusive_group()
    mode.add_argument(
        "--no-gpu",
        action="store_true",
        help="run without the GPU lock and with the GPU hidden; commands their rows declare "
        "GPU work are not run",
    )
    mode.add_argument(
        "--gpu-only",
        action="store_true",
        help="run only commands that need the GPU lock (and their declared GPU-free "
        "prerequisites); commands marked GPU-free are not run",
    )


def _add_check_arguments(child: argparse.ArgumentParser) -> None:
    child.add_argument("--comparison-ref", help="actual PR/branch base for merge-base comparison")
    mode = child.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="fresh complete release verification")
    mode.add_argument("--changed", action="store_true", help="integrated development verification")
    mode.add_argument("--generated", action="store_true", help="only verify generated files")
    child.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop at the first failing check, launch no further rows, and terminate running rows",
    )
    child.add_argument(
        "--development-state",
        type=Path,
        help="optional authenticated earlier language PASS state",
    )
    child.add_argument(
        "--development-output",
        type=Path,
        help="fresh contained build directory for --changed",
    )
    child.add_argument(
        "--release-output", type=Path, help="fresh contained build directory for --full"
    )


def parser() -> Parser:
    result = Parser(description=__doc__)
    result.add_argument(
        "--version", action=_ShowVersion, nargs=0, help="show the code and benchmark versions"
    )
    verbs = result.add_subparsers(dest="verb", required=True)
    for name, description in _VERB_HELP.items():
        child = verbs.add_parser(name, add_help=name != "bench", help=description)
        child.add_argument("--json", action="store_true", help="versioned command envelope")
        child.add_argument("--repository-root", type=Path)
        child.add_argument("--family", help="select one language family")
        child.add_argument("--engine", help="select one engine")
        child.add_argument(
            "--route", choices=("cpu", "gpu", "mixed"), help="assert registered gate scope"
        )
        if name in {"doctor", "setup", "build", "test", "check"}:
            child.add_argument(
                "--allow-tool-version-mismatch",
                action="store_true",
                help="warn, record exact observed versions, mark non-release, and continue past "
                "tool version mismatches (refused with --full)",
            )
        if name in {"build", "test", "check"}:
            _add_gpu_arguments(child)
        if name in {"test", "check"}:
            _add_gpu_mode_arguments(child)
        if name == "check":
            _add_check_arguments(child)
        if name == "list":
            child.add_argument(
                "--clone-url", help="print partial-clone commands using this repository URL"
            )
        if name == "bench":
            child.add_argument("--help", "-h", action="store_true", dest="benchmark_help")
            child.add_argument("arguments", nargs=argparse.REMAINDER)
    return result


def _list(
    registry: Registry, rows: tuple[dict[str, Any], ...], clone_url: str | None
) -> dict[str, Any]:
    families = sorted({row["development"]["family"] for row in rows})
    closures = {family: list(registry.closure(family)) for family in families}
    commands = {}
    if clone_url:
        for family, paths in closures.items():
            commands[family] = [
                shlex.join(
                    ["git", "clone", "--filter=blob:none", "--sparse", "--", clone_url, "checkout"]
                ),
                "cd checkout",
                "git sparse-checkout set --cone -- " + shlex.join(paths),
            ]
    return {
        "engines": registry.inventory(rows),
        "sparse_folders": closures,
        "clone_commands": commands,
        "sparse_status": "family_test_input_closure_not_independently_verified",
        "whole_tree_checks": ["cross-engine duplication", "coverage", "provenance", "release"],
        "not_implemented": ["clean execution"],
    }


def _validate_check_mode(arguments: argparse.Namespace) -> None:
    doctor.refuse_release_mismatch_override(
        full=bool(arguments.full),
        allow_mismatch=bool(getattr(arguments, "allow_tool_version_mismatch", False)),
    )
    state, development, release = (
        arguments.development_state,
        arguments.development_output,
        arguments.release_output,
    )
    if not (arguments.full or arguments.changed):
        if any(value is not None for value in (state, development, release)):
            raise BuildError("State/output options require --changed or --full.", 2)
        return
    if any(value is not None for value in (arguments.family, arguments.engine, arguments.route)):
        raise BuildError(
            "Integrated checks own their complete or authenticated affected scope; "
            "remove family/engine/route filters.",
            2,
        )
    if arguments.full and (state is not None or development is not None):
        raise BuildError("--full accepts no development state or development output.", 2)
    if arguments.changed and release is not None:
        raise BuildError("--changed accepts no release output.", 2)
    if arguments.full and release is None:
        raise BuildError("--full requires a fresh --release-output build directory.", 2)
    if arguments.changed and development is None:
        raise BuildError("--changed requires a fresh --development-output build directory.", 2)
    if not arguments.comparison_ref:
        raise BuildError("Supply --comparison-ref with the actual PR/branch base.", 2)


def _supported(args: argparse.Namespace) -> None:
    if args.verb == "clean":
        raise BuildError("Safe scoped cleanup is not implemented; no files were removed.", 5)
    if args.verb == "check":
        _validate_check_mode(args)
    if args.verb in {"test", "check"}:
        gpu_routing.validate_gpu_mode(args)
    if args.verb == "bench" and any(
        value is not None for value in (args.family, args.engine, args.route)
    ):
        raise BuildError(
            "Bench selection belongs to its plan cells; "
            "remove front-door family/engine/route overrides.",
            2,
        )


def _dispatch(args: argparse.Namespace, registry: Registry, argv: list[str]) -> dict[str, Any]:
    _supported(args)
    if args.verb == "bench":
        if not args.benchmark_help:
            _require_wrapper("bench")
        generate.verify(registry)
        arguments = ["--help"] if args.benchmark_help else args.arguments
        execution.benchmark(registry, arguments, structured=args.json)
    if args.verb == "gpu-status":
        return _gpu_status()
    rows = registry.select(args.family, args.engine)
    gpu_routing.require_route(rows, args.route)
    if args.verb == "list":
        return _list(registry, rows, args.clone_url)
    if args.verb == "doctor":
        return doctor.run_doctor(
            registry,
            rows,
            allow_mismatch=bool(getattr(args, "allow_tool_version_mismatch", False)),
            route=args.route,
        )
    return _dispatch_registered(args, registry, argv, rows)


def _dispatch_registered(
    args: argparse.Namespace, registry: Registry, argv: list[str], rows: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    execution.validate_registered(registry, rows)
    authority = gpu_routing.admitted_authority(args)
    if args.verb == "format":
        if not execution.selected_quality_host(registry.root):
            return execution.dispatch_quality_host(registry, argv)
        return cast(
            dict[str, Any],
            importlib.import_module("kamerton_build.formatting").format_sources(registry, rows),
        )
    generate.verify(registry)
    if args.verb == "check" and args.generated:
        return {"generated_files": "current", "release_evidence": False}
    allow_mismatch = bool(getattr(args, "allow_tool_version_mismatch", False))
    if args.verb == "setup":
        if any(row["development"]["family"] == "julia" for row in rows):
            _require_wrapper("setup of the Julia depot (its precompilation can open the GPU)")
        return execution.setup(
            registry, rows, allow_version_mismatch=allow_mismatch, route=args.route
        )
    if not execution.selected_quality_host(registry.root):
        return execution.dispatch_quality_host(
            registry,
            argv,
            integrated_verification=args.verb == "check" and (args.full or args.changed),
        )
    gpu = (
        None
        if authority is None
        else gpu_routing.gpu_plan(registry.rows_with_shared(rows), args.verb, args.route, authority)
    )
    return (
        _integrated_check(args, registry, gpu)
        if args.verb == "check" and (args.full or args.changed)
        else execution.native(
            registry,
            rows,
            args.verb,
            args.route,
            execution.NativeOptions(
                getattr(args, "comparison_ref", None),
                gpu,
                getattr(args, "no_gpu", False),
                gpu_only=getattr(args, "gpu_only", False),
                fail_fast=getattr(args, "fail_fast", False),
                allow_tool_version_mismatch=allow_mismatch,
            ),
        )
    )


def _require_wrapper(what: str) -> None:
    """With the authority on, a command it does not cover must run under a wrapper holding it."""
    authority = gpu_authority.from_environment(None)
    if authority is not None:
        authority.require_lock_file()
        gpu_authority.require_wrapper(authority.lock_path, what)


def _gpu_status() -> dict[str, Any]:
    authority = gpu_authority.from_environment(None)
    if authority is None:
        raise BuildError(f"The GPU authority is off: {gpu_authority.SWITCH} is not set.", 2)
    authority.require_lock_file()
    return gpu_authority.status(authority)


def _integrated_check(
    arguments: argparse.Namespace, registry: Registry, gpu_plan: gpu_authority.GpuPlan | None
) -> dict[str, Any]:
    """Expose the existing two verification modes without duplicating selection or reuse policy."""
    execution._quality_ready(registry.root)
    gates = importlib.import_module("kamerton_quality.gate_registry")
    try:
        comparison = gates.require_comparison_ref(arguments.comparison_ref)
    except ValueError as error:
        raise BuildError(str(error), 2) from error
    output = arguments.release_output if arguments.full else arguments.development_output
    command = [
        sys.executable,
        "-m",
        "kamerton_quality",
        "verify-languages",
        "--repository-root",
        str(registry.root),
        "--comparison-ref",
        comparison,
    ]
    if arguments.full:
        command.extend(("--release", "--release-output", str(output)))
    else:
        command.extend(("--development-output", str(output)))
        if arguments.development_state is not None:
            command.extend(("--development-state", str(arguments.development_state)))
    fail_fast = bool(getattr(arguments, "fail_fast", False))
    if fail_fast:
        command.append("--fail-fast")
    if arguments.gpu_time_limit is not None:
        command.extend(("--gpu-time-limit", str(arguments.gpu_time_limit)))
    if arguments.gpu_priority is not None:
        command.extend(("--gpu-priority", str(arguments.gpu_priority)))
    allow_mismatch = bool(getattr(arguments, "allow_tool_version_mismatch", False))
    doctor.refuse_release_mismatch_override(
        full=bool(arguments.full), allow_mismatch=allow_mismatch
    )
    tool_record = execution.admit_tools(
        registry,
        registry.select(None, None),
        allow_version_mismatch=allow_mismatch,
        route=getattr(arguments, "route", None),
    )
    data: dict[str, Any] = {
        "check_kind": "release" if arguments.full else "development",
        "comparison_ref": comparison,
        "report": str(output / "report.json"),
        "release_evidence": False,
        **tool_record,
    }
    supervised = gpu_plan is not None or fail_fast
    with native_rows.ending_commands_on_interrupt(supervised):
        observed = execution.run_verification(registry.root, command, supervised=supervised)
    if observed:
        fail_fast_errors.raise_integrated_failure(observed, output, data, fail_fast=fail_fast)
    return {**data, "release_evidence": bool(arguments.full) and not allow_mismatch}


def _help_text(values: list[str], root: Path | None) -> str:
    output = io.StringIO()
    with redirect_stdout(output):
        try:
            parsed = parser().parse_args(values)
            if parsed.verb == "bench":
                try:
                    benchmark = importlib.import_module("kamerton_benchmark.cli")
                except (ImportError, SyntaxError) as error:
                    registry = Registry.load(
                        (parsed.repository_root or root or Path.cwd()).resolve()
                    )
                    if execution.selected_quality_host(registry.root):
                        raise BuildError(
                            "Benchmark parser is unavailable in the selected quality host; "
                            "run setup to restore its matching check dependencies.",
                            3,
                        ) from error
                    data = execution.dispatch_quality_host(registry, values)
                    if not isinstance(data.get("help"), str) or not data["help"]:
                        raise BuildError(
                            "Quality-host help output is invalid; repair that child.", 1
                        ) from None
                    return str(data["help"])
                arguments = ["--help"] if parsed.benchmark_help else parsed.arguments
                try:
                    benchmark._create_parser().parse_args(arguments)
                except benchmark.BenchmarkError as error:
                    raise BuildError(str(error), 2) from error
        except SystemExit as status:
            if status.code:
                raise BuildError("Invalid help request; use --help.", 2) from status
    return output.getvalue()


def _error_details(error: Exception) -> tuple[int, str]:
    if isinstance(error, BuildError):
        return error.code, str(error)
    if isinstance(error, (KeyError, TypeError, IndexError)):
        return 1, (
            f"Front-door command data failure ({type(error).__name__}): {error}; "
            "inspect this command and report the tool failure."
        )
    suffix = (
        "; run setup for this selection to install check dependencies."
        if isinstance(error, ImportError)
        else ""
    )
    return 3, str(error) + suffix


def main(argv: list[str] | None = None, *, root: Path | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    command = values[0] if values else "unknown"
    structured = "--json" in values
    try:
        if (structured or command == "bench") and any(
            value in values for value in ("--help", "-h")
        ):
            help_text = _help_text(values, root)
            if help_text:
                if not structured:
                    print(help_text, end="")
                    return 0
                print(
                    json.dumps(
                        {
                            "schema": SCHEMA,
                            "command": command,
                            "status": "success",
                            "exit_code": 0,
                            "data": {"help": help_text},
                            "errors": [],
                        }
                    )
                )
                return 0
        args = parser().parse_args(values)
        command = args.verb
        repository = args.repository_root or root or Path.cwd()
        registry = Registry.load(repository.resolve())
        data = _dispatch(args, registry, values)
        envelope = {
            "schema": SCHEMA,
            "command": command,
            "status": "success",
            "exit_code": 0,
            "data": data,
            "errors": [],
        }
        code = 0
    except (
        BuildError,
        OSError,
        ValueError,
        KeyError,
        ImportError,
        RuntimeError,
        TypeError,
        IndexError,
    ) as error:
        code, message = _error_details(error)
        envelope = {
            "schema": SCHEMA,
            "command": command,
            "status": "failed",
            "exit_code": code,
            "data": error.data if isinstance(error, BuildError) else {},
            "errors": [{"message": message}],
        }
    if structured:
        print(json.dumps(envelope, sort_keys=True))
    elif code:
        for diagnostic in envelope["errors"]:
            print(diagnostic["message"], file=sys.stderr)
    else:
        print(json.dumps(envelope["data"], sort_keys=True, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
