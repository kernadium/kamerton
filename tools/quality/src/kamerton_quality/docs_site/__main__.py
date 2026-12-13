"""Build, compare or preview local documentation; never publish or bind publicly."""

import argparse
import functools
import http.server
import json
from importlib import import_module
from pathlib import Path
from typing import cast

from .narration.audio import NarrationAudioConfig
from .node_runtime import lint_scripts
from .output import SiteBuildOptions, check_site, write_site
from .results import (
    ResultsPin,
    ResultsRequirement,
    export_hardware_probe_evidence,
    read_preview_results,
)

_MAXIMUM_PORT = 65535


def _validate_results_flags(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    if (arguments.results_root is None) != (arguments.results_revision is None):
        parser.error("--results-root and --results-revision must be supplied together")
    if arguments.command in {"results-readme", "hardware-probe-evidence"} and (
        arguments.results_root is None
    ):
        parser.error(f"{arguments.command} requires a pinned results checkout")
    if arguments.command == "hardware-probe-evidence" and arguments.results_hardware_limits is None:
        parser.error("hardware-probe-evidence requires --results-hardware-limits")
    for flag, value in (
        ("--public-source-revision", arguments.public_source_revision),
        ("--earlier-public-source-revision", arguments.earlier_public_source_revision),
        ("--results-hardware-device", arguments.results_hardware_device),
        ("--results-hardware-limits", arguments.results_hardware_limits),
        ("--results-run-durations", arguments.results_run_durations),
    ):
        if value is not None and arguments.results_root is None:
            parser.error(f"{flag} requires a pinned results checkout")
    if (
        arguments.earlier_public_source_revision is not None
        and arguments.public_source_revision is None
    ):
        parser.error("--earlier-public-source-revision requires --public-source-revision")


def _results_options(
    parser: argparse.ArgumentParser, arguments: argparse.Namespace
) -> tuple[ResultsPin | None, ResultsRequirement]:
    _validate_results_flags(parser, arguments)
    try:
        pin = (
            None
            if arguments.results_root is None
            else ResultsPin(
                arguments.results_root,
                arguments.results_revision,
                arguments.public_source_revision,
                hardware_device_id=arguments.results_hardware_device,
                hardware_limits_path=arguments.results_hardware_limits,
                earlier_public_source_revision=arguments.earlier_public_source_revision,
                run_durations_paths=tuple(arguments.results_run_durations or ()),
            )
        )
    except ValueError as error:
        parser.error(str(error))
    if arguments.require_release_metadata:
        return pin, "release"
    if arguments.require_complete_results:
        return pin, "complete"
    return pin, "partial"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "build",
            "check",
            "hardware-probe-evidence",
            "lint-scripts",
            "preview",
            "results-readme",
        ),
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("build/docs-site"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--photo-engine-root",
        type=Path,
        help="include the already built optimized WebAssembly module and client from this checkout",
    )
    parser.add_argument(
        "--results-root", type=Path, help="local checkout of the results repository"
    )
    parser.add_argument("--results-revision", help="full commit ID in that local results checkout")
    parser.add_argument(
        "--public-source-revision",
        help="public source commit available in the main source checkout",
    )
    parser.add_argument(
        "--earlier-public-source-revision",
        help="ancestor of --public-source-revision in the main source checkout",
    )
    parser.add_argument(
        "--results-hardware-device",
        help="registered hardware-device/v1 ID binding every row's machine_reference",
    )
    parser.add_argument(
        "--results-hardware-limits",
        type=Path,
        help=(
            "verified hardware-limit selection or portable probe-evidence JSON binding "
            "probe cache sizes for results"
        ),
    )
    parser.add_argument(
        "--results-run-durations",
        action="append",
        type=Path,
        help=(
            "retained run summary JSON, console log, or receipt folder providing campaign and "
            "per-engine elapsed times"
        ),
    )
    parser.add_argument(
        "--require-complete-results",
        action="store_true",
        help="require a validated file for every registered route and launch point",
    )
    parser.add_argument(
        "--require-release-metadata",
        action="store_true",
        help="also require reviewed reproduction metadata for every measured preview row",
    )
    parser.add_argument(
        "--narration-audio-root",
        type=Path,
        help="include verified explainer narration MP3 clips and manifest from this directory",
    )
    parser.add_argument(
        "--require-narration-audio",
        action="store_true",
        help="fail closed unless --narration-audio-root is supplied and verified",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    arguments = parser.parse_args()
    pin, requirement = _results_options(parser, arguments)
    root = arguments.repository_root.resolve(strict=True)
    if arguments.command == "results-readme":
        results = read_preview_results(root, pin, requirement=requirement)
        print(results.markdown(repository_front_page=True), end="")
        return
    if arguments.command == "hardware-probe-evidence":
        assert pin is not None and pin.hardware_limits_path is not None
        evidence = export_hardware_probe_evidence(
            root,
            pin.hardware_limits_path,
            results_commit=pin.revision,
            hardware_device_id=pin.hardware_device_id,
        )
        print(json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2))
        return
    if arguments.command == "lint-scripts":
        checked = lint_scripts(root)
        print(f"Documentation script lint passed ({len(checked)} files).")
        return
    options = SiteBuildOptions(
        photo_engine_root=arguments.photo_engine_root,
        results_requirement=requirement,
        narration_audio=NarrationAudioConfig(
            root=arguments.narration_audio_root,
            required=arguments.require_narration_audio,
        ),
    )
    if arguments.command == "check":
        check_site(root, arguments.output, pin, options=options)
        print("Documentation matches all current declared inputs; no publication performed.")
        return
    output, left = write_site(root, arguments.output, pin, options=options)
    print("Local documentation built: " + str(output), flush=True)
    for copy in left:
        print("Left in place, not provably a builder output: " + str(copy), flush=True)
    if arguments.command == "preview":
        if not 1 <= arguments.port <= _MAXIMUM_PORT:
            parser.error("port must be in 1..65535")
        handler_type = cast(
            type[http.server.SimpleHTTPRequestHandler],
            import_module(".preview_api", __package__).DocumentationHandler,
        )
        handler = functools.partial(handler_type, directory=str(output))
        with http.server.ThreadingHTTPServer(("127.0.0.1", arguments.port), handler) as server:
            print(f"Local preview: http://127.0.0.1:{arguments.port}/", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
