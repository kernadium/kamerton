"""python_iree protocol runner (--session, ordinary verbs) and direct StableHLO bundle CLI."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ProtocolError,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_python_shared.runner.ordinary_session import is_session_command
from kamerton_python_shared.runner.report_projection import (
    fp16_recipe_refusal_report,
    recipe_declares_fp16,
)
from kamerton_python_shared.runner.request_transport import (
    OrdinaryCommandPolicy,
    is_ordinary_command,
    read_regular_request,
    run_ordinary_command,
)

from ..engine.jax_exported import compile_exported_bundle_for_arguments, load_exported_manifest
from ..kernels.execution_target import HIP_TARGET, LOCAL_TASK_TARGET
from .ordinary_capabilities import execute_ordinary_capabilities
from .ordinary_graph import execute_ordinary_graph
from .ordinary_lifecycle import execute_ordinary_lifecycle
from .ordinary_report import graph_report
from .ordinary_route import GraphAdmissionError
from .ordinary_session import run as run_session

# contract: matches kamerton_canonical.runner.protocol.request_records finite 16 MiB ceiling.
_MAXIMUM_REQUEST_BYTES = 16 * 1024 * 1024
_GRAPH_VERBS = frozenset(("forward", "backward", "backward-from-cache"))
_LIFECYCLE_VERBS = frozenset(("init", "apply-optimizer", "train-step", "train"))
_UNIMPLEMENTED_VERBS = frozenset(("inspect", "selftest", "reset-neurons", "dump-activations"))
_KNOWN_VERBS = _GRAPH_VERBS | _LIFECYCLE_VERBS | _UNIMPLEMENTED_VERBS | frozenset(("capabilities",))
_ROUTES = {
    "local_task": LOCAL_TASK_TARGET,
    "hip": HIP_TARGET,
}


def execute_ordinary_operation(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Dispatch protocol verbs over ExportedResidentSession with honest unimplemented refusals."""
    request = parse_request(payload)
    if request.verb not in _KNOWN_VERBS:
        raise GraphAdmissionError("unknown ordinary python_iree verb")
    if recipe_declares_fp16(request):
        publication = OrdinaryArtifactTransaction(
            request.output_directory, request_directory, report_path
        )
        report = fp16_recipe_refusal_report(graph_report(request, ()))
        publication.publish({}, serialize_report(report))
        return report
    if request.verb in _GRAPH_VERBS:
        return execute_ordinary_graph(payload, request_directory, report_path)
    if request.verb in _LIFECYCLE_VERBS:
        return execute_ordinary_lifecycle(payload, request_directory, report_path)
    if request.verb == "capabilities":
        return execute_ordinary_capabilities(payload, request_directory, report_path)
    publication = OrdinaryArtifactTransaction(
        request.output_directory, request_directory, report_path
    )
    report = replace(
        graph_report(request, (), error=RuntimeError("ordinary python_iree verb not implemented")),
        error=ProtocolError(
            reason_code="operation_not_implemented",
            message=f"python_iree does not implement ordinary verb {request.verb!r}",
            reached_route="iree." + request.verb,
        ),
    )
    publication.publish({}, serialize_report(report))
    return report


def _run_bundle_cli(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--route", choices=tuple(_ROUTES), default="local_task")
    parser.add_argument("--compile", action="store_true")
    parsed = parser.parse_args(argv)
    manifest = load_exported_manifest(parsed.bundle_dir)
    target = _ROUTES[parsed.route]
    summary: dict[str, object] = {
        "route": parsed.route,
        "compute_dtype": manifest.compute_dtype,
        "compiler_target_device": target.compiler_target_device,
        "configuration_sha256": manifest.configuration_sha256,
        "loss_identity": manifest.loss_identity,
        "batch_size": manifest.batch_size,
        "parameter_count": len(manifest.parameter_names),
        "optimizer_variant": manifest.optimizer_variant,
    }
    if parsed.compile:
        compiled = compile_exported_bundle_for_arguments(manifest, target.compiler_arguments)
        summary["compiled_modules"] = {name: len(vmfb) for name, vmfb in sorted(compiled.items())}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    """Dispatch protocol sessions, protocol verbs, or direct StableHLO bundle inspection."""
    args = list(sys.argv[1:] if arguments is None else arguments)
    if args and args[0].startswith("--bundle-dir"):
        return _run_bundle_cli(args)
    if is_session_command(args) and args[0] in ("forward", "train"):
        return run_session(args)
    return run_ordinary_command(
        args,
        lambda values: is_ordinary_command(values, _KNOWN_VERBS),
        (
            lambda source: read_regular_request(source, _MAXIMUM_REQUEST_BYTES),
            lambda _verb, payload, source, report_path: execute_ordinary_operation(
                payload, source.parent, report_path
            ),
        ),
        OrdinaryCommandPolicy(
            "usage: VERB --request REQUEST.json --report REPORT.json\n",
            GraphAdmissionError,
            lambda _error: 2,
            GraphAdmissionError,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
