"""Bounded JAX process dispatch for the twelve current ordinary protocol verbs.

Only completed owned routes return success; known unfinished routes publish the
existing operation_not_implemented outcome. Preview registration is not qualification.
"""

import sys
from collections.abc import Callable
from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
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

from ._ordinary_errors import OrdinaryRequestError, unsupported
from ._ordinary_publication import OrdinaryPublication
from ._ordinary_report import ordinary_report
from .capabilities._capability_admission import execute_ordinary_capabilities
from .graph.ordinary_cache_consumer import execute_cache_consumer
from .graph.ordinary_forward import execute_ordinary_backward, execute_ordinary_forward
from .ordinary_init import execute_ordinary_init
from .ordinary_session import run as run_session
from .reset.ordinary_reset import execute_ordinary_reset
from .training.ordinary_apply_optimizer import execute_ordinary_apply_optimizer
from .training.ordinary_training import execute_ordinary_training

type OrdinaryExecutor = Callable[[bytes, Path, Path], EngineReport]
_MAXIMUM_REQUEST_BYTES = 16 * 1024 * 1024
_KNOWN_VERBS = frozenset(
    (
        "capabilities",
        "init",
        "forward",
        "backward",
        "backward-from-cache",
        "apply-optimizer",
        "train-step",
        "train",
        "inspect",
        "reset-neurons",
        "dump-activations",
        "selftest",
    )
)
_IMPLEMENTED: dict[str, OrdinaryExecutor] = {
    "capabilities": execute_ordinary_capabilities,
    "init": execute_ordinary_init,
    "forward": execute_ordinary_forward,
    "backward": execute_ordinary_backward,
    "backward-from-cache": execute_cache_consumer,
    "dump-activations": execute_cache_consumer,
    "train-step": execute_ordinary_training,
    "train": execute_ordinary_training,
    "apply-optimizer": execute_ordinary_apply_optimizer,
    "reset-neurons": execute_ordinary_reset,
}


def execute_ordinary_operation(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Dispatch known verbs to owned executors; unfinished paths never fabricate evidence."""
    request = parse_request(payload)
    if request.verb not in _KNOWN_VERBS:
        raise OrdinaryRequestError("usage_or_configuration_error", 2, "unknown ordinary verb")
    if recipe_declares_fp16(request):
        publication = OrdinaryPublication(request.output_directory, request_directory, report_path)
        report = fp16_recipe_refusal_report(ordinary_report(request, (), None))
        publication.publish({}, serialize_report(report))
        return report
    executor = _IMPLEMENTED.get(request.verb)
    if executor is not None:
        return executor(payload, request_directory, report_path)
    publication = OrdinaryPublication(request.output_directory, request_directory, report_path)
    report = ordinary_report(request, (), unsupported(f"jax.{request.verb}"))
    publication.publish({}, serialize_report(report))
    return report


def main(arguments: list[str] | None = None) -> int:
    """Keep protocol streams quiet and preserve report-first failure classification."""
    args = sys.argv[1:] if arguments is None else arguments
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
            OrdinaryRequestError,
            lambda error: error.exit_code,
            None,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
