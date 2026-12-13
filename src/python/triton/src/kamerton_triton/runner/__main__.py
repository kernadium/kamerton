"""The bounded python_triton process entry for every PROTOCOL-001 ordinary verb.

Implemented verbs run their routes (``capabilities`` also records its canonical request file
name); every other registered verb publishes the honest ``operation_not_implemented`` outcome;
an unregistered verb is a usage error without a report.
"""

import sys
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Final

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

from kamerton_triton._internal import tile_choices

from ._ordinary_errors import ForwardRequestError
from ._ordinary_execution import _report
from ._ordinary_publication import ForwardPublication
from .capabilities.ordinary_capabilities import CAPABILITIES_VERB, execute_capabilities
from .graph.ordinary_cache_consumer import execute_cache_consumer
from .graph.ordinary_forward import execute_ordinary_backward, execute_ordinary_forward
from .ordinary_init import execute_ordinary_init
from .ordinary_session import run as run_session
from .reset.reset_neurons import RESET_NEURONS_VERB, execute_reset_neurons
from .training.ordinary_apply_optimizer import execute_ordinary_apply_optimizer
from .training.ordinary_train import execute_ordinary_train
from .training.ordinary_train_step import execute_ordinary_train_step
from .unimplemented_operations import PROTOCOL_ORDINARY_VERBS, execute_unimplemented_operation

type _Executor = Callable[[bytes, Path, Path], EngineReport]

_MAXIMUM_REQUEST_BYTES = 16 * 1024 * 1024  # PROTOCOL-001 finite request ceiling.
_IMPLEMENTED: Final[Mapping[str, _Executor]] = {
    "init": execute_ordinary_init,
    "forward": execute_ordinary_forward,
    "backward": execute_ordinary_backward,
    "backward-from-cache": execute_cache_consumer,
    "dump-activations": execute_cache_consumer,
    "train-step": execute_ordinary_train_step,
    "train": execute_ordinary_train,
    "apply-optimizer": execute_ordinary_apply_optimizer,
    RESET_NEURONS_VERB: execute_reset_neurons,
}


def _executor(verb: str) -> _Executor:
    implemented = _IMPLEMENTED.get(verb)
    return implemented or partial(execute_unimplemented_operation, verb=verb)


_REGISTERED_VERBS: Final = frozenset(PROTOCOL_ORDINARY_VERBS)
_EXECUTORS: Final[Mapping[str, _Executor]] = {
    verb: _executor(verb) for verb in PROTOCOL_ORDINARY_VERBS if verb != CAPABILITIES_VERB
}


def _execute(verb: str, payload: bytes, source: Path, report_path: Path) -> EngineReport:
    request = parse_request(payload)
    if recipe_declares_fp16(request):
        publication = ForwardPublication(request.output_directory, source.parent, report_path)
        report = fp16_recipe_refusal_report(_report(request, (), None))
        publication.publish({}, serialize_report(report))
        return report
    if verb == CAPABILITIES_VERB:
        return execute_capabilities(
            payload, source.parent, report_path, request_file_name=source.name
        )
    return _EXECUTORS[verb](payload, source.parent, report_path)


def main(arguments: list[str] | None = None) -> int:
    """Preserve protocol argv and keep human diagnostics off stdout."""

    args = sys.argv[1:] if arguments is None else arguments
    tile_choices.reset_observed_launch_choices()
    if is_session_command(args) and args[0] in ("forward", "train"):
        exit_code = run_session(args)
    else:
        exit_code = run_ordinary_command(
            args,
            lambda values: is_ordinary_command(values, _REGISTERED_VERBS),
            (lambda source: read_regular_request(source, _MAXIMUM_REQUEST_BYTES), _execute),
            OrdinaryCommandPolicy(
                "usage: <PROTOCOL-001 ordinary verb> --request REQUEST.json --report REPORT.json\n",
                ForwardRequestError,
                lambda error: error.exit_code,
                None,
            ),
        )
    if exit_code == 0:
        tile_choices.export_observed_tile_choices_if_configured()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
