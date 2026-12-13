"""Ordinary and resident commands for native PyTorch inference and training."""

import json
import os
import sys
from functools import partial
from pathlib import Path

import torch
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestedExecution,
    parse_request,
)
from kamerton_python_shared.runner.capability_contract import require_capability_envelope
from kamerton_python_shared.runner.ordinary_session import (
    PreparedSession,
    SessionContext,
    SessionFailurePolicy,
    authenticated_session_source,
    is_session_command,
    parse_session_request,
    run_session_command,
)
from kamerton_python_shared.runner.request_transport import (
    OrdinaryCommandPolicy,
    is_ordinary_command,
    read_regular_request,
    run_ordinary_command,
)
from kamerton_python_shared.runner.session_wire import MAXIMUM_FRAME_BYTES, SessionOpen

from .artifacts import read_source
from .capability.discovery import publish_capabilities
from .forward_request import prepare_request
from .initialization import initialize
from .package_build import SOURCE_ROOTS, source_checkout
from .publication import make_report, open_publication, publish_forward, publish_training
from .routes import route
from .training_request import prepare_fresh_training, read_training_workload
from .training_session import ResidentTraining

_SESSION_VERBS = frozenset({"forward", "train"})
_ORDINARY_VERBS = _SESSION_VERBS | {"init", "capabilities"}


def _physical_core_count(cpus: set[int], cpu_root: Path) -> int:
    """Count distinct package/core pairs represented in this process's CPU affinity."""
    cores = set()
    for cpu in cpus:
        topology = cpu_root / f"cpu{cpu}" / "topology"
        package = int((topology / "physical_package_id").read_text(encoding="ascii"))
        core = int((topology / "core_id").read_text(encoding="ascii"))
        if min(package, core) < 0:
            raise ValueError("CPU topology does not identify a physical core")
        cores.add((package, core))
    if not cores:
        raise ValueError("CPU affinity does not contain a physical core")
    return len(cores)


def _select(request: ParsedRequest) -> tuple[RequestedExecution, torch.device]:
    requested = request.requested_execution
    selected = route(requested.target_id, requested.compute_dtype)
    if requested != selected:
        raise ValueError("request does not match a native PyTorch anchor route")
    if selected.target_id == "cpu":
        torch.set_num_threads(
            _physical_core_count(os.sched_getaffinity(0), Path("/sys/devices/system/cpu"))
        )
        return selected, torch.device("cpu")
    if not torch.version.hip:
        raise ValueError("the GPU anchor requires a ROCm build of PyTorch")
    return selected, torch.device("cuda:0")


def _failed(request: ParsedRequest, error: Exception) -> EngineReport:
    # No device or numeric route is attested when the request was not completed.
    unresolved = RequestedExecution(
        **dict.fromkeys(request.requested_execution.__dataclass_fields__, "unresolved")
    )
    return make_report(request, unresolved, error=error)


def _require_supported_operation(request: ParsedRequest) -> None:
    if request.verb == "capabilities":
        require_capability_envelope(request)
        return
    if request.verb == "forward":
        return
    configuration = json.loads(request.configuration_json)
    optimizer = (
        configuration.get("optimizer_configuration") if isinstance(configuration, dict) else None
    )
    if (
        isinstance(optimizer, dict)
        and optimizer.get("optimizer_variant") == "hybrid_blockwise_adamw8bit"
    ):
        raise ValueError("hybrid_blockwise_adamw8bit is not a native PyTorch optimizer")
    if request.verb not in ("init", "train"):
        raise ValueError(
            "the native PyTorch comparison route supports capabilities, init, forward or train"
        )


def _prepare_train(
    request: ParsedRequest,
    selected: RequestedExecution,
    device: torch.device,
    directory: Path,
    limit: int | None = None,
) -> ResidentTraining:
    host = read_training_workload(
        request, selected, partial(read_source, directory), session_limit=limit
    )

    return prepare_fresh_training(host, device)


def _execute(_verb: str, payload: bytes, source: Path, report: Path) -> EngineReport:
    request = parse_request(payload)
    directory = source.parent
    transaction = open_publication(request.output_directory, directory, report)
    try:
        _require_supported_operation(request)
        selected, device = _select(request)
        if request.verb == "capabilities":
            return publish_capabilities(request, device, directory, transaction)
        if request.verb == "init":
            return initialize(request, selected, device, directory, transaction)
        if request.verb == "train":
            with _prepare_train(request, selected, device, directory) as training:
                training.run(training.work_limit)
                result = training.finish()
            return publish_training(request, selected, directory, transaction, result)
        with prepare_request(
            request, selected, device, partial(read_source, directory)
        ) as operation:
            operation.run(operation.work_limit)
            output = operation.finish()
        return publish_forward(request, selected, directory, transaction, output)
    except (ValueError, OSError, RuntimeError, FloatingPointError, MemoryError) as error:
        failure = _failed(request, error)
        transaction.publish({}, serialize_report(failure))
        return failure


def _session(verb: str, opening: SessionOpen, directory: Path, report: Path) -> PreparedSession:
    request = parse_session_request(opening, verb, ValueError)
    _require_supported_operation(request)
    selected, device = _select(request)
    transaction = open_publication(request.output_directory, directory, report)
    source = partial(
        authenticated_session_source,
        source_checkout,
        "python_pytorch",
        SOURCE_ROOTS,
        directory,
    )
    context = SessionContext(source(), source, report_path=report, directory=directory)
    if verb == "train":
        training = _prepare_train(request, selected, device, directory, opening.work_limit)
        return context.bind_training(
            training,
            partial(publish_training, request, selected, directory, transaction),
            cyclic=any(item.name == "train_sequence_control" for item in request.inputs),
        )
    operation = prepare_request(
        request, selected, device, partial(read_source, directory), session_limit=opening.work_limit
    )
    return context.bind_forward(
        operation, partial(publish_forward, request, selected, directory, transaction)
    )


def main() -> int:
    arguments = sys.argv[1:]
    if is_session_command(arguments) and arguments[0] in _SESSION_VERBS:
        failure = SessionFailurePolicy[Exception](
            open_publication, ValueError, OSError, lambda _request, error: error, _failed
        )
        return run_session_command(arguments, partial(_session, arguments[0]), failure.publish)
    return run_ordinary_command(
        arguments,
        partial(is_ordinary_command, known_verbs=_ORDINARY_VERBS),
        (partial(read_regular_request, maximum_byte_count=MAXIMUM_FRAME_BYTES), _execute),
        OrdinaryCommandPolicy(
            "capabilities|init|forward|train --request FILE --report FILE | "
            "forward|train --session --report FILE\n",
            ValueError,
            lambda _error: 2,
            None,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
