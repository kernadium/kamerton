"""The executor seams the report-first fault contract injects faults into.

Each seam is one executor stage reached after the report destination is pinned: its verb, the
request builder, the CPU boundary double that lets host stages reach it, and the module attribute
the test replaces with a raising function. ``SEAMS_BY_LABEL`` indexes them by ``verb:attribute``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Final

import pytest

from kamerton_triton._internal import capability_runtime
from kamerton_triton.runner import ordinary_init, unimplemented_operations
from kamerton_triton.runner.capabilities import ordinary_capabilities as capabilities
from kamerton_triton.runner.graph import ordinary_cache_consumer, ordinary_forward
from kamerton_triton.runner.reset import reset_neurons
from kamerton_triton.runner.training import (
    ordinary_apply_optimizer,
    ordinary_train,
    ordinary_train_step,
)
from kamerton_triton.runner.unimplemented_operations import PROTOCOL_ORDINARY_VERBS
from tests.runner.capabilities.capability_test_support import (
    capabilities_request,
    install_capability_device_boundary,
)
from tests.runner.ordinary.forward.ordinary_forward_test_support import (
    backward_document,
    install_backward_boundary,
    install_native_boundary,
    request_document,
)
from tests.runner.ordinary.init.ordinary_init_test_support import (
    init_document,
    install_init_host_boundary,
)
from tests.runner.ordinary.train.ordinary_train_native_test_support import (
    install_structural_boundary,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document
from tests.runner.reset.reset_neurons_test_support import (
    install_structural_reset_boundary,
    reset_document,
)

type Document = dict[str, object]
type Install = Callable[[pytest.MonkeyPatch], object]


def no_boundary(_monkeypatch: pytest.MonkeyPatch) -> None:
    return None


def _unimplemented(verb: str) -> Callable[[Path], Document]:
    def build(directory: Path) -> Document:
        return dict(request_document(directory), verb=verb, request_id=f"fault-{verb}")

    return build


@dataclass(frozen=True, slots=True)
class ExecutorSeam:
    """One executor stage reached after the report destination is pinned."""

    verb: str
    build: Callable[[Path], Document]
    install: Install
    module: ModuleType
    attribute: str

    @property
    def label(self) -> str:
        return f"{self.verb}:{self.attribute}"


FORWARD_SEAMS: Final = (
    ExecutorSeam("forward", request_document, no_boundary, ordinary_forward, "admit_forward"),
    ExecutorSeam(
        "forward", request_document, no_boundary, ordinary_forward, "_authenticate_inputs"
    ),
    ExecutorSeam("forward", request_document, no_boundary, ordinary_forward, "_execute_native"),
    ExecutorSeam(
        "forward", request_document, install_native_boundary, ordinary_forward, "_outputs"
    ),
)
BACKWARD_SEAMS: Final = (
    *(
        ExecutorSeam("backward", backward_document, no_boundary, ordinary_forward, name)
        for name in ("admit_backward", "_authenticate_inputs")
    ),
    *(
        ExecutorSeam(
            "backward", backward_document, install_backward_boundary, ordinary_forward, name
        )
        for name in ("_execute_native_backward", "backward_payloads")
    ),
)
TRAIN_SEAMS: Final = tuple(
    ExecutorSeam(
        "train-step", training_document, install_structural_boundary, ordinary_train_step, name
    )
    for name in (
        "admit_train_step",
        "authenticate_training_inputs",
        "producer_facts",
        "execute_native_training",
        "training_outputs",
        "training_provenance",
    )
)
RESET_SEAMS: Final = tuple(
    ExecutorSeam(
        "reset-neurons", reset_document, install_structural_reset_boundary, reset_neurons, name
    )
    for name in (
        "admit_reset_neurons",
        "authenticate_reset_inputs",
        "execute_native_reset",
        "reset_outputs",
    )
)
INIT_SEAMS: Final = tuple(
    ExecutorSeam("init", init_document, install_init_host_boundary, ordinary_init, name)
    for name in (
        "admit_initialization",
        "read_authenticated_artifact",
        "decode_initialization_input",
        "execute_native_initialization",
        "output_reference",
    )
)
CAPABILITY_SEAMS: Final = (
    ExecutorSeam("capabilities", capabilities_request, no_boundary, capabilities, "_admit"),
    ExecutorSeam(
        "capabilities",
        capabilities_request,
        install_capability_device_boundary,
        capability_runtime,
        "select_route_device_anchor",
    ),
    ExecutorSeam(
        "capabilities",
        capabilities_request,
        install_capability_device_boundary,
        capability_runtime,
        "observe_capability_runtime_device",
    ),
    *(
        ExecutorSeam(
            "capabilities",
            capabilities_request,
            install_capability_device_boundary,
            capabilities,
            name,
        )
        for name in ("producer_facts", "query_capabilities", "capabilities_document")
    ),
)
UNIMPLEMENTED_SEAMS: Final = tuple(
    ExecutorSeam(
        verb,
        _unimplemented(verb),
        no_boundary,
        unimplemented_operations,
        "unimplemented_outcome",
    )
    for verb in PROTOCOL_ORDINARY_VERBS
    if verb
    not in (
        "capabilities",
        "forward",
        "backward",
        "train-step",
        "train",
        "apply-optimizer",
        "reset-neurons",
        "init",
        "backward-from-cache",
        "dump-activations",
    )
)
SEAMS: Final = (
    ExecutorSeam("train", _unimplemented("train"), no_boundary, ordinary_train, "admit_train"),
    ExecutorSeam(
        "apply-optimizer",
        _unimplemented("apply-optimizer"),
        no_boundary,
        ordinary_apply_optimizer,
        "admit_apply",
    ),
    *(
        ExecutorSeam(verb, _unimplemented(verb), no_boundary, ordinary_cache_consumer, "_admit")
        for verb in ("backward-from-cache", "dump-activations")
    ),
    *FORWARD_SEAMS,
    *BACKWARD_SEAMS,
    *TRAIN_SEAMS,
    *RESET_SEAMS,
    *INIT_SEAMS,
    *CAPABILITY_SEAMS,
    *UNIMPLEMENTED_SEAMS,
)
SEAMS_BY_LABEL: Final = {seam.label: seam for seam in SEAMS}

__all__ = [
    "CAPABILITY_SEAMS",
    "SEAMS",
    "SEAMS_BY_LABEL",
    "Document",
    "ExecutorSeam",
    "no_boundary",
]


_NATIVE_CHATTER: Final = (
    "import sys\n"
    "sys.stdout.write('compiler stdout line\\n')\n"
    "sys.stderr.write('warning: _POSIX_C_SOURCE redefined\\n')\n"
)
_CHATTER_LINES: Final = (
    "compiler stdout line",
    "warning: _POSIX_C_SOURCE redefined",
    "native stdout line",
    "native stderr line",
)


def _chattering_executor(fault: BaseException | None) -> Callable[..., object]:
    def execute(*_arguments: object, **_keywords: object) -> object:
        subprocess.run((sys.executable, "-c", _NATIVE_CHATTER), check=True)
        os.write(1, b"native stdout line\n")
        os.write(2, b"native stderr line\n")
        if fault is not None:
            raise fault
        return SimpleNamespace(exit_code=0)

    return execute
