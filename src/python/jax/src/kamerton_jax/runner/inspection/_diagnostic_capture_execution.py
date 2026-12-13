"""Inactive authenticated capture connection; ordinary publication remains refused."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import jax
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticInspectionRequest,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import NormalizedLayoutTransform, TensorView
from kamerton_jax.engine import BackwardResult
from kamerton_jax.engine.differentiation._diagnostic_backward import (
    CapturedBackwardInput,
    stage_captured_backward,
)
from kamerton_jax.engine.differentiation._diagnostic_capture_arrays import DiagnosticCaptureArrays
from kamerton_jax.engine.differentiation._differentiation_boundary import (
    claim_prepared_differentiation,
)

from .._ordinary_artifacts import read_artifact
from .._ordinary_errors import invalid
from ._diagnostic_capture_selection import admit_capture_selection
from .diagnostic_snapshot import (
    DiagnosticRuntimeEvidence,
    capture_diagnostic_inspection_request,
)


@dataclass(frozen=True, slots=True)
class CapturedDiagnosticBackward:
    """One private backward and immutable inspection input, not an ordinary artifact."""

    backward: BackwardResult
    inspection: DiagnosticInspectionRequest


def execute_private_diagnostic_backward(
    selection: RequestArtifactReference,
    directory: Path,
    inputs: CapturedBackwardInput,
) -> CapturedDiagnosticBackward:
    """Authenticate selection before reverse, then snapshot before the one-use cache claim.

    PROTOCOL's diagnostic_capture_v1/report projection remains unselected. This
    function is intentionally not reachable from ordinary process dispatch.
    """
    if selection.name != "diagnostic_capture_selection":
        raise invalid("diagnostic selection has a different input role")
    groups = admit_capture_selection(read_artifact(selection, directory, PROTOCOL_FORMAT))
    candidate = stage_captured_backward(inputs, groups)
    copied = cast(
        DiagnosticCaptureArrays,
        jax.tree_util.tree_map(jax_backend.fresh_device_copy, candidate.capture),
    )
    wait = cast(Callable[[DiagnosticCaptureArrays], DiagnosticCaptureArrays], jax.block_until_ready)
    wait(copied)
    reverse = copied.reverse
    evidence = DiagnosticRuntimeEvidence(
        batch_identity=candidate.request.activation_cache.batch_identity,
        activation_cache=candidate.request.activation_cache,
        gated_activation_gradients=(
            None
            if reverse.gated_activation_gradients is None
            else tuple(_copied_view(value) for value in reverse.gated_activation_gradients)
        ),
        layer_activation_gradients=(
            None
            if reverse.layer_activation_gradients is None
            else tuple(_copied_view(value) for value in reverse.layer_activation_gradients)
        ),
        parameter_gradients=candidate.backward.gradient_registry,
        per_sample_losses=(
            None if copied.per_sample_losses is None else _copied_view(copied.per_sample_losses)
        ),
        output_gradient=(
            None if reverse.output_gradient is None else _copied_view(reverse.output_gradient)
        ),
    )
    inspection = capture_diagnostic_inspection_request(
        inputs.configuration, inputs.parameters, evidence
    )
    claim_prepared_differentiation(candidate.request)
    return CapturedDiagnosticBackward(candidate.backward, inspection)


def _copied_view(value: jax.Array) -> TensorView:
    """Admit an already copied/waited signal without an individual device wait."""
    return jax_backend.admit_array(value, NormalizedLayoutTransform.identity(value.ndim))
