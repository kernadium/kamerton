"""Capture this JAX device, then publish the Python-family capability representation."""

from kamerton_python_shared.runner.capability_projection import (
    PublicCapabilityCapture,
    project_public_capabilities,
)

from ...data_type import TensorView
from .._ordinary_admission import JaxRoute
from .public_capability_capture import capture_public_observations


def capture_public_capabilities(
    anchor: TensorView, route: JaxRoute, evidence_path: str, producer_argv: tuple[str, ...]
) -> PublicCapabilityCapture:
    observations = capture_public_observations(anchor, route)
    return project_public_capabilities(observations, route, evidence_path, producer_argv)
