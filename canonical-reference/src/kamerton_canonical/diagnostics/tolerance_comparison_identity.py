"""Map persisted observables to their existing owned comparison identities."""

from typing import Literal

from ..errors import CanonicalReferenceError


def gradient_trace_site(parameter_name: str) -> str:
    """Name the GRAPH-001 gradient store for an existing parameter."""
    if parameter_name == "final_normalization.normalization_scale":
        return "final_normalization.scale_gradient"
    if parameter_name.endswith(".normalization_scale"):
        return f"{parameter_name.removesuffix('.normalization_scale')}.normalization.scale_gradient"
    if parameter_name.endswith(".weight"):
        return f"{parameter_name.removesuffix('.weight')}.weight_gradient"
    if parameter_name.endswith(".bias"):
        return f"{parameter_name.removesuffix('.bias')}.bias_gradient"
    raise CanonicalReferenceError(f"parameter {parameter_name} has no GRAPH-001 gradient store")


def phase_comparison_id(site: str, *, phase: Literal["forward", "backward"]) -> str:
    """Map an existing persisted observable to its owned tolerance trace identity."""
    if phase == "forward":
        return "output_projection" if site in {"prediction", "logits"} else site
    if site == "loss":
        return "loss"
    if site == "input_gradient":
        return "input_projection.input_gradient"
    return gradient_trace_site(site)


def calibrated_comparison_id(family: str, stored_name: str) -> str:
    """Project a full stored selector, never infer qualification from a case or phase."""
    if family == "masters":
        return stored_name + ".master_parameter"
    if family != "graph":
        return stored_name
    backward = stored_name in {"loss", "input_gradient"} or stored_name.endswith(
        (".weight", ".bias", ".normalization_scale")
    )
    return phase_comparison_id(stored_name, phase="backward" if backward else "forward")
