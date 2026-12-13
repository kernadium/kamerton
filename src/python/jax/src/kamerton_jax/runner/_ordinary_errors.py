"""JAX-owned mapping of ordinary failures into the existing protocol classes."""

from kamerton_python_shared.runner.request_transport import RunnerRequestError


class OrdinaryRequestError(RunnerRequestError):
    """Carry one existing report class; capability refusal is not inferred from exceptions."""


def invalid(message: str) -> OrdinaryRequestError:
    """Refuse a semantic configuration/artifact-role error."""
    return OrdinaryRequestError("usage_or_configuration_error", 2, message)


def unsupported(route: str) -> OrdinaryRequestError:
    """Report a known source route that has no implemented operation."""
    return OrdinaryRequestError("failed", 1, f"operation is not implemented: {route}", route)
