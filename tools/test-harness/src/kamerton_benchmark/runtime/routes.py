"""Closed shipping-route facts and the BLAS settings those routes require and report."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import NamedTuple

from ..jsonio import BenchmarkError, JsonObject, require_string

_ENGINES = frozenset({"julia"})


class ShippingRoute(NamedTuple):
    """One registered shipping route the public probe may observe."""

    engine_id: str
    backend_id: str
    provider_id: str
    runs_on_host_cpu: bool


_CPU_BLAS_ROUTE = ShippingRoute("julia", "cpu_blas", "julia_project_owned_blas", True)
_ROUTES = frozenset(
    {
        _CPU_BLAS_ROUTE,
        ShippingRoute("julia", "reactant_xla", "reactant_project_owned_optimizer", False),
        ShippingRoute("julia", "reactant_xla", "reactant_project_owned_cpu_optimizer", True),
    }
)

# The CPU BLAS engine reports its mechanism/threads and, for a BLAS mechanism, the observed
# OpenBLAS core-name token. Project-owned loops have no BLAS kernel set to report.
_REPORTED_BLAS = re.compile(
    r" mechanism=(?P<mechanism>[a-z][a-z0-9_]*) threads=(?P<threads>[1-9][0-9]*)"
    r"(?: blas_kernel_set=(?P<blas_kernel_set>[A-Za-z0-9][A-Za-z0-9_.+\-]*))?\Z"
)


def runs_on_host_cpu(execution: JsonObject) -> bool:
    """A shipping route on the host CPU has no GPU observation to join or replay."""
    return execution.get("device_id") == "cpu"


def _shipping_route(engine_id: str, execution: JsonObject) -> ShippingRoute:
    return ShippingRoute(
        engine_id,
        require_string(execution.get("backend_id"), "registered backend"),
        require_string(execution.get("provider_id"), "registered provider"),
        runs_on_host_cpu(execution),
    )


def admitted_julia_route(engine_id: str, execution: JsonObject) -> ShippingRoute:
    """Choose the CPU or GPU runtime only for a registered native execution tuple."""
    route = _shipping_route(engine_id, execution)
    if (
        route not in _ROUTES
        or execution.get("device_id") != ("cpu" if route.runs_on_host_cpu else "gfx1151")
        or execution.get("engine_id") != engine_id
        or execution.get("target_id") != "native"
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "requested Julia runtime route is not admitted"
        )
    return route


def require_blas_launch_pin(route: ShippingRoute, environment: Mapping[str, object]) -> None:
    """Every Julia route but the CPU BLAS one launches with exactly one OpenBLAS thread.

    The CPU BLAS route sets its own OpenBLAS thread count and reports it (reported_blas_setting);
    the other routes keep the single-thread pin their ordinary launch declares.
    """
    if route != _CPU_BLAS_ROUTE and environment.get("OPENBLAS_NUM_THREADS") != "1":
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "ordinary launcher requires OPENBLAS_NUM_THREADS=1"
        )


def reports_blas_setting(execution: JsonObject) -> bool:
    """Whether this exact shipping route reports its own selected BLAS thread count."""
    engine = require_string(execution.get("engine_id"), "registered engine")
    return _shipping_route(engine, execution) == _CPU_BLAS_ROUTE


def reported_blas_setting(execution: JsonObject, executed_runtime: str) -> JsonObject | None:
    """The CPU BLAS route's own BLAS mechanism and thread count; other routes report none.

    The CPU BLAS launcher sets its OpenBLAS thread count itself (two or more, from the CPUs
    the process may run on), overriding any inherited OPENBLAS_NUM_THREADS, so the launch
    environment does not state the setting the engine ran; the engine's own report does.
    """
    if not reports_blas_setting(execution):
        return None
    reported = _REPORTED_BLAS.search(executed_runtime)
    fields = ("mechanism", "threads", "blas_kernel_set")
    repeated_or_misplaced = reported is not None and any(
        sum(token.startswith(name + "=") for token in executed_runtime.split())
        != (reported[name] is not None)
        for name in fields
    )
    if reported is None or repeated_or_misplaced:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY",
            "CPU BLAS capability evidence does not report its BLAS threads",
        )
    return {"mechanism": reported["mechanism"], "threads": int(reported["threads"])}
