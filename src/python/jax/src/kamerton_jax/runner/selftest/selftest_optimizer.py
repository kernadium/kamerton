"""Prepared optimizer selftest: JAX-owned production, shared checking-only row assembly."""

from typing import Any

from kamerton_canonical.diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from kamerton_canonical.diagnostics.tolerance_resolution import ElementaryRouteBinding
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.selftest.optimizer_comparison import JudgedOptimizerCapture
from kamerton_python_shared.selftest.optimizer_execution import (
    NativeOptimizerStep,
    OptimizerSelftestJudging,
    OptimizerSelftestOperations,
    assemble_optimizer_step_capture,
    execute_optimizer_selftest,
    expected_optimizer_parameter_identity,
)

from kamerton_jax.configuration import ConfigurationRecord

from .._ordinary_admission import route_flushes_subnormals
from .selftest_fixtures import BuildSelftestFixtures
from .selftest_native_optimizer import capture_optimizer_selftest
from .selftest_optimizer_capture import authenticated_optimizer_capture
from .selftest_optimizer_inputs import prepare_optimizer_selftest, retained_parameter_identity


def _capture(
    fixtures: BuildSelftestFixtures, roster_id: str, apply_index: int
) -> NativeOptimizerStep:
    prepared = prepare_optimizer_selftest(fixtures, roster_id, apply_index)
    capture = capture_optimizer_selftest(prepared)
    return assemble_optimizer_step_capture(
        prepared.configuration, capture, authenticated_optimizer_capture
    )


def _authenticate_expected(
    configuration: ConfigurationRecord,
    parameters: bytes,
    state: OptimizerStateArtifactPayloads,
    identity: PayloadIdentity,
) -> JudgedOptimizerCapture:
    return authenticated_optimizer_capture(
        configuration,
        parameters,
        expected_optimizer_parameter_identity(
            configuration, parameters, state, identity, retained_parameter_identity
        ),
        state,
        identity,
    )


def execute_prepared_optimizer_selftest(
    fixtures: BuildSelftestFixtures,
    declaration: dict[str, Any],
    bindings: tuple[ElementaryRouteBinding, ...],
    catalog: ElementaryEnvelopeCatalog,
) -> dict[str, Any]:
    """No missing apply, ordinary refusal or NoEvidence is replaced with a success."""
    return execute_optimizer_selftest(
        fixtures,
        fixtures.execution,
        declaration,
        OptimizerSelftestJudging(
            bindings,
            catalog,
            flushes_subnormals=route_flushes_subnormals(fixtures.execution),
        ),
        OptimizerSelftestOperations(_capture, _authenticate_expected),
    )
