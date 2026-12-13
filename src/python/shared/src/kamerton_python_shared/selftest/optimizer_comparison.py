"""Checking-only optimizer capture DTOs and the sole Python selftest optimizer judge."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import TypedDict, Unpack

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_canonical.diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.diagnostics.tolerance_resolution import ElementaryRouteBinding
from kamerton_canonical.optimizer.ports import OptimizerStorageSpec
from kamerton_canonical.optimizer.state_persistence.state_records import OptimizerStepResult
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_canonical.optimizer.tolerance.tolerance_comparison import compare_optimizer_apply
from kamerton_python_shared.parameters.captured_bytes import (
    CapturedParameterRegistry,
    captured_parameter_fingerprint,
)
from kamerton_python_shared.selftest.verdict import tolerance_result_json


@dataclass(frozen=True, slots=True)
class JudgedOptimizerCapture:
    """Read-only DTO, constructed only after a native adapter authenticates actual bytes."""

    result: OptimizerStepResult
    parameter_generation_id: str
    parameter_fingerprint: str


@dataclass(frozen=True, slots=True)
class SelftestParameterRegistryPort:
    """No optimizer execution: only exact captured registry/content/epoch bindings."""

    plan: ParameterShapePlan
    captures: tuple[JudgedOptimizerCapture, ...]

    def specifications(
        self, registry: CapturedParameterRegistry
    ) -> tuple[OptimizerStorageSpec, ...]:
        self.fingerprint(registry)
        return tuple(
            OptimizerStorageSpec(name=name, shape=value.shape) for name, value in registry.items()
        )

    def fingerprint(self, registry: CapturedParameterRegistry) -> str:
        return captured_parameter_fingerprint(self.plan, registry)

    def generation_id(self, registry: CapturedParameterRegistry, fingerprint: str) -> str:
        captures = [row for row in self.captures if row.result.parameter_registry is registry]
        if (
            len(captures) != 1
            or self.fingerprint(registry) != fingerprint
            or captures[0].parameter_fingerprint != fingerprint
        ):
            raise ValueError("judge registry is not the original authenticated captured epoch")
        return captures[0].parameter_generation_id

    def bind_generation(
        self, registry: CapturedParameterRegistry, generation_id: str, fingerprint: str
    ) -> CapturedParameterRegistry:
        if self.fingerprint(registry) != fingerprint or not any(
            row.parameter_generation_id == generation_id
            and row.parameter_fingerprint == fingerprint
            for row in self.captures
        ):
            raise ValueError("judge snapshot generation/content does not match any actual capture")
        return MappingProxyType(dict(registry))


class _OptimizerJudgeArguments(TypedDict):
    configuration: ConfigurationRecord
    golden: JudgedOptimizerCapture
    candidate: JudgedOptimizerCapture
    tolerance: bytes
    tolerance_sha256: str
    route_bindings: tuple[ElementaryRouteBinding, ...]
    catalog: ElementaryEnvelopeCatalog
    scope: CalibratedToleranceScope


def judge_optimizer_capture(**arguments: Unpack[_OptimizerJudgeArguments]) -> bytes:
    """Canonical code judges authenticated DTOs; never produces engine state or parameters."""
    configuration, golden, candidate = (
        arguments["configuration"],
        arguments["golden"],
        arguments["candidate"],
    )
    if type(golden) is not JudgedOptimizerCapture or type(candidate) is not JudgedOptimizerCapture:
        raise TypeError("optimizer judging requires exact authenticated capture DTOs")
    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        raise ValueError("optimizer selftest requires the admitted optimizer configuration")
    asset = decode_optimizer_tolerance_asset(
        arguments["tolerance"],
        expected_byte_count=len(arguments["tolerance"]),
        expected_sha256=arguments["tolerance_sha256"],
    )
    plan = plan_parameter_shapes(configuration.model_configuration)
    return tolerance_result_json(
        compare_optimizer_apply(
            parameter_plan=plan,
            optimizer=optimizer,
            golden=golden.result,
            candidate=candidate.result,
            asset=asset,
            route_bindings=arguments["route_bindings"],
            envelope_catalog=arguments["catalog"],
            parameter_registry_port=SelftestParameterRegistryPort(plan, (golden, candidate)),
            calibrated_scope=arguments["scope"],
        )
    )
