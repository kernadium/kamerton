"""Unified JAX-exported StableHLO manifest, subprocess bridge, and IREE execution APIs."""

from .execution import execute_exported_graph, execute_exported_optimizer_step
from .exporter_bridge import export_configuration_stablehlo_bundle, resolve_jax_python
from .manifest import (
    MANIFEST_SCHEMA,
    ExportedModuleSpec,
    ExportedOptimizerParameterSpec,
    ExportedScenarioManifest,
    load_exported_manifest,
)
from .session import (
    F64_COMPILER_ARGUMENTS,
    ExportedBackwardExecutionResult,
    ExportedForwardExecutionResult,
    ExportedGraphExecutionResult,
    ExportedOptimizerStepResult,
    ExportedResidentSession,
    ExportedSessionInputs,
    compile_exported_bundle_for_arguments,
)

__all__ = [
    "F64_COMPILER_ARGUMENTS",
    "MANIFEST_SCHEMA",
    "ExportedBackwardExecutionResult",
    "ExportedForwardExecutionResult",
    "ExportedGraphExecutionResult",
    "ExportedModuleSpec",
    "ExportedOptimizerParameterSpec",
    "ExportedOptimizerStepResult",
    "ExportedResidentSession",
    "ExportedScenarioManifest",
    "ExportedSessionInputs",
    "compile_exported_bundle_for_arguments",
    "execute_exported_graph",
    "execute_exported_optimizer_step",
    "export_configuration_stablehlo_bundle",
    "load_exported_manifest",
    "resolve_jax_python",
]
