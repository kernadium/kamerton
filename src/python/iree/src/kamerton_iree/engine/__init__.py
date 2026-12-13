"""Engine-owned execution entrypoints for the JAX-exported StableHLO/IREE projection."""

from .errors import EngineError, EngineErrorCode
from .execution_profiles import (
    PRIVATE_EXECUTION_PROFILES,
    PrivateExecutionProfile,
    private_execution_profile,
    require_native_graph_profile,
)
from .jax_exported import (
    F64_COMPILER_ARGUMENTS,
    MANIFEST_SCHEMA,
    ExportedGraphExecutionResult,
    ExportedModuleSpec,
    ExportedOptimizerParameterSpec,
    ExportedOptimizerStepResult,
    ExportedResidentSession,
    ExportedScenarioManifest,
    ExportedSessionInputs,
    compile_exported_bundle_for_arguments,
    execute_exported_graph,
    execute_exported_optimizer_step,
    load_exported_manifest,
)

__all__ = [
    "F64_COMPILER_ARGUMENTS",
    "MANIFEST_SCHEMA",
    "PRIVATE_EXECUTION_PROFILES",
    "EngineError",
    "EngineErrorCode",
    "ExportedGraphExecutionResult",
    "ExportedModuleSpec",
    "ExportedOptimizerParameterSpec",
    "ExportedOptimizerStepResult",
    "ExportedResidentSession",
    "ExportedScenarioManifest",
    "ExportedSessionInputs",
    "PrivateExecutionProfile",
    "compile_exported_bundle_for_arguments",
    "execute_exported_graph",
    "execute_exported_optimizer_step",
    "load_exported_manifest",
    "private_execution_profile",
    "require_native_graph_profile",
]
