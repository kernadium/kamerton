//! Burn autodiff leaves built against the shared backend-free Rust contracts.
//!
//! This source candidate remains unregistered and unattested. One shared model serves the explicitly
//! selected Burn-own CPU Flex and ROCm routes. Its ROCm candidate selects Burn autodiff over fusion over
//! CubeCL and implements one complete retained graph-forward route through every configured block
//! and output head; first-block RMSNorm/projection/residual segment entry points are test-only.
//! Its complete graph reverse is retained as a source candidate and does not claim
//! arithmetic or numerical conformance. Its optimizer facade constructs complete fresh
//! AdamW32 and hybrid blockwise-q8 resident state, then applies either mandatory variant to a
//! complete resident gradient/state generation through the consumer-owned Burn adapter. The apply
//! facade returns a private, nonadopted parameter-and-state candidate after bounded device
//! receipts. Developer-only comparison export materializes one authenticated request/candidate pair
//! as shared TensorPack bytes without entering the resident training path. A runner-owned source
//! candidate now composes resident graph reverse with that apply path and atomically adopts
//! authenticated current-generation candidates without downloading gradient or parameter
//! payloads. Its reset operation authenticates external material and the live OPT-AGE-001 continuity
//! ledger, stages nonalias resident parameters and both mandatory optimizer representations, and
//! atomically publishes the resulting ledger/event only with successful runner adoption. Reset's
//! complete parameter readback is an explicit generation-authentication boundary, not an ordinary
//! training fallback. No registration, backend admission, or training-throughput claim follows.
//! The crate
//! also exposes shared Rust-family configuration parsing, validation,
//! serialization, and parameter-shape planning; scalar/tensor conversion; and TensorPack
//! authenticated read/write/hash operations without wrapping or reimplementing them. Its host
//! random-word facade constructs immutable streams, schedules checked ranges, and converts exact
//! full24 fractions over the shared Rust-family determinism leaf. Its engine-state dump performs
//! one explicit complete parameter checkpoint readback and returns bytes only after a bounded
//! authenticated TensorPack reread derives the canonical content generation while resident
//! training retains its separate local lineage. State load authenticates and completes a fresh
//! same-device registry before one atomic adoption and cache invalidation. Its
//! capability query distinguishes live Burn backend dtype availability from rust_burn's selected graph
//! route without creating a protocol, registry, or admission claim. Explicit diagnostics capture
//! materializes one immutable parameter-and-optimizer snapshot and delegates every formula to the
//! single backend-free Rust-family implementation; ordinary training remains resident.

#[cfg(any(feature = "cpu", feature = "rocm"))]
mod backend;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod backend_adapter;
#[cfg(any(feature = "cpu", feature = "rocm"))]
use kamerton_diagnostics as diagnostics;
#[path = "kernels/dtype_conversion.rs"]
mod dtype_conversion;
mod engine;
#[path = "kernels/error.rs"]
mod error;
#[path = "kernels/graph_error.rs"]
mod graph_error;
#[path = "kernels/graph_support.rs"]
mod graph_support;
#[path = "kernels/host_boundary.rs"]
mod host_boundary;
mod optimizer;
#[path = "runner/process/mod.rs"]
mod process;
use kamerton_determinism as random_word_generation;
pub use process::{run_process, run_process_with_source};
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod runner;
#[path = "kernels/tensor_conversion.rs"]
mod tensor_conversion;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[path = "kernels/transfer_observation.rs"]
mod transfer_observation;

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use backend::{BurnCpuBackend, BurnCpuTrainingBackend};
#[cfg(feature = "rocm")]
pub use backend::{BurnRocmBackend, BurnRocmTrainingBackend};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use backend_adapter::{
    BurnOptimizerAdapterError, BurnOptimizerAllocation, BurnOptimizerContext,
};
pub use dtype_conversion::{
    DTypeConversionHostRequest, DTypeConversionResult, DTypeConversionSource,
    DTypeConversionValues, execute_dtype_conversion_unattested, validate_finite,
};
#[cfg(feature = "rocm")]
pub use engine::initialize_rocm_unregistered;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use engine::{
    ActivationCacheError, BurnActivationCache, BurnGradientRegistry, BurnGradientRegistryEntry,
    BurnGraphBackwardError, BurnGraphBackwardResult, BurnGraphForwardError, BurnGraphForwardResult,
    BurnGraphTarget, BurnParameterLookupError, BurnResidentPredictionError,
    BurnResidentPredictionOwner, BurnRmsNormTrainingError, backward, capture_parameters,
    export_activation_cache, forward, forward_with_cache_retention,
    forward_with_diagnostic_retention, import_gradients, initialize_cpu_unregistered,
    initialize_selected_unregistered,
};
#[cfg(test)]
pub use engine::{
    BurnCapabilityRoute, BurnCapabilitySnapshot, BurnDataTypeCapability, query_capabilities,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use engine::{
    BurnCapabilityWitness, BurnExecutedCapabilityObservation,
    query_capability_evidence_for_backend, query_capability_evidence_unregistered,
};
pub use engine::{
    BurnEngineStateArtifact, BurnEngineStateDump, BurnEngineStateError, BurnParameterGenerationId,
    BurnParameterInitializationError, BurnParameterRegistry, BurnParameterRegistryEntry,
    InitializedBurnEngine, dump_state, load_state,
};
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub use engine::{
    BurnProjectionTrainingError, BurnProjectionTrainingResult, BurnResidualBlockTrainingError,
    BurnResidualBlockTrainingResult, BurnRmsNormTrainingResult,
    execute_first_block_projections_bf16_training_unregistered,
    execute_first_block_rms_norm_bf16_training_unregistered,
    execute_first_residual_block_bf16_training_unregistered,
};
pub use error::BurnDenseError;
pub use graph_error::{BurnGraphError, BurnGraphStage, BurnGraphTensorRole};
pub use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationError, ConfigurationRecord, GraphParameterRole,
    ModelConfiguration, ParameterKind, ParameterShapeDescriptor, ParameterShapePlan,
    ParsedConfiguration, parse_configuration, plan_parameter_shapes, serialize_configuration,
    validate_configuration,
};
pub use kamerton_determinism::uniform_fraction;
pub use kamerton_diagnostics::{
    DiagnosticError, DiagnosticEvidenceDisposition, DiagnosticInspection,
    DiagnosticInspectionRequest, DiagnosticMetric, DiagnosticNeuronCoordinate,
    DiagnosticRawNumbers, DiagnosticRawValue, DiagnosticResetPlan, DiagnosticResetPlanRequest,
    DiagnosticResetPolicy, DiagnosticUnavailableReason, inspect, propose_reset_plan,
};
pub use kamerton_dtypes::{
    BFloat16Bits, Binary32Bits, ScalarConversionDestination, ScalarConversionError,
    ScalarConversionRoute, convert_scalar,
};
pub use kamerton_tensorpack::{
    TensorPackError, TensorPackResourceBudget, TensorRecord, decode_tensorpack as read_tensor_pack,
    encode_tensorpack as write_tensor_pack, tensorpack_sha256 as hash_tensor_pack,
};
pub use optimizer::{
    OptimizerBlockwiseQ8MomentState, OptimizerCohortAgeState, OptimizerMomentState,
    OptimizerMomentStorageKind, OptimizerParameterDescriptor, OptimizerParameterMomentState,
    OptimizerParameterSource, OptimizerParameterSourceError, OptimizerState,
    OptimizerStateAllocationAuthority, OptimizerStateAllocationError, OptimizerStateAllocationPort,
    OptimizerStateError, OptimizerStateInitialValue, OptimizerStateTensor,
    OptimizerStateTensorDescriptor, create_state,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use optimizer::{
    OptimizerFreezeSelection, OptimizerParameterStepCandidate, OptimizerResetAuthorityValues,
    OptimizerResetCoordinate, OptimizerResetError, OptimizerResetEvent, OptimizerResetEventSlice,
    OptimizerResetMaterialProvider, OptimizerResetMaterialProviderError,
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetPublication,
    OptimizerResetRequest, OptimizerResetSelection, OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis, OptimizerResetTensorMaterial, OptimizerStepCandidate,
    OptimizerStepError,
};
pub use random_word_generation::{
    RandomInputError, RandomStream, construct_stream, generate_words,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use runner::comparison_export::BurnOptimizerComparisonExportError;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub use runner::comparison_export::{
    BurnOptimizerComparisonExport, export_optimizer_step_for_comparison,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use runner::diagnostic_snapshot::{
    BurnDiagnosticCaptureError, BurnDiagnosticSnapshot, capture_diagnostic_snapshot,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use runner::{
    BurnOptimizerResetCandidate, BurnOptimizerStepCandidate, apply_step, apply_step_with_freeze,
    reset_state,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use runner::{
    BurnOptimizerStateDump, BurnOptimizerStateDumpError, BurnOptimizerStateLoadArtifacts,
    BurnOptimizerStateLoadError, BurnTrainingError, BurnTrainingResetCandidate, BurnTrainingState,
    BurnTrainingStepCandidate, dump_optimizer_state, load_optimizer_state,
};
pub use tensor_conversion::{
    TensorConversionHostRequest, TensorConversionResult, TensorConversionValues, convert_tensor,
};

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod when_configuration_is_parsed_tests;
#[cfg(test)]
mod when_random_stream_is_constructed_tests;
#[cfg(test)]
mod when_random_words_are_generated_tests;
#[cfg(test)]
mod when_scalar_conversion_is_evaluated_tests;
#[cfg(test)]
mod when_tensorpack_hash_is_evaluated_tests;
#[cfg(test)]
mod when_tensorpack_is_read_tests;
#[cfg(test)]
mod when_tensorpack_is_written_tests;
#[cfg(test)]
mod when_uniform_fraction_is_evaluated_tests;
