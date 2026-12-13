//! Manual CubeCL engine leaves built against the shared backend-free Rust contracts.
//!
//! This isolated foundation is not an admitted or registered engine. It exposes untuned,
//! arithmetic-unattested dense, matrix, dtype-conversion, RMSNorm, residual, loss,
//! softmax-cross-entropy, and gated-activation operator probes used to establish shape, ownership,
//! launch, storage-boundary, and finite-value seams before any tuning choices are ported. These
//! host-probe routes are not admitted conformant execution routes. The crate also exposes shared
//! Rust-family configuration parsing, validation, serialization, and parameter-shape planning;
//! scalar/tensor conversion; and TensorPack authenticated read/write/hash operations without
//! wrapping or reimplementing them. Its unregistered engine owner can materialize one parameter
//! generation and execute a complete fp32 or bf16 graph forward and one-use reverse pass with
//! resident intermediate chaining and checked public boundaries; bf16 stores exact bfloat16
//! encodings once per declared output on every runtime. This adds no backend admission claim.
//! Engine checkpoint dump/load explicitly materializes the complete parameter registry at that
//! public boundary and never serves as hidden per-operator fallback. Its capability query reads one
//! live CubeCL runtime/device context and reports only the source operations and graph routes
//! present here.
//! The optimizer facade owns backend-neutral ports; its rust_cubecl adapter constructs, loads, and
//! explicitly checkpoint-dumps complete resident AdamW32 and typed hybrid blockwise-q8 state, and
//! builds complete fresh resident reset and step candidates without exposing the vendor runtime
//! to optimizer semantics. Reset adoption and event publication remain runner-owned.
//! Native read-only diagnostic adapters use the single Rust-family evaluator. Ordinary `inspect`
//! consumes authenticated parameters, native caches, gradient snapshots, supplied diagnostic
//! captures, and optimizer descriptor/state pairs without GPU runtime work. Public diagnostic
//! capture emission and public `selftest` result projection refuse with
//! `operation_not_implemented`.
//! BF16 persistent stores are two-byte encodings; the current per-operator widening buffers are
//! four-byte allocations, honestly labelled "bf16 values in fp32 storage" for those sites.
//! The host random-word facade constructs immutable streams, schedules
//! checked ranges, and converts exact full24 fractions over the shared determinism leaf.
//! CubeCL runtimes exist only on native targets; on a wasm target the crate is empty.
//! The runner's shell-free process adapter parses one closed request, dispatches the twelve ordinary
//! verbs, and publishes create-once reports. Its only offered configurations use HIP,
//! with distinct fp32 and bf16 storage. CPU kernels remain test-only references, not public
//! execution variants. `init` serves graph-only and both training optimizer variants;
//! `forward` and `backward` execute over
//! authenticated graph-only parameters under the fp32 and bf16 identities, publishing bf16
//! activations as exact encodings, and `backward` binds its gradient snapshot identity.
//! `capabilities` executes rust_cubecl's storage witnesses and host strict scalar battery on the requested
//! route's device and publishes the evidence it cites. The same registered predicates admit the
//! other verbs on their device: an unobserved target refuses every verb, a failed host scalar-semantics
//! battery refuses `init`, and an absent storage path refuses `forward` and `backward`
//! for that dtype, each with exit 5. Unserved roles report `operation_not_implemented`
//! at the reached route; no CPU execution identity is accepted.

#![cfg(not(target_family = "wasm"))]

mod backend_adapter;
#[path = "kernels/dense_backward.rs"]
mod dense_backward;
#[path = "kernels/dense_forward.rs"]
mod dense_forward;
use kamerton_diagnostics as diagnostics;
#[cfg(all(test, feature = "hip"))]
#[path = "../../test_support/canonical_comparison.rs"]
mod canonical_comparison;
#[path = "kernels/dtype_conversion.rs"]
mod dtype_conversion;
mod engine;
#[path = "kernels/error.rs"]
mod error;
#[cfg(test)]
use kamerton_runner_support as golden;
/// Derived repository location for this crate's retained-data fixture setup only.
#[cfg(test)]
const TEST_REPOSITORY_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
#[path = "kernels/graph_error.rs"]
mod graph_error;
#[path = "kernels/graph_support.rs"]
mod graph_support;
#[path = "kernels/host_boundary.rs"]
mod host_boundary;
#[path = "kernels/launch_geometry.rs"]
mod launch_geometry;
#[path = "kernels/library_matmul.rs"]
mod library_matmul;
#[path = "kernels/matrix_multiplication.rs"]
mod matrix_multiplication;
#[path = "kernels/mean_squared_error.rs"]
mod mean_squared_error;
pub mod optimizer;
use kamerton_determinism as random_word_generation;
#[path = "kernels/residual.rs"]
mod residual;
#[path = "kernels/rms_norm.rs"]
mod rms_norm;
mod runner;
#[path = "kernels/silu_swiglu.rs"]
mod silu_swiglu;
#[path = "kernels/softmax_cross_entropy.rs"]
mod softmax_cross_entropy;
#[path = "kernels/tensor_conversion.rs"]
mod tensor_conversion;

pub use backend_adapter::{CubeClOptimizerAllocation, CubeClOptimizerAllocationPort};
pub use dense_backward::{
    DenseBackwardHostRequest, DenseBackwardResult, execute_dense_backward_unattested,
};
pub use dense_forward::{DenseDispatchGeometry, execute_dense_forward_unattested};
pub use dtype_conversion::{
    DTypeConversionHostRequest, DTypeConversionResult, DTypeConversionSource,
    DTypeConversionValues, DTypeConversionViewClass, execute_dtype_conversion_unattested,
    validate_finite,
};
pub use engine::{
    CubeClActivationCache, CubeClActivationCacheError, CubeClCapabilityError,
    CubeClCapabilitySnapshot, CubeClDataTypeCapability, CubeClEngineStateArtifact,
    CubeClEngineStateDump, CubeClEngineStateError, CubeClGradientRegistry,
    CubeClGradientRegistryEntry, CubeClGraphBackwardError, CubeClGraphBackwardResult,
    CubeClGraphForwardError, CubeClGraphForwardResult, CubeClGraphTarget, CubeClNeuronResetWeights,
    CubeClParameterGenerationId, CubeClParameterInitializationError, CubeClParameterRegistry,
    CubeClParameterRegistryEntry, CubeClResidentPredictionOwner, CubeClResidentPredictionResult,
    CubeClRuntimeRoute, CubeClRuntimeTopology, CubeClStorageWitness, InitializedCubeClEngine,
    adopt_gradient_snapshot, backward, capture_parameters, capture_training_parameters, dump_state,
    evaluate_loss, export_activation_cache, forward, initialize, load_state,
    materialize_neuron_reset_weights, query_capabilities, restore_activation_cache,
};
pub use error::CubeClExecutionError;
pub use graph_error::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};
pub use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationError, ConfigurationRecord, GraphParameterRole,
    ParameterKind, ParameterShapeDescriptor, ParameterShapePlan, ParsedConfiguration,
    parse_configuration, plan_parameter_shapes, serialize_configuration, validate_configuration,
};
pub use kamerton_determinism::uniform_fraction;
pub use kamerton_dtypes::{
    BFloat16Bits, Binary32Bits, ScalarConversionDestination, ScalarConversionError,
    ScalarConversionRoute, convert_scalar,
};
pub use kamerton_tensorpack::{
    TensorPackError, TensorPackResourceBudget, TensorRecord, decode_tensorpack as read_tensor_pack,
    encode_tensorpack as write_tensor_pack, tensorpack_sha256 as hash_tensor_pack,
};
pub use matrix_multiplication::{
    MatrixMultiplicationHostRequest, MatrixMultiplicationResult,
    execute_matrix_multiplication_unattested,
};
pub use mean_squared_error::{
    MeanSquaredErrorBackwardHostRequest, MeanSquaredErrorBackwardResult,
    MeanSquaredErrorForwardHostRequest, MeanSquaredErrorForwardResult,
    execute_mean_squared_error_backward_unattested, execute_mean_squared_error_forward_unattested,
};
pub use random_word_generation::{
    RandomInputError, RandomStream, construct_stream, generate_words,
};
pub use residual::{
    ResidualBackwardHostRequest, ResidualBackwardResult, ResidualForwardHostRequest,
    ResidualForwardResult, execute_residual_backward_unattested,
    execute_residual_forward_unattested,
};
pub use rms_norm::{RmsNormHostRequest, RmsNormResult, execute_rms_norm_unattested};
pub use runner::diagnostic_snapshot::{
    CubeClDiagnosticCaptureError, CubeClDiagnosticRuntimeEvidence, CubeClDiagnosticSnapshot,
    capture_diagnostic_snapshot,
};
pub use runner::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationPlan,
    ArtifactPublicationReceipt, ArtifactPublicationSource, CubeClResetMaterialProvider,
    CubeClTrainingAdoptionError, CubeClTrainingResetCandidate, CubeClTrainingState,
    CubeClTrainingStepCandidate, DispatchRoute, DispatchSelection, ExecutionIdentityField,
    RequestDispatchError, RequestParseError, RequestParseFailureClass, dispatch, parse_request,
    publish_artifacts, run_process_with_source,
};
pub use runner::{
    CubeClOptimizerResetCandidate, CubeClOptimizerState, CubeClOptimizerStepCandidate, apply_step,
    reset_state,
};
pub use silu_swiglu::{SiluSwiGluHostRequest, SiluSwiGluResult, execute_silu_swiglu_unattested};
pub use softmax_cross_entropy::{
    SoftmaxCrossEntropyBackwardHostRequest, SoftmaxCrossEntropyBackwardResult,
    SoftmaxCrossEntropyForwardHostRequest, SoftmaxCrossEntropyForwardResult,
    execute_softmax_cross_entropy_backward_unattested,
    execute_softmax_cross_entropy_forward_unattested,
};
pub use tensor_conversion::{
    TensorConversionHostRequest, TensorConversionResult, TensorConversionValues, convert_tensor,
};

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

#[cfg(test)]
#[path = "kernels/transfer_observation.rs"]
mod transfer_observation;
