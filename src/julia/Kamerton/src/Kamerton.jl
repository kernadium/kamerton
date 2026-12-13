module Kamerton

using SHA
using LinearAlgebra

include("errors.jl")
include("process_extent.jl")
include("json.jl")
include("configuration.jl")
include("configuration/cpu_topology.jl")
include("parameter_registry_contracts.jl")
include("gradient_registry_contracts.jl")
include("random_number_generation.jl")
include("strict_math_fixture.jl")
include("normal_conversion.jl")
include("parameter/parameter_initialization.jl")
include("engine/engine_parameter_initialization.jl")
include("engine/engine_parameter_registry.jl")
include("neuron_reset.jl")
include("engine/engine_neuron_reset_admission.jl")
include("engine/engine_neuron_reset_materialization.jl")
include("data_type.jl")
include("data_type/data_type_binding.jl")
include("data_type/data_type_binding_admission.jl")
include("tensor_view/tensor_view_storage.jl")
include("tensor_view.jl")
include("tensor_view/tensor_view_array_adapter.jl")
include("tensor_view/tensor_view_access.jl")
include("data_type/data_type_tensor_conversion.jl")
include("kernel_result_contracts.jl")
include("tensor_view/tensor_view_materialization.jl")
include("tensorpack.jl")
include("compute/backend/compute_backend.jl")
include("compute/backend/cpu_blas_topology.jl")
include("compute/backend/cpu_blas_bindings.jl")
include("compute/backend/cpu_blas_backend.jl")
include("engine.jl")
include("optimizer.jl")
include("diagnostics.jl")
include("runner.jl")
include("compute/engine/compute_forward.jl")
include("compute/engine/compute_cached_ops.jl")
include("compute/engine/compute_parameter_registry.jl")
include("compute/engine/compute_cache.jl")
include("runner/forward/cpu_blas_forward.jl")
include("runner/forward/cpu_blas_executor.jl")
include("runner/cache/cpu_cache_digest.jl")
include("runner/cache/cpu_blas_cache.jl")
include("runner/cache/cpu_blas_cached_backward.jl")
include("compute/optimizer/compute_q8_codec.jl")
include("compute/optimizer/compute_optimizer.jl")
include("compute/optimizer/compute_resident_optimizer.jl")
include("runner/training/compute_train_step.jl")
include("runner/execution/resident_model.jl")
include("runner/training/cpu_blas_optimizer_executor.jl")
include("runner/backward/cpu_blas_backward.jl")
include("runner/training/cpu_blas_train_step_products.jl")
include("runner/training/cpu_blas_training_session.jl")
include("runner/capabilities/cpu_blas_capabilities.jl")

export CapabilityRefused,
    ConfigurationError,
    DataTypeError,
    DiagnosticError,
    EngineError,
    NormalSamplerWindowExhausted,
    OperatorError,
    OptimizerError,
    ParameterRegistryError,
    RandomInputError,
    RunnerError,
    StrictMathFixtureError,
    TensorPackFormatError,
    TensorPackResourceError,
    TensorViewError

export CONFIGURATION_CONTRACT_ID,
    WorkloadConfiguration,
    AuthenticatedInitializationInput,
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
    model_identity_bytes,
    model_sha256,
    OptimizerStateCompatibility,
    derive_optimizer_state_compatibility,
    optimizer_state_compatibility_bytes,
    optimizer_state_compatibility_sha256,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    configuration_sha256,
    parse_configuration,
    plan_parameter_shapes,
    serialize_configuration,
    validate_configuration

export InitializationArtifactReference,
    InitializationRecord,
    initialization_record,
    encode_initialization_record,
    decode_initialization_record,
    initialization_record_sha256

export NormalAddress,
    NeuronResetSliceAddress,
    NeuronResetWeightSlices,
    ParameterGenerationId,
    ParameterRegistry,
    ParameterRegistryEntry,
    RandomStream,
    STRICT_MATH_FIXTURE_SCHEMA_VERSION,
    STRICT_MATH_FIXTURE_SOURCE_PATH,
    StrictMathFixtureIdentity,
    construct_stream,
    decode_word_offset,
    generate_words,
    inverse_square_root32,
    multiply_positive_normal32,
    down_projection_column,
    gate_projection_row,
    initialize_parameters,
    materialize_neuron_reset_weight_slices,
    neuron_reset_normal_address,
    neuron_reset_value,
    normal_conversion,
    parameter_initialization_scale,
    parameter_initialization_value,
    parameter_matrix_ordinal,
    parameter_values,
    parameter_normal_address,
    philox4x32_10,
    philox_word_at,
    strict_normal_math_supported,
    strict_math_fixture_identity,
    uniform_fraction,
    up_projection_row

export BFloat16,
    NormalizedLayoutTransform,
    TensorConversionResult,
    TensorView,
    convert_scalar,
    convert_tensor,
    destination_bits,
    native_tensor_view,
    tensor_view_class,
    validate_finite

# Public backend-adapter support surface; these are not ARCH-001 facade operations.
export AbstractTensorStorageIdentity,
    read_storage_element,
    storage_element_dtype,
    storage_extent_elements,
    write_storage_element!

export DenseBackwardResult,
    MatrixMultiplicationResult,
    ResidualBackwardResult,
    RmsNormBackwardResult,
    RmsNormForwardResult,
    SoftmaxCrossEntropyForwardResult,
    SwiGluBackwardResult,
    dense_backward,
    dense_forward,
    dtype_conversion,
    matrix_multiplication,
    mean_squared_error_backward,
    mean_squared_error_forward,
    residual_backward,
    residual_forward,
    rms_norm_backward,
    rms_norm_forward,
    silu_backward,
    silu_forward,
    softmax_cross_entropy_backward,
    softmax_cross_entropy_forward,
    swiglu_backward,
    swiglu_forward

export TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    hash_tensor_pack,
    read_tensor_pack,
    write_tensor_pack

export BFLOAT16_CONFORMANCE,
    FP32_DIAGNOSTIC,
    ActivationCache,
    EducationalCapabilitySnapshot,
    EducationalDataTypeCapability,
    EducationalExecutionProfile,
    EngineStateArtifact,
    EngineStateDump,
    GradientRegistry,
    GradientRegistryEntry,
    GraphBackwardResult,
    GraphForwardResult,
    InitializedEngine,
    dump_state,
    gradient_values,
    initialize,
    load_state!,
    load_prediction,
    load_training,
    predict!,
    train_step!,
    query_capabilities

export AbstractOptimizerResetMaterialProvider,
    Binary32MomentStorage,
    BlockwiseQ8MomentStorage,
    OptimizerFreezeSelection,
    OptimizerParameterMomentState,
    OptimizerResetAuthorityValues,
    OptimizerResetCandidate,
    OptimizerResetCoordinate,
    OptimizerResetEvent,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetRequest,
    OptimizerResetSelection,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
    OptimizerState,
    OptimizerStateAndLedger,
    OptimizerStateArtifact,
    OptimizerStateBindings,
    OptimizerStateDump,
    OptimizerStepCandidate,
    OptimizerStepRequest,
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    UpdateCohortAgeState,
    binary32_values,
    create_state,
    load_state,
    materialize_reset,
    q8_codes,
    q8_scales,
    reset_state

export AbstractCompletedResetMaterialReplay,
    AbstractCompletedResetQ8Replay,
    AbstractCompletedResetSnapshotSource,
    AbstractDiagnosticEngineSnapshot,
    AbstractDiagnosticOptimizerSnapshot,
    AbstractDiagnosticResetPolicy,
    CompletedResetBinary32Payload,
    CompletedResetBytePayload,
    CompletedResetCohortSnapshot,
    CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot,
    CompletedResetLedgerEntrySnapshot,
    CompletedResetLedgerSnapshot,
    CompletedResetMaterialReplayRequest,
    CompletedResetMaterialSlice,
    CompletedResetMomentSnapshot,
    CompletedResetParameterSnapshot,
    CompletedResetQ8ReplayRequest,
    CompletedResetStateSnapshot,
    CompletedResetValidation,
    CompletedResetValidationRequest,
    DiagnosticComponentDefinition,
    DiagnosticFieldDefinition,
    DiagnosticInspection,
    DiagnosticInspectionRequest,
    DiagnosticMetric,
    DiagnosticNeuronCoordinate,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
    DiagnosticProvenance,
    DiagnosticRawNumbers,
    DiagnosticRawValue,
    DiagnosticResetPlan,
    DiagnosticResetPlanRequest,
    DiagnosticSubjectId,
    DiagnosticUnavailableReason,
    capture_completed_reset_snapshot,
    diagnostic_configuration_sha256,
    diagnostic_first_moment_codebook,
    diagnostic_layer_signal,
    diagnostic_neuron_signal,
    diagnostic_optimizer_parameter_state,
    diagnostic_optimizer_variant,
    diagnostic_parameter,
    diagnostic_parameter_generation_id,
    diagnostic_parameter_gradient,
    diagnostic_per_sample_losses,
    diagnostic_policy_identity,
    diagnostic_snapshot_identity,
    inspect,
    propose_reset_plan,
    replay_completed_reset_material,
    replay_completed_reset_q8,
    select_reset_coordinates,
    validate_completed_reset

# Public runner adapter support plus the exact five ARCH-001 runner operations below.
export AbstractRunnerArtifactWriter,
    AbstractRunnerExecutor,
    OrderedBatchCancellationReceipt,
    OrderedBatchCancellationSource,
    OrderedBatchItem,
    OrderedBatchItemResult,
    OrderedBatchRequest,
    OrderedBatchResult,
    RunnerArtifactPayload,
    RunnerArtifactReference,
    RunnerArtifactWrite,
    RunnerArtifactWriteReceipt,
    RunnerCapabilityAuthority,
    RunnerDispatchRequest,
    RunnerExecutionResult,
    RunnerOutputDeclaration,
    RunnerPublicationPlan,
    RunnerPublicationReceipt,
    RunnerRequest,
    RunnerSingleRequestResult,
    artifact_exists,
    cancel,
    dispatch,
    parse_request,
    publish_artifacts,
    publish_create_once!,
    run_ordered_batch

function __init__()
    _initialize_strict_normal_math!()
    return nothing
end

end
