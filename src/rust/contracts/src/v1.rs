//! Backend-free semantic types belonging to the version-one contract.

mod artifact_content_identity;
mod canonical_json;
mod capabilities;
mod cohort_freeze_selection;
/// Source-owned semantic versions consumed by the Rust engines.
pub mod consumed_versions;
mod dense_projection;
mod element_data_type;
mod execution_identifier;
mod gradient_snapshot_record;
mod json_parser;
mod neuron_reset_generation_ledger;
mod optimizer_reset;
mod optimizer_state_wire;
mod parameter_fingerprint;
mod producer_report;
mod protocol;
mod report;
mod request_error;
pub mod request_schema;
#[path = "v1/selftest/selftest_fixtures.rs"]
mod selftest_fixtures;
#[path = "v1/selftest/selftest_report.rs"]
mod selftest_report;
#[path = "v1/selftest/selftest_roster.rs"]
mod selftest_roster;
#[path = "v1/selftest/selftest_templates.rs"]
mod selftest_templates;
#[path = "v1/snapshot/snapshot_decisions.rs"]
pub mod snapshot_decisions;
#[path = "v1/snapshot/snapshot_header.rs"]
mod snapshot_header;
#[path = "v1/snapshot/snapshot_json.rs"]
pub mod snapshot_json;
#[path = "v1/snapshot/snapshot_producer.rs"]
mod snapshot_producer;
#[path = "v1/snapshot/snapshot_record.rs"]
mod snapshot_record;
mod tensor_shape;
mod train_input_pairs;
mod unsigned_decimal;
mod update_provenance;

pub use artifact_content_identity::{ArtifactContentIdentity, ArtifactContentObservation};
pub use canonical_json::{
    JsonNumberSyntaxError, MAXIMUM_SAFE_JSON_INTEGER, ProtocolJsonError,
    canonicalize_protocol_json, format_configuration_binary64, is_json_integer_lexeme,
    scan_json_number_lexeme,
};
pub use capabilities::{
    CacheCapacity, CacheHierarchy, CacheLevel, CapabilitiesResult, CapabilityAnswer,
    CapabilityContractError, CapabilityDeviceKey, CapabilityDeviceRow, CapabilityEvidenceReference,
    CapabilityEvidenceValues, CapabilityFactSlot, CapabilityPredicateReference,
    CapabilityPredicateRegistration, CapabilityPredicateRegistrationValues, CapabilityPredicateRow,
    CapabilityRegistry, CapabilityTopology, DtypeCapabilityRow, InstructionRoute,
    NativeMatrixTileShape, TargetIdentity, TrainingStateResidencyInventory,
    TrainingStateResidencyRow, TrainingStateResidencyStatus, observed_target_suffix,
    project_capability_device_key,
};
pub use cohort_freeze_selection::{
    CohortFreezeSelection, CohortFreezeSelectionError, FreezeLeafDecodeError,
    decode_freeze_ordinals,
};
pub use dense_projection::{
    DenseForwardHostInputs, DenseProjectionError, DenseProjectionShape, DenseTensorRole,
};
pub use element_data_type::ElementDataType;
pub use execution_identifier::{ExecutionIdentityField, is_valid_execution_identifier};
pub use gradient_snapshot_record::GradientSnapshotRecord;
pub use json_parser::parse_json;
pub use neuron_reset_generation_ledger::{
    MAXIMUM_NEURON_RESET_GENERATION, NeuronResetGenerationEntry, NeuronResetGenerationLedger,
    NeuronResetGenerationLedgerError, decode_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger, maximum_neuron_reset_generation_ledger_byte_count,
    neuron_reset_generation_ledger_byte_count,
};
pub use optimizer_reset::{
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY, OPTIMIZER_RESET_MATERIAL_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_MATERIAL_ROUTE_IDENTITY, OptimizerResetAuthorityValues,
    OptimizerResetCoordinate, OptimizerResetEvent, OptimizerResetEventSlice,
    OptimizerResetEventValues, OptimizerResetMaterialAuthority, OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult, OptimizerResetRepresentationError, OptimizerResetSelection,
    OptimizerResetSliceMaterial, OptimizerResetTensorAxis, OptimizerResetTensorMaterial,
    ParsedOptimizerResetEvent, ResetSelectionDecodeError,
    authenticate_optimizer_reset_material_result, decode_optimizer_reset_tensor_material,
    decode_reset_coordinates, encode_optimizer_reset_event, encode_optimizer_reset_event_values,
    optimizer_reset_slice_sha256, parse_optimizer_reset_event,
};
pub use optimizer_state_wire::{OptimizerStateWireCursor, OptimizerStateWireLexicalError};
pub use parameter_fingerprint::parameter_fingerprint_sha256;
pub use producer_report::{
    CONSUMED_STATE_ROLES, ConsumedStateMismatch, SuccessfulProducerReport,
    SuccessfulProducerReportDecodeError, require_producer_sha256_member,
};
#[cfg(all(any(test, feature = "test-support"), not(target_family = "wasm")))]
pub use protocol::create_unique_temp_dir;
#[cfg(any(test, feature = "test-support"))]
pub use protocol::educational_fp32_execution;
pub use protocol::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues,
    ExecutionConfiguration, ExecutionConfigurationValues, FP16_NOT_IN_TRAINING_RECIPE,
    OutputDeclaration, ProtocolJsonValue,
};
pub use report::{
    CAPABILITY_REFUSED_EXIT_CODE, CAPABILITY_REFUSED_STATUS, CapabilityRefusal, EngineReport,
    EngineReportValues, FAILED_EXIT_CODE, FAILED_STATUS, IO_OR_FORMAT_ERROR_EXIT_CODE,
    IO_OR_FORMAT_ERROR_STATUS, NON_FINITE_EXIT_CODE, NON_FINITE_STATUS,
    OPERATION_NOT_IMPLEMENTED_REASON_CODE, ProtocolError, ReportContractError, SUCCESS_EXIT_CODE,
    SUCCESS_STATUS, USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_STATUS,
    serialize_report,
};
pub use request_error::{RequestParseError, RequestParseFailureClass};
pub use selftest_fixtures::{
    CommonSelftestFixture, SELFTEST_BUILD_INVENTORY, SelftestFixtureError,
    decode_common_selftest_rows,
};
pub use selftest_report::{SelftestNumericalProvider, SelftestReportRow, compose_selftest_report};
pub use selftest_roster::expand_selftest_roster;
pub use selftest_roster::{
    unresolved_envelopes as unresolved_selftest_envelopes,
    validate_row_tolerance as validate_selftest_row_tolerance,
    validate_tolerance_policy as validate_selftest_judging_policy,
};
pub use selftest_templates::{SelftestRouteTemplate, decode_selftest_route_templates};
pub use snapshot_header::validate_snapshot_header;
pub use snapshot_producer::{
    SnapshotProducerValues, locked_rust_toolchain, project_snapshot_producer,
};
pub use snapshot_record::{SnapshotRecordValues, project_snapshot_record};
pub use tensor_shape::{TensorShape, TensorShapeError};
pub use train_input_pairs::{
    MAXIMUM_CYCLIC_TRAIN_PAIRS, MAXIMUM_SESSION_WORK, TRAIN_SEQUENCE_CONTROL_ROLE,
    TRAIN_SEQUENCE_CONTROL_SCHEMA, TrainInputPair, decode_cyclic_train_input_pairs,
    decode_train_input_pairs, require_train_sequence_control_format, train_step_role,
};
pub use unsigned_decimal::{append_unsigned_decimal, read_unsigned_decimal};
pub use update_provenance::{validate_cyclic_train_updates, validate_update_provenance};
