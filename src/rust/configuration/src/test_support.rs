//! Shared construction and contract support used only by Rust-family tests.

mod codec_contract;
pub mod consumer_contract;
pub mod golden_configuration;
mod semantic_records;
pub use semantic_records::semantic_record_mutations;

/// Test-only per-thread persistence receipt value, shared by the host state owners.
#[derive(Default)]
pub struct PersistenceCounts(std::cell::Cell<(usize, usize)>);

impl PersistenceCounts {
    /// Constructs empty dump/load counters without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self(std::cell::Cell::new((0, 0)))
    }
    /// Records one actual persistence boundary; `dump` distinguishes encoding from admission.
    pub fn record(&self, dump: bool) {
        let (dumps, loads) = self.0.get();
        self.0
            .set((dumps + usize::from(dump), loads + usize::from(!dump)));
    }
    /// Returns the observed counts and clears the current thread's receipt.
    pub fn take(&self) -> (usize, usize) {
        self.0.replace((0, 0))
    }
}

/// Defines independent test-only receipts at each host owner's actual persistence boundary.
#[macro_export]
macro_rules! host_persistence_receipts {
    () => {
        std::thread_local! {
            static COUNTS: $crate::test_support::PersistenceCounts =
                const { $crate::test_support::PersistenceCounts::new() };
        }
        pub(super) fn record_dump() {
            COUNTS.with(|counts| counts.record(true));
        }
        pub(super) fn record_load() {
            COUNTS.with(|counts| counts.record(false));
        }
        /// Takes and clears this thread's actual persistence boundary counts.
        pub fn take() -> (usize, usize) {
            COUNTS.with($crate::test_support::PersistenceCounts::take)
        }
    };
}

use crate::{
    AuthenticatedInitializationInput, ConfigurationError, ExecutionConfiguration,
    ExecutionConfigurationValues, ModelConfiguration, ModelConfigurationValues, NumericDataType,
};

/// Constructs the `rust_educational` CPU scalar execution configuration for FP32 or BF16 tests.
///
/// # Errors
/// Returns a configuration error if execution configuration validation fails.
pub fn educational_execution_configuration(
    bf16: bool,
) -> Result<ExecutionConfiguration, ConfigurationError> {
    let dtype = if bf16 {
        NumericDataType::Bfloat16
    } else {
        NumericDataType::Float32
    };
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_educational".into(),
        backend_id: "cpu_scalar".into(),
        provider_id: "project_owned_scalar".into(),
        configuration_id: if bf16 {
            "rust_educational_cpu_scalar_bf16"
        } else {
            "rust_educational_cpu_scalar_fp32"
        }
        .into(),
        target_id: "cpu".into(),
        device_id: "host_cpu".into(),
        master_data_type: NumericDataType::Float32,
        compute_data_type: dtype,
        accumulation_data_type: NumericDataType::Float32,
        storage_data_type: dtype,
        materialization_permission: "forbid".into(),
    })
}

/// Constructs authenticated initialization input for unit-test scenarios.
///
/// # Errors
///
/// Returns a configuration refusal if input admission fails.
pub fn initialization_input(
    seed: u64,
) -> Result<AuthenticatedInitializationInput, ConfigurationError> {
    let bytes = format!("{{\"parameter_seed\":\"0x{seed:016x}\"}}");
    AuthenticatedInitializationInput::admit(
        bytes.as_bytes(),
        bytes.len() as u64,
        &crate::configuration_sha256(bytes.as_bytes()),
    )
}

/// Constructs model dimensions for unit-test scenarios.
///
/// # Errors
///
/// Returns a refusal if dimensions or values are invalid.
pub fn model_configuration(
    input: i32,
    width: i32,
    intermediate: i32,
    blocks: i32,
    output: i32,
    output_bias: bool,
) -> Result<ModelConfiguration, ConfigurationError> {
    ModelConfiguration::new(ModelConfigurationValues {
        input_width: input,
        model_width: width,
        intermediate_width: intermediate,
        block_count: blocks,
        output_width: output,
        output_bias,
        rms_epsilon: 1.0e-6,
    })
}

// Exact mode-free codec fixtures. The graph-only bytes also name the identical golden
// configuration fixture; no retained artifact or numerical known answer is regenerated.
/// Local mode-free graph-only codec fixture bytes.
pub const GRAPH_ONLY: &[u8] = golden_configuration::BENIGN_MSE_BF16.as_bytes();
/// Runtime transport identity computed from these authored fixture bytes, not a repository pin.
pub static GRAPH_ONLY_SHA256: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| crate::configuration_sha256(GRAPH_ONLY));

/// Local mode-free training codec fixture bytes.
pub const TRAINING: &[u8] = br#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"fp32","configuration_id":"scen001_adamw32_mse_biasless_fp32","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":false,"output_width":64,"rms_epsilon":9.999999974752427e-7},"optimizer_configuration":{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612},"workload_configuration":{"batch_size":4,"loss_identity":"mean_squared_error"}}"#;
/// Runtime transport identity computed from these authored fixture bytes, not a repository pin.
pub static TRAINING_SHA256: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| crate::configuration_sha256(TRAINING));

/// Constructs a unit-test lineage with explicit synthetic artifact references.
///
/// This helper never authenticates retained production artifacts.
///
/// # Errors
///
/// Returns a refusal if initialization or model admission fails.
pub fn initialization_record(
    model: &ModelConfiguration,
    seed: u64,
) -> Result<crate::InitializationRecord, ConfigurationError> {
    let reference = |name: &str| {
        kamerton_contracts::v1::ArtifactReference::new(
            name.into(),
            "kamerton:tensorpack:1.0".into(),
            "application/vnd.kamerton.tensorpack.v1".into(),
            format!("{name}.tpk").into(),
            "1".into(),
            "0".repeat(64).into(),
        )
    };
    crate::InitializationRecord::create(
        model,
        &initialization_input(seed)?,
        reference("initial_parameters"),
        &"a".repeat(64),
        Some(reference("initial_optimizer_state_tensorpack")),
    )
}
