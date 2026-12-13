//! Value-only projection of the existing native witnesses; no device is bound here.

/// Observed native rust_burn capability evidence; no registration or protocol-success claim.
#[derive(Debug)]
pub struct BurnExecutedCapabilityObservation {
    /// Executed resident cycles, attached only by the capability verb, never ordinary preflight.
    pub resident_forward_sequence: Option<kamerton_contracts::v1::TrainingStateResidencyInventory>,
    /// Actual native environment/file guard; synthetic fixtures retain no runtime claim.
    pub native_configuration: Option<kamerton_native_inputs::NativeConfigurationInputs>,
    /// Actual authenticated HIP compiler executable/header inputs; absent on CPU.
    pub hip_compilation_inputs: Option<kamerton_native_inputs::HipCompilationInputs>,
    /// Exact explicit backend selection that executed these witnesses.
    pub backend_id: String,
    /// Canonical loaded HIP library file paths, SHA-256 identities and byte counts.
    /// CPU observations contain no HIP entries; synthetic parser fixtures are not runtime proof.
    pub runtime_libraries: Vec<(String, String, u64)>,
    /// Actual hipRuntimeGetVersion value after SDK-selected ABI/API checks; absent on CPU.
    pub hip_runtime_version: Option<i32>,
    /// CPU FP32 library witness; absent on the current BF16-only GPU route.
    pub fp32_projection: Option<BurnCapabilityWitness>,
    /// HIP runtime target suffix, or explicitly disclosed CPU compiler target architecture.
    pub architecture: String,
    /// Raw runtime device name; never used to synthesize an architecture.
    pub device_name: String,
    /// HIP runtime compilation fingerprint, or CPU compiler-target label (not a CPU hardware query).
    pub fingerprint: String,
    /// Burn supports_dtype observations in BF16, FP32 order; not execution claims.
    pub runtime_registered: [bool; 2],
    /// Executed BF16 and FP32 storage-add witnesses, in that order.
    pub storage: [BurnCapabilityWitness; 2],
    /// Executed BF16 library projection witness, without inferred native instruction selection.
    pub projection: BurnCapabilityWitness,
    /// Runtime-reported compute unit count, if exposed.
    pub compute_units: Option<u32>,
    /// Runtime-reported per-cube shared memory limit, not a route-use claim.
    pub shared_memory_bytes: usize,
    /// Runtime-reported minimum and maximum plane widths.
    pub plane_width: (u32, u32),
}

/// One executed dtype/provider witness with explicit failure retention.
#[derive(Debug)]
pub struct BurnCapabilityWitness {
    /// Exact expected FP32-widened output bits for the fixed witness.
    pub expected_bits: Vec<u32>,
    /// Actual readback bits, absent when the operation or readback refused.
    pub observed_bits: Option<Vec<u32>>,
    /// Actual setup/readback failure, if any; no silent zero fallback.
    pub error: Option<String>,
}

impl BurnCapabilityWitness {
    /// Only completed readback proves a boolean; execution errors leave proof unavailable.
    #[must_use]
    pub fn answer(&self) -> kamerton_contracts::v1::CapabilityAnswer {
        if self.observed_bits.is_none() || self.error.is_some() {
            kamerton_contracts::v1::CapabilityAnswer::NotClaimed
        } else {
            self.passed().into()
        }
    }
    /// Returns true only for exact output agreement and no setup/readback failure.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.error.is_none() && self.observed_bits.as_ref() == Some(&self.expected_bits)
    }
}

/// Refuses a foreign target or changed fixed witness definition before evidence projection.
pub(crate) fn validate(
    observation: &BurnExecutedCapabilityObservation,
) -> Result<(), &'static str> {
    if !target_matches(observation) {
        return Err("Burn observed target does not match its runtime fingerprint");
    }
    let storage = [3.0_f32, -2.0, 0.5, 16.0].map(f32::to_bits).to_vec();
    let projection = [1.0_f32, 2.0, -1.0, 0.5].map(f32::to_bits).to_vec();
    if observation
        .storage
        .iter()
        .any(|row| row.expected_bits != storage)
        || observation.projection.expected_bits != projection
        || observation
            .fp32_projection
            .as_ref()
            .is_some_and(|row| row.expected_bits != projection)
    {
        return Err("Burn capability witness definition differs from the executed source battery");
    }
    Ok(())
}

fn target_matches(observation: &BurnExecutedCapabilityObservation) -> bool {
    match observation.backend_id.as_str() {
        "burn_rocm" => {
            kamerton_contracts::v1::observed_target_suffix(&observation.fingerprint, "hip-kernel_")
                == Some(observation.architecture.as_str())
                && observation.fp32_projection.is_none()
        }
        "burn_flex" => {
            observation.fingerprint == format!("flex-cpu_{}", observation.architecture)
                && observation.architecture == std::env::consts::ARCH
                && observation.fp32_projection.is_some()
        }
        _ => false,
    }
}

/// Returns independent executed storage/library facts without native-instruction inference.
pub(crate) fn dtype_values(
    observation: &BurnExecutedCapabilityObservation,
) -> [[kamerton_contracts::v1::CapabilityAnswer; 3]; 2] {
    use kamerton_contracts::v1::CapabilityAnswer::NotClaimed;
    let native_matrix = NotClaimed;
    [
        [
            observation.storage[0].answer(),
            observation.projection.answer(),
            native_matrix,
        ],
        // FP32 library witness is CPU-only; the GPU still offers no FP32 complete graph.
        [
            observation.storage[1].answer(),
            observation
                .fp32_projection
                .as_ref()
                .map_or(NotClaimed, BurnCapabilityWitness::answer),
            native_matrix,
        ],
    ]
}

/// An ordinary route needs completed storage and projection observations for its dtype.
pub(crate) fn ordinary_answer(
    observation: &BurnExecutedCapabilityObservation,
    fp32: bool,
) -> kamerton_contracts::v1::CapabilityAnswer {
    use kamerton_contracts::v1::CapabilityAnswer::{NotClaimed, Proven};
    let projection = if fp32 {
        observation.fp32_projection.as_ref()
    } else {
        Some(&observation.projection)
    };
    match (
        observation.storage[usize::from(fp32)].answer(),
        projection.map_or(NotClaimed, BurnCapabilityWitness::answer),
    ) {
        (Proven(storage), Proven(projection)) => Proven(storage && projection),
        _ => NotClaimed,
    }
}
