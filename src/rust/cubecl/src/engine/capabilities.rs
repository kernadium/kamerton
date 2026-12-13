//! rust_cubecl-owned capability facts from one live CubeCL runtime client and executed witnesses.
//!
//! Every dtype presence value is the result of rust_cubecl's storage witness executed on the queried
//! device; the runtime's own type registration is kept beside it as an observation only.

use std::panic::{RefUnwindSafe, catch_unwind};

use cubecl::ir::features::TypeUsage;
use cubecl::ir::{DeviceProperties, ElemType, FloatKind};
use kamerton_contracts::v1::ElementDataType;
use kamerton_determinism::{RandomInputError, StrictNormalMath, StrictScalarAssessment};

use super::capability_witness::{CubeClStorageWitness, execute_storage_witnesses};
use crate::library_matmul::{ProjectionRoute, projection_route};

mod error;
mod source_operations;
#[cfg(test)]
mod testing;

pub use error::CubeClCapabilityError;
use source_operations::SUPPORTED_OPERATIONS;

/// Cargo's compiler-selected target triple, forwarded into this binary by the build script.
#[cfg(test)]
const TARGET_TRIPLE: &str = env!("KAMERTON_RUST_TARGET_TRIPLE");
/// CubeCL's HIP compilation fingerprint prefix before the device's exact `gcnArchName`.
const HIP_FINGERPRINT_PREFIX: &str = "hip-kernel_";

/// One exact rust_cubecl runtime route whose live properties were accepted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CubeClRuntimeRoute {
    /// Test-only CubeCL CPU storage and kernel witness, not a shipped rust_cubecl route.
    #[cfg(test)]
    CpuDiagnostic,
    /// CubeCL's generated HIP route over the selected physical AMD device.
    HipAccelerator,
}

impl CubeClRuntimeRoute {
    /// Returns CubeCL's exact runtime identity.
    #[must_use]
    pub const fn runtime_name(self) -> &'static str {
        match self {
            #[cfg(test)]
            Self::CpuDiagnostic => "cpu",
            Self::HipAccelerator => "hip",
        }
    }

    /// Returns the human-readable runtime label used in runtime failure diagnostics.
    #[must_use]
    pub const fn runtime_label(self) -> &'static str {
        match self {
            #[cfg(test)]
            Self::CpuDiagnostic => "CPU",
            Self::HipAccelerator => "HIP",
        }
    }
}

/// One dtype row: rust_cubecl's executed presence, the runtime's own registration, and route claims.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CubeClDataTypeCapability {
    data_type: ElementDataType,
    type_present: kamerton_contracts::v1::CapabilityAnswer,
    runtime_type_registered: bool,
    library_accelerated: kamerton_contracts::v1::CapabilityAnswer,
    native_matrix_core_on_this_device: kamerton_contracts::v1::CapabilityAnswer,
}

impl CubeClDataTypeCapability {
    /// Returns the semantic dtype identity.
    #[must_use]
    pub const fn data_type(self) -> ElementDataType {
        self.data_type
    }

    /// Returns the executed storage verdict, unknown when no readback completed.
    #[must_use]
    pub const fn type_present(self) -> kamerton_contracts::v1::CapabilityAnswer {
        self.type_present
    }

    /// Returns whether the live CubeCL runtime registers its own buffer type for this dtype.
    #[must_use]
    pub const fn runtime_type_registered(self) -> bool {
        self.runtime_type_registered
    }

    /// Returns acceleration, unclaimed without bound library-route proof.
    #[must_use]
    pub const fn library_accelerated(self) -> kamerton_contracts::v1::CapabilityAnswer {
        self.library_accelerated
    }

    /// Returns matrix-unit use/non-use, unclaimed without bound instruction proof.
    #[must_use]
    pub const fn native_matrix_core_on_this_device(
        self,
    ) -> kamerton_contracts::v1::CapabilityAnswer {
        self.native_matrix_core_on_this_device
    }
}

/// Runtime-observed topology values that bound CubeCL launches.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CubeClRuntimeTopology {
    plane_size_minimum: u32,
    plane_size_maximum: u32,
    max_shared_memory_byte_count: usize,
    max_units_per_cube: u32,
    compute_unit_count: Option<u32>,
    cpu_core_count: Option<u32>,
}

impl CubeClRuntimeTopology {
    /// Returns the minimum plane width exposed by the runtime.
    #[must_use]
    pub const fn plane_size_minimum(&self) -> u32 {
        self.plane_size_minimum
    }

    /// Returns the maximum plane width exposed by the runtime.
    #[must_use]
    pub const fn plane_size_maximum(&self) -> u32 {
        self.plane_size_maximum
    }

    /// Returns the runtime's per-cube software-managed shared-memory limit.
    #[must_use]
    pub const fn max_shared_memory_byte_count(&self) -> usize {
        self.max_shared_memory_byte_count
    }

    /// Returns the maximum work units admitted in one CubeCL cube.
    #[must_use]
    pub const fn max_units_per_cube(&self) -> u32 {
        self.max_units_per_cube
    }

    /// Returns the runtime-reported accelerator compute-unit count when exposed.
    #[must_use]
    pub const fn compute_unit_count(&self) -> Option<u32> {
        self.compute_unit_count
    }

    /// Returns the runtime-reported CPU-core count when exposed.
    #[must_use]
    pub const fn cpu_core_count(&self) -> Option<u32> {
        self.cpu_core_count
    }
}

/// Immutable source-capability facts for one live rust_cubecl runtime/device context.
///
/// This engine-owned value is not a protocol result, registry entry, or admission claim.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CubeClCapabilitySnapshot {
    route: CubeClRuntimeRoute,
    device_name: String,
    compilation_fingerprint: String,
    target_observation: Option<String>,
    strict_scalar_assessment: Result<StrictScalarAssessment, RandomInputError>,
    data_type_capabilities: [CubeClDataTypeCapability; 2],
    storage_witnesses: Option<[CubeClStorageWitness; 2]>,
    hip_compilation_inputs: Option<kamerton_native_inputs::HipCompilationInputs>,
    topology: CubeClRuntimeTopology,
    /// BF16 then FP32: how each storage dtype's projections run on this device.
    projection_routes: [ProjectionRoute; 2],
}

impl CubeClCapabilitySnapshot {
    /// Returns the authenticated observed HIP compile inputs, absent on host test fixtures.
    #[must_use]
    pub fn hip_compilation_inputs(&self) -> Option<&kamerton_native_inputs::HipCompilationInputs> {
        self.hip_compilation_inputs.as_ref()
    }
    #[cfg(test)]
    pub(crate) fn with_synthetic_compute_unit_count(mut self, count: u32) -> Self {
        self.topology.compute_unit_count = Some(count);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_strict_scalar_assessment(
        mut self,
        assessment: StrictScalarAssessment,
    ) -> Self {
        self.strict_scalar_assessment = Ok(assessment);
        self
    }

    /// Returns the accepted runtime route.
    #[must_use]
    pub const fn route(&self) -> CubeClRuntimeRoute {
        self.route
    }

    /// Returns the runtime-observed physical-device display name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Returns the exact runtime compilation-cache device fingerprint.
    #[must_use]
    pub fn compilation_fingerprint(&self) -> &str {
        &self.compilation_fingerprint
    }

    /// Returns the exact target value observed for this route, or `None` when it is absent.
    ///
    /// The CPU route observes the compiler-selected Rust target triple built into this binary;
    /// the HIP route observes the device's exact `gcnArchName` from CubeCL's executed
    /// `hipGetDeviceProperties` query for the same device that runs every rust_cubecl kernel.
    #[must_use]
    pub fn target_observation(&self) -> Option<&str> {
        self.target_observation.as_deref()
    }

    /// Returns whether the frozen host strict scalar witness battery passed in this process.
    #[must_use]
    pub fn strict_scalar_semantics_supported(&self) -> bool {
        self.strict_scalar_assessment
            .as_ref()
            .is_ok_and(|assessment| {
                assessment
                    .witnesses()
                    .iter()
                    .all(|row| row.expected_bits == row.observed_bits)
            })
    }

    /// Returns the original host scalar readback without executing any operation again.
    ///
    /// # Errors
    /// Returns the original numerical refusal if the battery could not execute.
    pub fn strict_scalar_assessment(&self) -> Result<&StrictScalarAssessment, &RandomInputError> {
        self.strict_scalar_assessment.as_ref()
    }

    /// Returns the admitted strict scalar provider identity only when its battery passed.
    #[must_use]
    pub fn strict_scalar_provider_identity(&self) -> Option<&'static str> {
        if self.strict_scalar_semantics_supported() {
            Some(StrictNormalMath::IDENTITY)
        } else {
            None
        }
    }

    /// Returns the complete fixed-order bf16 and fp32 denominator.
    #[must_use]
    pub const fn data_type_capabilities(&self) -> &[CubeClDataTypeCapability; 2] {
        &self.data_type_capabilities
    }

    /// Returns the bf16 and binary32 storage witnesses executed on this device, in that order.
    ///
    /// `None` only for a snapshot that has not executed them; every queried snapshot has.
    #[must_use]
    pub const fn storage_witnesses(&self) -> Option<&[CubeClStorageWitness; 2]> {
        self.storage_witnesses.as_ref()
    }

    /// Returns topology facts read from this exact runtime client.
    #[must_use]
    pub const fn topology(&self) -> &CubeClRuntimeTopology {
        &self.topology
    }

    /// Returns how BF16, then FP32, projections run on this device.
    pub(crate) const fn projection_routes(&self) -> &[ProjectionRoute; 2] {
        &self.projection_routes
    }

    /// Returns the exact source operations implemented by this unregistered rust_cubecl candidate.
    #[must_use]
    pub fn supported_operations(&self) -> &'static [&'static str] {
        &SUPPORTED_OPERATIONS
    }

    /// Returns whether one canonical facade operation is present in rust_cubecl source.
    #[must_use]
    pub fn supports_operation(&self, operation: &str) -> bool {
        SUPPORTED_OPERATIONS.contains(&operation)
    }

    /// Returns whether any current rust_cubecl kernel claims a vector-instruction route.
    #[must_use]
    pub const fn vector_instruction_route_present(&self) -> bool {
        false
    }

    /// Returns whether the compiled projection routes include library-managed shared-memory staging.
    /// This is source-route presence, not emitted-instruction or numerical qualification.
    #[must_use]
    pub const fn software_managed_shared_memory_route_present(&self) -> bool {
        true
    }
}

pub(super) fn query_runtime_capabilities(
    device: &cubecl::Device,
) -> Result<CubeClCapabilitySnapshot, CubeClCapabilityError>
where
    cubecl::Device: RefUnwindSafe,
{
    let hip_compilation_inputs = super::hip_compilation_inputs(device)
        .map_err(|detail| CubeClCapabilityError::RuntimeCompilationInputs { detail })?;
    let client = catch_unwind(|| device.client()).map_err(|_panic| {
        CubeClCapabilityError::RuntimeUnavailable {
            runtime_type: "CubeCL explicit device",
        }
    })?;
    let mut snapshot = snapshot_from_properties(client.name(), client.properties())?;
    snapshot.hip_compilation_inputs = hip_compilation_inputs;
    Ok(snapshot.with_storage_witnesses(execute_storage_witnesses(&client)))
}

fn snapshot_from_properties(
    runtime_name: &'static str,
    properties: &DeviceProperties,
) -> Result<CubeClCapabilitySnapshot, CubeClCapabilityError> {
    let identity = &properties.identity;
    if identity.name.trim().is_empty() {
        return Err(CubeClCapabilityError::MissingDeviceIdentity {
            field: "device_name",
        });
    }
    if identity.fingerprint.trim().is_empty() {
        return Err(CubeClCapabilityError::MissingDeviceIdentity {
            field: "compilation_fingerprint",
        });
    }
    let route = route(runtime_name, &identity.fingerprint)?;
    let topology = topology(properties)?;
    Ok(CubeClCapabilitySnapshot {
        route,
        device_name: identity.name.clone(),
        compilation_fingerprint: identity.fingerprint.clone(),
        target_observation: target_observation(route, &identity.fingerprint).map(str::to_owned),
        strict_scalar_assessment: StrictNormalMath::assess(),
        data_type_capabilities: [
            data_type_capability(properties, ElementDataType::BFloat16, FloatKind::BF16),
            data_type_capability(properties, ElementDataType::Binary32, FloatKind::F32),
        ],
        storage_witnesses: None,
        hip_compilation_inputs: None,
        topology,
        projection_routes: [
            projection_route(properties, runtime_name, ElemType::Float(FloatKind::BF16)),
            projection_route(properties, runtime_name, ElemType::Float(FloatKind::F32)),
        ],
    })
}

impl CubeClCapabilitySnapshot {
    /// Adopts the executed witnesses: a dtype is present exactly when its own witness passed.
    fn with_storage_witnesses(mut self, witnesses: [CubeClStorageWitness; 2]) -> Self {
        for row in &mut self.data_type_capabilities {
            row.type_present = executed_presence(&witnesses, row.data_type);
        }
        self.storage_witnesses = Some(witnesses);
        self
    }
}

/// rust_cubecl stores bf16 and binary32 only; fp16 has no storage path to execute.
fn executed_presence(
    witnesses: &[CubeClStorageWitness; 2],
    data_type: ElementDataType,
) -> kamerton_contracts::v1::CapabilityAnswer {
    match data_type {
        ElementDataType::BFloat16 => witnesses[0].answer(),
        ElementDataType::Binary32 => witnesses[1].answer(),
        _ => kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
    }
}

fn target_observation(route: CubeClRuntimeRoute, fingerprint: &str) -> Option<&str> {
    match route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => Some(TARGET_TRIPLE).filter(|value| !value.is_empty()),
        CubeClRuntimeRoute::HipAccelerator => hip_architecture_name(fingerprint),
    }
}

/// Returns the exact `gcnArchName` CubeCL placed after its HIP fingerprint prefix, feature
/// suffixes and case retained, or `None` when the observation is absent or malformed.
pub(super) fn hip_architecture_name(fingerprint: &str) -> Option<&str> {
    fingerprint
        .strip_prefix(HIP_FINGERPRINT_PREFIX)
        .filter(|name| !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_graphic()))
}

fn route(
    runtime_name: &'static str,
    compilation_fingerprint: &str,
) -> Result<CubeClRuntimeRoute, CubeClCapabilityError> {
    let expected_prefix = match runtime_name {
        #[cfg(test)]
        "cpu" => "cpu_",
        "hip" => "hip-kernel_",
        _ => return Err(CubeClCapabilityError::UnsupportedRuntime { runtime_name }),
    };
    if !compilation_fingerprint.starts_with(expected_prefix) {
        return Err(CubeClCapabilityError::RuntimeFingerprintMismatch {
            runtime_name,
            compilation_fingerprint: compilation_fingerprint.to_owned(),
        });
    }
    #[cfg(test)]
    if runtime_name == "cpu" {
        return Ok(CubeClRuntimeRoute::CpuDiagnostic);
    }
    Ok(CubeClRuntimeRoute::HipAccelerator)
}

fn topology(properties: &DeviceProperties) -> Result<CubeClRuntimeTopology, CubeClCapabilityError> {
    let hardware = &properties.hardware;
    if hardware.plane_size_min == 0
        || hardware.plane_size_max < hardware.plane_size_min
        || hardware.max_shared_memory_size == 0
        || hardware.max_units_per_cube == 0
    {
        return Err(CubeClCapabilityError::InvalidRuntimeTopology);
    }
    Ok(CubeClRuntimeTopology {
        plane_size_minimum: hardware.plane_size_min,
        plane_size_maximum: hardware.plane_size_max,
        max_shared_memory_byte_count: hardware.max_shared_memory_size,
        max_units_per_cube: hardware.max_units_per_cube,
        compute_unit_count: hardware.num_streaming_multiprocessors,
        cpu_core_count: hardware.num_cpu_cores,
    })
}

/// Records the runtime's own buffer registration; presence waits for the executed witnesses.
///
/// Library and native-instruction use/non-use remain unknown without their bound route proof.
fn data_type_capability(
    properties: &DeviceProperties,
    data_type: ElementDataType,
    float_kind: FloatKind,
) -> CubeClDataTypeCapability {
    CubeClDataTypeCapability {
        data_type,
        type_present: kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
        runtime_type_registered: properties
            .type_usage(ElemType::Float(float_kind))
            .contains(TypeUsage::Buffer),
        library_accelerated: kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
        native_matrix_core_on_this_device: kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
    }
}

#[cfg(test)]
mod when_capabilities_are_queried_tests;
