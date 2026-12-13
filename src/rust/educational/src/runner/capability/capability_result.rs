//! Production construction of Rust capability evidence and its typed protocol result.

use kamerton_contracts::v1::{
    ArtifactReference, CacheHierarchy, CacheLevel, CapabilitiesResult, CapabilityContractError,
    CapabilityDeviceKey, CapabilityDeviceRow, CapabilityEvidenceReference,
    CapabilityEvidenceValues, CapabilityFactSlot, CapabilityPredicateReference,
    CapabilityPredicateRegistration, CapabilityPredicateRegistrationValues, CapabilityPredicateRow,
    CapabilityRegistry, CapabilityTopology, ENGINE_PROTOCOL_CONTRACT_ID, ExecutionConfiguration,
    OutputDeclaration, ProtocolJsonError, TargetIdentity, TrainingStateResidencyInventory,
};
use kamerton_cryptography::sha256_hex;

use crate::{
    engine::{EducationalCapabilitySnapshot, query_capabilities},
    kernels::EducationalExecutionProfile,
};

pub(in crate::runner) mod dtype;

const ROUTE: &str = "rust_educational.cpu_scalar.project_owned_scalar";
const NOT_EXPOSED: &str = "runtime_query_not_exposed";
#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_vendor = "unknown",
        target_os = "linux",
        target_env = "gnu"
    ),
    all(
        target_arch = "wasm32",
        target_vendor = "unknown",
        target_os = "unknown"
    )
)))]
compile_error!("Rust educational capability evidence has no registered target identity");
const TARGET_TRIPLE: &str = env!("KAMERTON_RUST_TARGET_TRIPLE");
const TOPOLOGY_FACTS: [&str; 7] = [
    "compute_unit_count",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
];

pub(in crate::runner) struct CapabilityProduct {
    pub(in crate::runner) snapshot: EducationalCapabilitySnapshot,
    pub(in crate::runner) evidence_bytes: Vec<u8>,
    pub(in crate::runner) evidence_reference: ArtifactReference,
    pub(in crate::runner) result: CapabilitiesResult,
}

pub(in crate::runner) fn declared_selftest_roster_sha256()
-> Result<Option<String>, super::super::operation_error::OperationFailure> {
    super::super::selftest::declared_selftest::build_owned_digest()
}

pub(in crate::runner) struct ProducerMetadata<'a> {
    pub(in crate::runner) argv: Box<[Box<str>]>,
    pub(in crate::runner) identity_sha256: &'a str,
    pub(in crate::runner) selftest_fixture_roster_sha256: &'a str,
}

#[derive(Clone, Copy)]
struct EvidenceContext<'a> {
    device: &'a CapabilityDeviceKey,
    artifact: &'a ArtifactReference,
    argv: &'a [Box<str>],
    producer_sha256: &'a str,
    registry: &'a CapabilityRegistry,
}

/// Builds the evidence and result; `resident` is the already executed resident-prediction probe.
pub(in crate::runner) fn construct(
    profile: EducationalExecutionProfile,
    execution: &ExecutionConfiguration,
    output: &OutputDeclaration,
    producer: ProducerMetadata<'_>,
    resident: TrainingStateResidencyInventory,
) -> Result<CapabilityProduct, CapabilityProductError> {
    let snapshot = query_capabilities(profile);
    let device = device_key(execution)?;
    let evidence =
        super::capability_evidence::serialize(&snapshot, &device, producer.identity_sha256)?;
    let evidence_bytes =
        kamerton_host_runner::resident_forward_evidence::attach(&evidence, &resident)
            .map_err(|_| CapabilityProductError)?;
    let evidence_reference = ArtifactReference::new(
        output.name().into(),
        output.contract_id().into(),
        output.media_type().into(),
        output.path().into(),
        evidence_bytes.len().to_string().into_boxed_str(),
        sha256_hex(&evidence_bytes).into_boxed_str(),
    );
    let registry = registry()?;
    let result = compose_result(&snapshot, device, &evidence_reference, producer, &registry)?
        .with_resident_forward_sequence(resident)?;
    Ok(CapabilityProduct {
        snapshot,
        evidence_bytes,
        evidence_reference,
        result,
    })
}

pub(in crate::runner) fn compose_result(
    snapshot: &EducationalCapabilitySnapshot,
    device: CapabilityDeviceKey,
    artifact: &ArtifactReference,
    producer: ProducerMetadata<'_>,
    registry: &CapabilityRegistry,
) -> Result<CapabilitiesResult, CapabilityProductError> {
    let context = EvidenceContext {
        device: &device,
        artifact,
        argv: &producer.argv,
        producer_sha256: producer.identity_sha256,
        registry,
    };
    let dtype_rows = dtype::rows(snapshot)?;
    let topology = topology(context)?;
    let device_row = CapabilityDeviceRow::new(device.clone(), topology, dtype_rows, Vec::new());
    let mut predicates = Vec::with_capacity(registry.registrations().len());
    for registration in registry.registrations() {
        let value = predicate_value(snapshot, registration);
        if value.proven_value().is_none() {
            predicates.push(CapabilityPredicateRow::not_claimed(
                device.clone(),
                registration.predicate_id(),
                dtype::MISSING_PROOF,
                registry,
            )?);
            continue;
        }
        let evidence = predicate_evidence(context, registration, snapshot)?;
        predicates.push(CapabilityPredicateRow::new(
            device.clone(),
            registration.predicate_id(),
            value,
            evidence,
            registry,
        )?);
    }
    CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        producer.selftest_fixture_roster_sha256,
        vec![device_row],
        predicates,
        super::training_state_residency::declared()?,
        registry,
    )
    .map_err(Into::into)
}

pub(in crate::runner) fn registry() -> Result<CapabilityRegistry, CapabilityContractError> {
    let mut registrations = vec![
        provider_registration(
            "execution_environment_strict_scalar_semantics",
            "runtime_query",
            "strict_scalar_semantics_not_supported",
        )?,
        provider_registration(
            "software_managed_shared_memory_route_present",
            "compile_target",
            "software_managed_shared_memory_route_not_supported",
        )?,
        provider_registration(
            "vector_instruction_route_present",
            "compile_target",
            "vector_instruction_route_not_supported",
        )?,
    ];
    for dtype in ["bf16", "fp32"] {
        registrations.push(dtype_registration(
            dtype,
            "type_present",
            "dtype_not_present",
        )?);
        registrations.push(dtype_registration(
            dtype,
            "library_accelerated",
            "library_acceleration_not_supported",
        )?);
        registrations.push(dtype_registration(
            dtype,
            "native_matrix_core_on_this_device",
            "native_matrix_core_not_supported_on_this_device",
        )?);
    }
    CapabilityRegistry::new(registrations)
}

fn provider_registration(
    kind: &str,
    classification: &str,
    reason: &str,
) -> Result<CapabilityPredicateRegistration, CapabilityContractError> {
    registration(None, kind, classification, reason)
}

fn dtype_registration(
    dtype: &str,
    kind: &str,
    reason: &str,
) -> Result<CapabilityPredicateRegistration, CapabilityContractError> {
    registration(Some(dtype), kind, "runtime_query", reason)
}

fn registration(
    dtype: Option<&str>,
    kind: &str,
    classification: &str,
    reason: &str,
) -> Result<CapabilityPredicateRegistration, CapabilityContractError> {
    let dtype_segment = dtype.map_or_else(String::new, |value| format!(".{value}"));
    CapabilityPredicateRegistration::new(CapabilityPredicateRegistrationValues {
        provider_route_id: ROUTE.into(),
        dtype: dtype.map(Into::into),
        predicate_kind: kind.into(),
        predicate_id: format!("{ROUTE}{dtype_segment}.{kind}").into_boxed_str(),
        evaluation_classification: classification.into(),
        unsupported_reason_code: reason.into(),
    })
}

fn predicate_value(
    snapshot: &EducationalCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> kamerton_contracts::v1::CapabilityAnswer {
    if let Some(dtype) = registration.dtype() {
        return dtype::answer(snapshot, dtype, registration.predicate_kind());
    }
    provider_predicate_value(snapshot, registration.predicate_kind()).into()
}

fn provider_predicate_value(snapshot: &EducationalCapabilitySnapshot, kind: &str) -> bool {
    match kind {
        "execution_environment_strict_scalar_semantics" => {
            snapshot.strict_scalar_semantics_supported()
        }
        "vector_instruction_route_present" => snapshot.vector_instruction_route_present(),
        _ => snapshot.software_managed_shared_memory_route_present(),
    }
}

fn device_key(
    execution: &ExecutionConfiguration,
) -> Result<CapabilityDeviceKey, CapabilityContractError> {
    CapabilityDeviceKey::new(
        execution.engine_id(),
        execution.backend_id(),
        execution.provider_id(),
        execution.device_id(),
        TargetIdentity::new("rust_target_triple", TARGET_TRIPLE)?,
    )
}

fn predicate_evidence(
    context: EvidenceContext<'_>,
    registration: &CapabilityPredicateRegistration,
    snapshot: &EducationalCapabilitySnapshot,
) -> Result<CapabilityEvidenceReference, CapabilityProductError> {
    let values = evidence_values(context, evidence_pointer(registration));
    if registration.evaluation_classification() == "compile_target" {
        return CapabilityEvidenceReference::compile_target(
            values,
            context.device.target_identity().clone(),
            CapabilityPredicateReference::new(
                registration.predicate_id(),
                predicate_value(snapshot, registration)
                    .proven_value()
                    .ok_or(CapabilityProductError)?,
                context.registry,
            )?,
        )
        .map_err(Into::into);
    }
    let query_id =
        if registration.predicate_kind() == "execution_environment_strict_scalar_semantics" {
            super::capability_strict_scalar::identity(snapshot, registration)?
        } else {
            format!(
                "rust_educational.runtime_query.{}",
                registration.predicate_id()
            )
        };
    CapabilityEvidenceReference::runtime_query(values, query_id, context.device.clone())
        .map_err(Into::into)
}

fn evidence_pointer(registration: &CapabilityPredicateRegistration) -> Box<str> {
    if registration.predicate_kind() == "execution_environment_strict_scalar_semantics" {
        return "/predicate_value".into();
    }
    if let Some(dtype) = registration.dtype() {
        let index = match dtype {
            "bf16" => 0,
            _ => 1,
        };
        return format!(
            "/dtype_predicates/{index}/{}",
            registration.predicate_kind()
        )
        .into_boxed_str();
    }
    let index = usize::from(registration.predicate_kind() == "vector_instruction_route_present");
    format!("/provider_predicates/{index}/predicate_value").into_boxed_str()
}

fn topology(context: EvidenceContext<'_>) -> Result<CapabilityTopology, CapabilityContractError> {
    let vector = false_predicate("vector_instruction_route_present", context.registry)?;
    let shared = false_predicate(
        "software_managed_shared_memory_route_present",
        context.registry,
    )?;
    CapabilityTopology::new(
        not_exposed(context, 0)?,
        CapabilityFactSlot::not_applicable(
            "vector_instruction_route_not_supported",
            vector,
            context.registry,
        )?,
        CacheHierarchy::new(
            CacheLevel::new(not_exposed(context, 1)?, not_exposed(context, 2)?)?,
            CacheLevel::new(not_exposed(context, 3)?, not_exposed(context, 4)?)?,
            CacheLevel::new(not_exposed(context, 5)?, not_exposed(context, 6)?)?,
        ),
        CapabilityFactSlot::not_applicable(
            "software_managed_shared_memory_route_not_supported",
            shared,
            context.registry,
        )?,
    )
}

fn not_exposed<T>(
    context: EvidenceContext<'_>,
    index: usize,
) -> Result<CapabilityFactSlot<T>, CapabilityContractError> {
    CapabilityFactSlot::not_exposed_topology(
        NOT_EXPOSED,
        evidence_values(
            context,
            format!("/topology_queries/{index}/query_result").into_boxed_str(),
        ),
        "rust_educational",
        TOPOLOGY_FACTS[index],
        context.device.clone(),
    )
}

fn false_predicate(
    kind: &str,
    registry: &CapabilityRegistry,
) -> Result<CapabilityPredicateReference, CapabilityContractError> {
    CapabilityPredicateReference::new(format!("{ROUTE}.{kind}"), false, registry)
}

fn evidence_values(context: EvidenceContext<'_>, pointer: Box<str>) -> CapabilityEvidenceValues {
    CapabilityEvidenceValues {
        evidence_path: context.artifact.path().into(),
        evidence_media_type: context.artifact.media_type().into(),
        evidence_byte_count: context.artifact.byte_count().into(),
        evidence_sha256: context.artifact.sha256().into(),
        evidence_json_pointer: pointer,
        producer_argv: context.argv.into(),
        producer_identity_sha256: context.producer_sha256.into(),
    }
}

#[derive(Debug)]
pub(in crate::runner) struct CapabilityProductError;

impl From<CapabilityContractError> for CapabilityProductError {
    fn from(_: CapabilityContractError) -> Self {
        Self
    }
}

impl From<ProtocolJsonError> for CapabilityProductError {
    fn from(_: ProtocolJsonError) -> Self {
        Self
    }
}
