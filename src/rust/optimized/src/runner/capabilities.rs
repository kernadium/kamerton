//! Actual source-selected rust_optimized properties; absent hardware queries stay evidenced NotExposed.
//!
//! Portable projections use ascending-K lanes selected at runtime, with automatic
//! inline/owned-pool scheduling. Authenticated cache
//! metadata carries and verifies the actual selection; no-cache EngineReport has
//! no route field in the existing closed producer-report contract.

mod evidence;
mod provider;
mod resident_observation;
#[cfg(test)]
use evidence::capture;
use evidence::{CapabilityCaptureInputs, predicate_rows};
#[cfg(test)]
mod when_capability_observations_are_bound_tests;
use provider::{PORTABLE_LANES_POINTER, PORTABLE_QUERY, Provider, STRICT, VECTOR};

use super::publication::{Product, provenance};
use kamerton_contracts::v1::{
    ArtifactReference, CacheHierarchy, CacheLevel, CapabilitiesResult, CapabilityContractError,
    CapabilityDeviceKey, CapabilityDeviceRow, CapabilityEvidenceReference,
    CapabilityEvidenceValues, CapabilityFactSlot, CapabilityPredicateReference, CapabilityRegistry,
    CapabilityTopology, DtypeCapabilityRow, ENGINE_PROTOCOL_CONTRACT_ID, EngineReport,
    EngineReportValues, EngineRequest, TargetIdentity, TrainingStateResidencyInventory,
    TrainingStateResidencyRow, TrainingStateResidencyStatus,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::operation_error::OperationFailure;
use kamerton_host_runner::selftest::fixtures::FixtureInventory;
use kamerton_runner_support::RunnerInvocation;

const TOPOLOGY: [&str; 7] = [
    "compute_unit_count",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
];

pub(super) fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
) -> Result<Product, OperationFailure> {
    let observed = resident_observation::observe()?;
    prepare_typed(invocation, request, digest, observed)
}

fn prepare_typed(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    observed: TrainingStateResidencyInventory,
) -> Result<Product, OperationFailure> {
    let provider = Provider::observe();
    let workers = super::state::resolved_worker_count()?;
    let registry = provider.registry().map_err(OperationFailure::failed)?;
    let assessment =
        kamerton_determinism::StrictNormalMath::assess().map_err(OperationFailure::failed)?;
    let execution = request.requested_execution();
    let device = device_key(execution)?;
    let binary = kamerton_runner_support::producer_identity()
        .map_err(|_| OperationFailure::io("binary identity failed"))?;
    let argv = invocation
        .producer_argv("kamerton-engine-rust_optimized")
        .map_err(|_| OperationFailure::io("producer argv invalid"))?;
    let evidence = evidence::capture_resident(
        &CapabilityCaptureInputs {
            registry: &registry,
            assessment: &assessment,
            device: &device,
            execution,
            binary: &binary,
            provider,
            workers,
        },
        &observed,
    )?;
    let artifact = evidence_artifact(&request.expected_outputs()[0], &evidence);
    let context = EvidenceContext {
        artifact: &artifact,
        argv: &argv,
        binary: &binary,
        device: &device,
        provider,
        workers,
    };
    let rows =
        predicate_rows(&registry, &assessment, &context).map_err(OperationFailure::failed)?;
    let device_row = device_row(&context, &registry).map_err(OperationFailure::failed)?;
    let routes = crate::engine::offered_executions()
        .map_err(OperationFailure::failed)?
        .map(|execution| execution.to_protocol_execution());
    let residency = training_inventory(&routes).map_err(OperationFailure::failed)?;
    let inventory =
        FixtureInventory::load("rust_optimized", &routes).map_err(OperationFailure::failed)?;
    let result = CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        sha256_hex(inventory.roster()),
        vec![device_row],
        rows,
        residency,
        &registry,
    )
    .and_then(|result| result.with_resident_forward_sequence(observed))
    .map_err(OperationFailure::failed)?;
    result
        .require_resident_forward_observation(
            &kamerton_contracts::v1::parse_json(&evidence).map_err(OperationFailure::failed)?,
        )
        .map_err(OperationFailure::failed)?;
    let report = report(request, digest, artifact, result);
    Ok(Product::Inline {
        members: vec![("capability_evidence", evidence)],
        report: Box::new(report),
    })
}

fn device_key(
    execution: &kamerton_contracts::v1::ExecutionConfiguration,
) -> Result<CapabilityDeviceKey, OperationFailure> {
    CapabilityDeviceKey::new(
        execution.engine_id(),
        execution.backend_id(),
        execution.provider_id(),
        execution.device_id(),
        TargetIdentity::new("rust_target_triple", env!("KAMERTON_RUST_TARGET_TRIPLE"))
            .map_err(OperationFailure::failed)?,
    )
    .map_err(OperationFailure::failed)
}

fn evidence_artifact(
    output: &kamerton_contracts::v1::OutputDeclaration,
    evidence: &[u8],
) -> ArtifactReference {
    ArtifactReference::new(
        output.name().into(),
        output.contract_id().into(),
        output.media_type().into(),
        output.path().into(),
        evidence.len().to_string().into(),
        sha256_hex(evidence).into(),
    )
}

fn training_inventory(
    routes: &[kamerton_contracts::v1::ExecutionConfiguration],
) -> Result<TrainingStateResidencyInventory, String> {
    TrainingStateResidencyInventory::new(
        routes,
        routes
            .iter()
            .cloned()
            .map(|route| {
                TrainingStateResidencyRow::new(route, TrainingStateResidencyStatus::Implemented)
            })
            .collect(),
    )
    .map_err(|error| error.to_string())
}

fn device_row(
    context: &EvidenceContext<'_>,
    registry: &CapabilityRegistry,
) -> Result<CapabilityDeviceRow, String> {
    let dtype_rows = ["bf16", "fp32"]
        .into_iter()
        .map(|dtype| {
            DtypeCapabilityRow::new(
                dtype,
                true,
                kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
                kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
            )
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    // No native-matrix non-use receipt exists to qualify a vector tile-shape assertion.
    let instructions = Vec::new();
    Ok(CapabilityDeviceRow::new(
        context.device.clone(),
        topology(context, registry).map_err(|error| error.to_string())?,
        dtype_rows,
        instructions,
    ))
}

pub(super) fn initialization_refusal(
    request: &EngineRequest,
    digest: &str,
    message: &str,
) -> Result<Product, OperationFailure> {
    refusal(
        request,
        digest,
        message,
        STRICT,
        "strict_scalar_semantics_not_supported",
    )
}

fn refusal(
    request: &EngineRequest,
    digest: &str,
    message: &str,
    kind: &str,
    reason: &str,
) -> Result<Product, OperationFailure> {
    let provider = Provider::observe();
    let registry = provider.registry().map_err(OperationFailure::io)?;
    let refusal = kamerton_contracts::v1::CapabilityRefusal::new(
        reason,
        message,
        provider.predicate_id(None, kind),
        false,
        &registry,
    )
    .map_err(OperationFailure::io)?;
    Ok(Product::Inline {
        members: Vec::new(),
        report: Box::new(EngineReport::new(EngineReportValues {
            contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
            request_id: request.request_id().into(),
            request_sha256: digest.into(),
            verb: request.verb().into(),
            status: kamerton_contracts::v1::CAPABILITY_REFUSED_STATUS.into(),
            exit_code: kamerton_contracts::v1::CAPABILITY_REFUSED_EXIT_CODE,
            requested_execution: request.requested_execution().clone(),
            resolved_execution: request.requested_execution().clone(),
            inputs: request.inputs().into(),
            outputs: Box::new([]),
            refusal: Some(refusal),
            error: None,
            capabilities: None,
            provenance: provenance(),
        })),
    })
}

struct EvidenceContext<'a> {
    artifact: &'a ArtifactReference,
    argv: &'a [Box<str>],
    binary: &'a str,
    device: &'a CapabilityDeviceKey,
    provider: Provider,
    workers: usize,
}

impl EvidenceContext<'_> {
    fn values(&self, pointer: &str) -> CapabilityEvidenceValues {
        CapabilityEvidenceValues::from_artifact(self.artifact, self.argv, self.binary, pointer)
    }

    fn not_exposed<T>(
        &self,
        index: usize,
    ) -> Result<CapabilityFactSlot<T>, CapabilityContractError> {
        CapabilityFactSlot::not_exposed_topology(
            "runtime_query_not_exposed",
            self.values(&format!("/topology_queries/{index}/query_result")),
            "rust_optimized",
            TOPOLOGY[index],
            self.device.clone(),
        )
    }
}

fn topology(
    context: &EvidenceContext<'_>,
    registry: &CapabilityRegistry,
) -> Result<CapabilityTopology, CapabilityContractError> {
    let absent = |kind, reason| {
        CapabilityFactSlot::not_applicable(
            reason,
            CapabilityPredicateReference::new(
                context.provider.predicate_id(None, kind),
                false,
                registry,
            )?,
            registry,
        )
    };
    CapabilityTopology::new(
        context.not_exposed(0)?,
        if context.provider.vector_route_present() {
            // Portable lanes are a runtime selection, so the width cites that executed query.
            CapabilityFactSlot::reported(
                context.provider.portable_lanes.to_string().into(),
                CapabilityEvidenceReference::runtime_query(
                    context.values(PORTABLE_LANES_POINTER),
                    PORTABLE_QUERY,
                    context.device.clone(),
                )?,
            )
        } else {
            absent(VECTOR, "vector_instruction_route_not_supported")?
        },
        CacheHierarchy::new(
            CacheLevel::new(context.not_exposed(1)?, context.not_exposed(2)?)?,
            CacheLevel::new(context.not_exposed(3)?, context.not_exposed(4)?)?,
            CacheLevel::new(context.not_exposed(5)?, context.not_exposed(6)?)?,
        ),
        absent(
            "software_managed_shared_memory_route_present",
            "software_managed_shared_memory_route_not_supported",
        )?,
    )
}

fn runtime_identity(workers: usize) -> String {
    format!(
        "{}|{}|workers={workers}",
        env!("KAMERTON_RUST_COMPILER_VERSION"),
        env!("KAMERTON_RUST_TARGET_TRIPLE")
    )
}

fn report(
    request: &EngineRequest,
    digest: &str,
    artifact: ArtifactReference,
    result: CapabilitiesResult,
) -> EngineReport {
    kamerton_runner_support::success_report(
        request,
        digest,
        vec![artifact].into_boxed_slice(),
        Some(result),
        provenance(),
    )
}
