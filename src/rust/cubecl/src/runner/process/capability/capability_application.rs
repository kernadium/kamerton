//! The executable `capabilities` verb: one executed query of the requested route's device.
//!
//! The query runs rust_cubecl's witnesses on the device the request resolves to. A device whose target
//! identity is not observed refuses under the registered target-identity predicate (exit 5);
//! otherwise the evidence is retained create-once before the success report that cites it.

use std::io::Cursor;

use kamerton_contracts::v1::{
    ArtifactReference, CapabilitiesResult, CapabilityDeviceKey, EngineRequest, SUCCESS_EXIT_CODE,
    TargetIdentity,
};
use kamerton_cryptography::sha256_hex;

use crate::engine::{CubeClCapabilitySnapshot, CubeClRuntimeRoute};
use crate::query_capabilities;

use super::capability_refusal::{self, CapabilityDenial};
use super::capability_registry::{self, TARGET_IDENTITY};
use super::capability_result::{self, CapabilityProducer};
use super::{
    ArtifactPublicationPlan, ArtifactPublicationSource, artifact_authentication,
    capability_evidence, capability_verification, outcome_report, publish_artifacts,
    snapshot_producer,
};
use kamerton_runner_support::{ProcessFailure, RunnerInvocation};

/// Executes one admitted capabilities request and publishes its evidence and report.
pub(super) fn execute(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    route: CubeClRuntimeRoute,
) -> Result<i32, ProcessFailure> {
    let snapshot = match observe(route) {
        Ok(snapshot) => snapshot,
        Err(denial) => return capability_refusal::publish(request, request_sha256, plan, denial),
    };
    let resident = match super::resident_observation::observe() {
        Ok(resident) => resident,
        Err(failure) => {
            return super::verb_publication::publish_failure(
                request,
                request_sha256,
                plan,
                super::DispatchRoute::Capabilities,
                failure,
            );
        }
    };
    let producer_sha256 =
        artifact_authentication::producer_identity().map_err(|_| ProcessFailure::IoOrFormat)?;
    let argv = invocation
        .producer_argv(snapshot_producer::EXECUTABLE)
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    let producer = CapabilityProducer {
        argv: &argv,
        sha256: &producer_sha256,
    };
    let (evidence, reference, result) =
        construct(&snapshot, request, producer, resident).ok_or(ProcessFailure::IoOrFormat)?;
    let report = kamerton_runner_support::success_report(
        request,
        request_sha256,
        vec![reference].into_boxed_slice(),
        Some(result),
        outcome_report::empty_provenance(),
    );
    let mut bytes = Cursor::new(evidence);
    let _receipt = publish_artifacts(
        plan,
        &report,
        vec![ArtifactPublicationSource::new(
            "capability_evidence",
            &mut bytes,
        )],
    )
    .map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(SUCCESS_EXIT_CODE)
}

/// Returns the executed snapshot, or the denial of a device whose target is not observed.
pub(super) fn observe(
    route: CubeClRuntimeRoute,
) -> Result<CubeClCapabilitySnapshot, CapabilityDenial> {
    let observed = super::runtime_adapter::open_device_for_capability(route)
        .and_then(|device| query_capabilities(&device));
    let unobserved = |detail: String| {
        CapabilityDenial::new(
            route,
            None,
            TARGET_IDENTITY,
            format!("the requested target device was not observed: {detail}"),
        )
    };
    match observed {
        Ok(snapshot) if snapshot.target_observation().is_some() => Ok(snapshot),
        Ok(_) => Err(unobserved(
            "the runtime reported no target identity".to_owned(),
        )),
        Err(error) => Err(unobserved(error.to_string())),
    }
}

fn construct(
    snapshot: &CubeClCapabilitySnapshot,
    request: &EngineRequest,
    producer: CapabilityProducer<'_>,
    resident: kamerton_contracts::v1::TrainingStateResidencyInventory,
) -> Option<(Vec<u8>, ArtifactReference, CapabilitiesResult)> {
    let execution = request.requested_execution();
    let route = snapshot.route();
    let device = CapabilityDeviceKey::new(
        execution.engine_id(),
        execution.backend_id(),
        execution.provider_id(),
        execution.device_id(),
        TargetIdentity::new(
            capability_registry::target_scheme(route),
            snapshot.target_observation()?,
        )
        .ok()?,
    )
    .ok()?;
    let evidence = capability_evidence::serialize(snapshot, &device, producer.sha256).ok()?;
    let evidence =
        kamerton_host_runner::resident_forward_evidence::attach(&evidence, &resident).ok()?;
    let output = request.expected_outputs().first()?;
    let reference = ArtifactReference::new(
        output.name().into(),
        output.contract_id().into(),
        output.media_type().into(),
        output.path().into(),
        evidence.len().to_string().into_boxed_str(),
        sha256_hex(&evidence).into_boxed_str(),
    );
    let registry = capability_registry::registry().ok()?;
    let result = capability_result::compose(
        snapshot,
        device,
        &reference,
        producer,
        &registry,
        &super::declared_selftest::digest().ok()?,
    )
    .ok()?
    .with_resident_forward_sequence(resident)
    .ok()?;
    capability_verification::verify(&evidence, &reference, &result, producer, snapshot)
        .then_some((evidence, reference, result))
}
