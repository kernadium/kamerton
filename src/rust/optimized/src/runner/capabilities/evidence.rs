//! Retained capability observations and their exact report evidence pointers.

use super::{EvidenceContext, PORTABLE_QUERY, Provider, TOPOLOGY, runtime_identity};
use kamerton_contracts::v1::{
    CapabilityDeviceKey, CapabilityEvidenceReference, CapabilityPredicateReference,
    CapabilityPredicateRow, CapabilityRegistry, ProtocolJsonValue, canonicalize_protocol_json,
    snapshot_json::{array, object, string},
};
use kamerton_host_runner::operation_error::OperationFailure;

pub(super) struct CapabilityCaptureInputs<'a> {
    pub(super) registry: &'a CapabilityRegistry,
    pub(super) assessment: &'a kamerton_determinism::StrictScalarAssessment,
    pub(super) device: &'a CapabilityDeviceKey,
    pub(super) execution: &'a kamerton_contracts::v1::ExecutionConfiguration,
    pub(super) binary: &'a str,
    pub(super) provider: Provider,
    pub(super) workers: usize,
}

pub(super) fn capture_resident(
    inputs: &CapabilityCaptureInputs<'_>,
    observed: &kamerton_contracts::v1::TrainingStateResidencyInventory,
) -> Result<Vec<u8>, OperationFailure> {
    let evidence = capture(inputs).map_err(OperationFailure::failed)?;
    attach_resident(&evidence, observed)
}

fn attach_resident(
    evidence: &[u8],
    observed: &kamerton_contracts::v1::TrainingStateResidencyInventory,
) -> Result<Vec<u8>, OperationFailure> {
    kamerton_host_runner::resident_forward_evidence::attach(evidence, observed)
}

#[cfg(test)]
#[rstest::rstest]
#[case::malformed(b"not-json")]
#[case::wrong_kind(b"[]")]
#[case::duplicate(br#"{"resident_forward_sequence":[]}"#)]
fn should_preserve_internal_failure_when_actual_resident_evidence_attachment_refuses(
    #[case] evidence: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: internally produced malformed evidence and an explicitly empty route denominator.
    let observed = kamerton_contracts::v1::TrainingStateResidencyInventory::new(&[], vec![])?;
    // When: the production attachment boundary executes its real guards, not an injected factory.
    let result = attach_resident(evidence, &observed);
    // Then: an engine contract defect remains failed/exit1, never caller I/O/exit4.
    assert!(matches!(
        result,
        Err(OperationFailure {
            class: kamerton_host_runner::operation_error::OperationFailureClass::Failed,
            ..
        })
    ));
    Ok(())
}

pub(super) fn capture(inputs: &CapabilityCaptureInputs<'_>) -> Result<Vec<u8>, String> {
    let CapabilityCaptureInputs {
        registry,
        assessment,
        device,
        execution,
        binary,
        provider,
        workers,
    } = *inputs;
    let predicates = predicate_observations(registry, assessment, provider, workers)?;
    let fields = vec![
        (
            "schema",
            string("kamerton.rust_optimized_capability_evidence/v1"),
        ),
        ("producer_identity_sha256", string(binary)),
        (
            "device_key",
            object(vec![
                ("engine_id", string(execution.engine_id())),
                ("backend_id", string(execution.backend_id())),
                ("provider_id", string(execution.provider_id())),
                ("device_id", string(execution.device_id())),
                (
                    "target_identity",
                    object(vec![
                        ("scheme", string(device.target_identity().scheme())),
                        ("value", string(device.target_identity().value())),
                    ]),
                ),
            ]),
        ),
        ("predicates", array(predicates)),
        (
            "topology_queries",
            array(TOPOLOGY.iter().map(|fact| {
                object(vec![
                    ("fact_id", string(fact)),
                    ("query_result", string("not_exposed")),
                    ("reason_code", string("runtime_query_not_exposed")),
                ])
            })),
        ),
        // The executed dispatch's lane and physical-core worker counts.
        (
            "portable_runtime_query",
            object(vec![
                (
                    "selected_f32_lanes",
                    string(provider.portable_lanes.to_string()),
                ),
                ("worker_count", string(workers.to_string())),
            ]),
        ),
    ];
    canonicalize_protocol_json(&object(fields)).map_err(|error| error.to_string())
}

pub(super) fn predicate_rows(
    registry: &CapabilityRegistry,
    assessment: &kamerton_determinism::StrictScalarAssessment,
    context: &EvidenceContext<'_>,
) -> Result<Vec<CapabilityPredicateRow>, String> {
    let mut rows = Vec::new();
    for (index, registration) in registry.registrations().iter().enumerate() {
        let answer = context.provider.answer(registration, assessment);
        let Some(value) = answer.proven_value() else {
            rows.push(
                CapabilityPredicateRow::not_claimed(
                    context.device.clone(),
                    registration.predicate_id(),
                    Provider::MISSING_PROOF,
                    registry,
                )
                .map_err(|error| error.to_string())?,
            );
            continue;
        };
        let predicate =
            CapabilityPredicateReference::new(registration.predicate_id(), value, registry)
                .map_err(|error| error.to_string())?;
        let values = context.values(&format!("/predicates/{index}/predicate_value"));
        let evidence = if registration.predicate_kind()
            == kamerton_host_runner::strict_scalar_assessment::KIND
        {
            let identity = kamerton_host_runner::strict_scalar_assessment::identity(
                assessment,
                &runtime_identity(context.workers),
                registration,
            )
            .map_err(|_| "strict assessment identity failed")?;
            CapabilityEvidenceReference::runtime_query(values, identity, context.device.clone())
        } else if Provider::is_runtime_query(registration.predicate_kind()) {
            CapabilityEvidenceReference::runtime_query(
                values,
                PORTABLE_QUERY,
                context.device.clone(),
            )
        } else {
            CapabilityEvidenceReference::compile_target(
                values,
                context.device.target_identity().clone(),
                predicate,
            )
        }
        .map_err(|error| error.to_string())?;
        rows.push(
            CapabilityPredicateRow::new(
                context.device.clone(),
                registration.predicate_id(),
                value,
                evidence,
                registry,
            )
            .map_err(|error| error.to_string())?,
        );
    }
    Ok(rows)
}

fn predicate_observations(
    registry: &CapabilityRegistry,
    assessment: &kamerton_determinism::StrictScalarAssessment,
    provider: Provider,
    workers: usize,
) -> Result<Vec<ProtocolJsonValue>, String> {
    registry
        .registrations()
        .iter()
        .map(|registration| {
            let mut fields = vec![
                ("predicate_id", string(registration.predicate_id())),
                (
                    "predicate_value",
                    provider.answer(registration, assessment).to_protocol_json(),
                ),
            ];
            if registration.predicate_kind() == kamerton_host_runner::strict_scalar_assessment::KIND
            {
                fields.extend(
                    kamerton_host_runner::strict_scalar_assessment::fields(
                        assessment,
                        &runtime_identity(workers),
                        registration,
                    )
                    .map_err(|_| "strict assessment framing failed")?,
                );
            }
            Ok(object(fields))
        })
        .collect()
}
