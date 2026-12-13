//! Real CPU detections through the actual artifact publisher, not a fabricated exit tuple.

use super::super::*;
use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::{
    EngineRequest, EngineRequestValues, ProtocolJsonValue as Json, parse_json,
    snapshot_json::{field, string},
};
use std::error::Error;

mod graph;
mod publication;
mod reset;
use publication::publish_detected;

#[rstest::rstest]
#[case::nan(f32::NAN)]
#[case::infinity(f32::INFINITY)]
fn should_publish_exit_three_when_actual_initialization_or_readback_guard_refuses(
    #[case] fault: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: real pre-upload initialization validator and actual checkpoint payload encoder.
    let initialization = crate::engine::detected_initialization_failure(fault)?;
    let export = crate::runner::comparison_export::detected_export_failure(fault)?;
    // When: their detected causes enter the ordinary publisher (not a fabricated code tuple).
    publish_detected("init", super::execution_failure(initialization))?;
    publish_detected("apply-optimizer", super::execution_failure(export))?;
    // Then: both mandatory guards refuse before any values can be uploaded/published.
    Ok(())
}

#[rstest::rstest]
#[case::train_nan("train", f32::NAN)]
#[case::train_inf("train", f32::INFINITY)]
#[case::step_nan("train-step", f32::NAN)]
#[case::step_inf("train-step", f32::INFINITY)]
#[case::apply_nan("apply-optimizer", f32::NAN)]
#[case::apply_inf("apply-optimizer", f32::INFINITY)]
fn should_publish_exit_three_without_artifacts_when_actual_resident_step_refuses(
    #[case] verb: &str,
    #[case] fault: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: actual complete CPU optimizer inputs and a late detected NaN/Inf.
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        // When: all candidate masks and unchanged live owners have already been verified.
        let error = crate::backend_adapter::detected_step_failure(fault, false, variant)?;
        // Then: the real cause survives publication as NON_FINITE+3, never IO+4.
        publish_detected(verb, super::execution_failure(error))?;
    }
    Ok(())
}

#[test]
fn should_preserve_typed_exit_three_when_private_selftest_wraps_actual_detection()
-> Result<(), Box<dyn Error>> {
    // Given: the actual resident optimizer guard, not an invented nonfinite string.
    let cause = crate::backend_adapter::detected_step_failure(
        f32::INFINITY,
        false,
        OptimizerVariant::AdamW32,
    )?;
    // When: the same private graph/optimizer execution wrapper used by native selftest retains it.
    let failure = selftest_execution::SelftestExecutionError::typed(cause).failure();
    // Then: the existing selftest publication boundary reports the authentic numeric taxonomy.
    publish_detected("selftest", failure)
}

#[rstest::rstest]
#[case::nan(f32::NAN)]
#[case::infinity(f32::INFINITY)]
fn should_publish_exit_three_when_existing_diagnostic_series_detects_nonfinite(
    #[case] fault: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: actual shared diagnostic series validation, retaining its nonfinite cause.
    let cause =
        crate::runner::diagnostic_snapshot::BurnDiagnosticCaptureError::detected_numeric_failure(
            fault,
        )?;
    // When: private native selftest preserves this real source chain.
    let failure = selftest_execution::SelftestExecutionError::typed(cause).failure();
    // Then: the existing publisher reports non_finite, not an untyped exit1.
    publish_detected("selftest", failure)
}

fn make_plan(
    fixture: &when_ordinary_boundary_is_admitted_tests::Fixture,
    digest: &str,
    req: &EngineRequest,
) -> Result<kamerton_runner_support::ArtifactPublicationPlan, Box<dyn Error>> {
    kamerton_runner_support::ArtifactPublicationPlan::resolve(
        fixture.0.join("request.json"),
        fixture.0.join("out/report.json"),
        digest,
        req,
    )
    .map_err(|error| format!("{error:?}").into())
}

#[test]
fn should_publish_prepared_phase_panic_and_classified_state_failures() -> Result<(), Box<dyn Error>>
{
    use crate::process::outcome::{PreparedPhaseOutcome, prepared_phase, state_failure};
    use kamerton_contracts::v1::{
        CAPABILITY_REFUSED_STATUS, FAILED_STATUS, IO_OR_FORMAT_ERROR_STATUS,
        USAGE_OR_CONFIGURATION_ERROR_STATUS,
    };
    // Given: a caught phase panic and classified state failures with admitted source provenance.
    let digest = "a".repeat(64);
    let source = "d".repeat(64);
    let panic_fixture = when_ordinary_boundary_is_admitted_tests::Fixture::new()?;
    let train_req = publication::request("train-step")?;
    let panic_plan = make_plan(&panic_fixture, &digest, &train_req)?;
    let panic_err: std::thread::Result<Result<PublishedPhase, parameter_authority::Failure>> =
        Err(Box::new("planted phase panic"));
    // When: prepared_phase publishes the caught panic with source provenance.
    let code = prepared_phase(
        &train_req,
        &digest,
        &panic_plan,
        PreparedPhaseOutcome {
            prepared: panic_err,
            panic_message: "Burn test phase panicked",
            parameter_source: Some(&source),
        },
    )
    .map_err(|exit| format!("unexpected io {exit}"))?;
    // Then: exit 1 report carries FAILED_STATUS and source provenance; state_failure maps 5/2/4/1.
    assert_eq!(code, 1);
    let report = parse_json(&std::fs::read(panic_fixture.0.join("out/report.json"))?)?;
    assert_eq!(field(&report, "status"), Some(string(FAILED_STATUS)));
    let prov = field(&report, "provenance").ok_or("provenance absent")?;
    assert_eq!(
        field(&prov, "source_state_configuration_sha256"),
        Some(string(&source))
    );
    for (exit_code, message, expected_status) in [
        (
            5_u8,
            ordinary_capability::TARGET_ABSENT,
            CAPABILITY_REFUSED_STATUS,
        ),
        (
            2_u8,
            "classified usage",
            USAGE_OR_CONFIGURATION_ERROR_STATUS,
        ),
        (4_u8, "classified format", IO_OR_FORMAT_ERROR_STATUS),
        (1_u8, "classified failure", FAILED_STATUS),
    ] {
        let fix = when_ordinary_boundary_is_admitted_tests::Fixture::new()?;
        let plan = make_plan(&fix, &digest, &train_req)?;
        let observed = state_failure(
            &train_req,
            &digest,
            &plan,
            exit_code,
            message,
            Some(&source),
        )
        .map_err(|exit| format!("unexpected io {exit}"))?;
        assert_eq!(observed, exit_code);
        let rep = parse_json(&std::fs::read(fix.0.join("out/report.json"))?)?;
        assert_eq!(field(&rep, "status"), Some(string(expected_status)));
    }
    Ok(())
}

#[test]
fn should_publish_capability_unimplemented_and_mismatched_product_outcomes()
-> Result<(), Box<dyn Error>> {
    use crate::process::outcome::{capability_refusal, failure, success_with_provenance};
    use kamerton_contracts::v1::CapabilityRefusal;
    // Given: capability refusal, unimplemented failure, and mismatched product lists for forward.
    let digest = "a".repeat(64);
    let fwd_req = publication::request("forward")?;
    let cap_fix = when_ordinary_boundary_is_admitted_tests::Fixture::new()?;
    let cap_plan = make_plan(&cap_fix, &digest, &fwd_req)?;
    let backend = fwd_req.requested_execution().backend_id();
    let registry = capability_registry::registry_for_backend(backend)?;
    let predicate_id = format!(
        "{}.{}",
        capability_registry::route(backend)?,
        capability_registry::TARGET
    );
    let registration = registry.require(&predicate_id)?;
    let refusal = CapabilityRefusal::new(
        registration.unsupported_reason_code(),
        "HIP target identity was not observed",
        predicate_id,
        false,
        &registry,
    )?;
    // When: each outcome publisher emits or rejects its report.
    let cap_exit = capability_refusal(&fwd_req, &digest, &cap_plan, refusal);
    let unimpl_fix = when_ordinary_boundary_is_admitted_tests::Fixture::new()?;
    let unimpl_plan = make_plan(&unimpl_fix, &digest, &fwd_req)?;
    let unimpl_exit = failure(&fwd_req, &digest, &unimpl_plan, false, "unimplemented");
    let mismatch_fix = when_ordinary_boundary_is_admitted_tests::Fixture::new()?;
    let mismatch_plan = make_plan(&mismatch_fix, &digest, &fwd_req)?;
    let empty_res = success_with_provenance(
        &fwd_req,
        &digest,
        &mismatch_plan,
        vec![],
        outcome::provenance(None),
    );
    let wrong_name = (0..fwd_req.expected_outputs().len())
        .map(|_| kamerton_runner_support::PublishedMember::new("wrong_role", vec![1]))
        .collect();
    let wrong_res = success_with_provenance(
        &fwd_req,
        &digest,
        &mismatch_plan,
        wrong_name,
        outcome::provenance(None),
    );
    // Then: capability uses 5, unimplemented uses 1 with reached_route, mismatched products err 4.
    assert_eq!(cap_exit, Ok(5));
    assert_eq!(unimpl_exit, Ok(1));
    let unimpl_rep = parse_json(&std::fs::read(unimpl_fix.0.join("out/report.json"))?)?;
    assert_eq!(
        field(
            &field(&unimpl_rep, "error").ok_or("error absent")?,
            "reached_route"
        ),
        Some(string("rust_burn.forward"))
    );
    assert_eq!((empty_res, wrong_res), (Err(4), Err(4)));
    Ok(())
}
