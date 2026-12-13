//! Behaviour tests for parameter-state admission, registry validation, and host dimensions.

use std::error::Error;

use kamerton_contracts::v1::TensorShape;
use rstest::rstest;

use crate::configuration::ParameterShapePlan;
use crate::test_support::model_configuration;
use crate::{
    EngineStateArtifact, EngineStateError, ParameterGenerationId, ParameterGenerationIdError,
    ParameterInitializationError, ParameterRegistryEntry, admit_parameter_entries,
    decode_admitted_parameter_entries, dump_parameter_state, initialize_parameters,
    load_parameter_state, tensor_dimensions,
};

#[test]
fn should_keep_plan_and_wire_failures_distinct_when_loading_parameter_state() {
    use crate::configuration::ConfigurationError;
    use kamerton_tensorpack::TensorPackError;
    // Given: the plan and the TensorPack decoder can each refuse before adoption.
    let plan = ConfigurationError::Authentication("digest mismatch");
    let wire = TensorPackError::ZeroDimension { axis: 1 };
    // When: the state boundary translates those independent faults.
    let plan_failure = EngineStateError::from(plan);
    let wire_failure = EngineStateError::from(wire.clone());
    // Then: both the diagnostic and the error chain identify the failing layer.
    assert_eq!(
        plan_failure.to_string(),
        format!("engine-state plan refused: {plan}")
    );
    assert_eq!(
        wire_failure.to_string(),
        format!("engine-state TensorPack refused: {wire}")
    );
    assert_eq!(
        plan_failure.source().and_then(|cause| cause.downcast_ref()),
        Some(&plan)
    );
    assert_eq!(
        wire_failure.source().and_then(|cause| cause.downcast_ref()),
        Some(&wire)
    );
}

#[test]
fn should_preserve_initialization_cause_when_state_materialization_fails() {
    // Given: the initial registry cannot publish a nonfinite parameter.
    let cause = ParameterInitializationError::NonFiniteValue;
    // When: the state boundary wraps that refusal.
    let refusal = EngineStateError::from(cause);
    // Then: callers can recover the typed cause as well as its diagnostic.
    assert_eq!(
        refusal.source().and_then(|source| source.downcast_ref()),
        Some(&cause)
    );
    assert_eq!(
        refusal.to_string(),
        format!("engine-state parameter materialization refused: {cause}")
    );
}

#[test]
fn should_round_trip_and_admit_parameter_entries_when_byte_count_and_digest_match()
-> Result<(), Box<dyn Error>> {
    // Given: an initialized parameter registry and its canonical TensorPack dump.
    let configuration = model_configuration(2, 2, 2, 1, 2, true)?;
    let plan = ParameterShapePlan::new(&configuration);
    let parameters = initialize_parameters(&configuration, 7)?;
    let dump = dump_parameter_state(&configuration, &parameters)?;

    // When: the encoded bytes are admitted directly and with an explicit declared byte count.
    let admitted = admit_parameter_entries(&plan, dump.bytes(), dump.artifact().sha256())?;
    let decoded = decode_admitted_parameter_entries(
        &plan,
        dump.bytes(),
        dump.artifact().byte_count(),
        dump.artifact().sha256(),
    )?;
    let first_descriptor = plan.descriptor(0)?;

    // Then: admitted entries preserve every tensor name, shape, and value and decompose cleanly.
    assert_eq!(admitted.len(), parameters.len());
    assert_eq!(decoded.len(), parameters.len());
    let (descriptor, values) = decoded
        .into_iter()
        .next()
        .ok_or("missing first decoded parameter entry")?
        .into_parts();
    assert_eq!(
        descriptor.canonical_name(),
        first_descriptor.canonical_name()
    );
    assert_eq!(values.as_ref(), parameters.entries()[0].values());
    Ok(())
}

#[test]
fn should_convert_canonical_shape_into_host_dimensions_when_extents_fit()
-> Result<(), Box<dyn Error>> {
    // Given: a canonical non-square two-dimensional tensor shape.
    let shape = TensorShape::new(&[2, 3])?;

    // When: host dimension conversion projects the shape dimensions in row-major order.
    let host_dimensions = tensor_dimensions(&shape)?;

    // Then: host dimensions preserve both axis extents and order.
    assert_eq!(host_dimensions, vec![2, 3]);
    Ok(())
}

#[test]
fn should_refuse_mismatched_byte_count_or_parameter_fingerprint_when_loading_parameter_state()
-> Result<(), Box<dyn Error>> {
    // Given: a valid parameter dump and a forged artifact carrying a mismatched fingerprint.
    let configuration = model_configuration(2, 2, 2, 1, 2, false)?;
    let plan = ParameterShapePlan::new(&configuration);
    let parameters = initialize_parameters(&configuration, 3)?;
    let dump = dump_parameter_state(&configuration, &parameters)?;
    let forged_fingerprint = "0".repeat(64);
    let forged_artifact = EngineStateArtifact::new(
        dump.artifact().byte_count(),
        dump.artifact().sha256().to_owned(),
        dump.artifact().parameter_generation_id().clone(),
        forged_fingerprint,
    )?;

    // When: state admission encounters a wrong declared byte count or wrong fingerprint.
    let byte_count_refusal = decode_admitted_parameter_entries(
        &plan,
        dump.bytes(),
        dump.artifact().byte_count() + 1,
        dump.artifact().sha256(),
    );
    let fingerprint_refusal = load_parameter_state(&configuration, dump.bytes(), &forged_artifact);

    // Then: each mismatch produces its exact typed refusal.
    assert_eq!(
        byte_count_refusal.err(),
        Some(EngineStateError::ArtifactByteCountMismatch {
            declared: dump.artifact().byte_count() + 1,
            actual: dump.artifact().byte_count(),
        })
    );
    assert_eq!(
        fingerprint_refusal.err(),
        Some(EngineStateError::ParameterFingerprintMismatch)
    );
    Ok(())
}

#[test]
fn should_refuse_noncanonical_parameter_generation_identity_when_parsed()
-> Result<(), Box<dyn Error>> {
    // Given: an uppercase non-hexadecimal parameter generation identifier string.
    let candidate = "NOT_LOWERCASE_SHA256";

    // When: ParameterGenerationId parses the candidate text.
    let observed = ParameterGenerationId::parse(candidate);

    // Then: parsing returns ParameterGenerationIdError with its exact formatted message.
    let observed_error = observed
        .err()
        .ok_or("noncanonical parameter generation identity must refuse")?;
    assert_eq!(observed_error, ParameterGenerationIdError);
    assert_eq!(
        observed_error.to_string(),
        "parameter generation identity must be lowercase SHA-256"
    );
    Ok(())
}

#[rstest]
#[case::wrong_element_count(vec![1.0], ParameterInitializationError::PlanMismatch)]
#[case::nonfinite_element(
    vec![1.0, 2.0, f32::NAN, 4.0],
    ParameterInitializationError::NonFiniteValue
)]
fn should_refuse_invalid_parameter_entry_values_when_constructed(
    #[case] values: Vec<f32>,
    #[case] expected_error: ParameterInitializationError,
) -> Result<(), Box<dyn Error>> {
    // Given: a valid two-by-two matrix descriptor and an invalid value slice.
    let configuration = model_configuration(2, 2, 2, 1, 2, false)?;
    let descriptor = ParameterShapePlan::new(&configuration).matrix_descriptor(0)?;

    // When: ParameterRegistryEntry enforces extent and finiteness invariants.
    let observed = ParameterRegistryEntry::new(descriptor, values);

    // Then: construction returns the exact typed initialization refusal.
    assert_eq!(observed.err(), Some(expected_error));
    Ok(())
}
