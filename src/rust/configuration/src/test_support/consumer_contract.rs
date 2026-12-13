//! Shared consumer assertions, called with each engine facade's real operations.

use super::{TRAINING, TRAINING_SHA256};
use crate::{
    AdmittedConfiguration, ConfigurationError, ConfigurationRecord, ModelConfiguration,
    ParameterShapePlan, ParsedConfiguration,
};

/// Exercises the caller's authentication operation on the fixed training fixture.
///
/// # Panics
/// Panics if the actual facade violates the expected configuration contract.
pub fn assert_parse_authentication(
    parse_configuration: fn(&[u8], u64, &str) -> Result<ParsedConfiguration, ConfigurationError>,
) {
    // Given: exact current local codec configuration bytes and their containing identity.
    // When: The caller consumes the shared parse operation with the true and one false identity.
    let accepted = parse_configuration(TRAINING, TRAINING.len() as u64, &TRAINING_SHA256);
    let refused = parse_configuration(TRAINING, TRAINING.len() as u64 + 1, &TRAINING_SHA256);

    // Then: the current contract yields an opaque candidate only after authentication.
    assert!(accepted.is_ok());
    assert!(matches!(
        refused,
        Err(ConfigurationError::Authentication(_))
    ));
}

/// Exercises the caller's typed validation operation on the fixed training fixture.
///
/// # Panics
/// Panics if the actual facade violates the expected configuration contract.
pub fn assert_typed_validation(
    parse_configuration: fn(&[u8], u64, &str) -> Result<ParsedConfiguration, ConfigurationError>,
    validate_configuration: fn(
        ParsedConfiguration,
    ) -> Result<AdmittedConfiguration, ConfigurationError>,
) {
    // Given: one opaque candidate returned by the authenticated parse operation.
    let parsed = parse_configuration(TRAINING, TRAINING.len() as u64, &TRAINING_SHA256);

    // When: The caller consumes the shared validation operation exactly once.
    let observed = parsed
        .and_then(validate_configuration)
        .and_then(|admitted| {
            let model_width = admitted.model_configuration().model_width();
            let configuration_id = admitted
                .execution_configuration()
                .configuration_id()
                .to_owned();
            let has_optimizer = admitted.optimizer_configuration().is_some();
            admitted
                .serialize()
                .map(|bytes| (model_width, configuration_id, has_optimizer, bytes))
        });

    // Then: closed typed values remain bound to the exact current local codec bytes.
    assert_eq!(
        observed,
        Ok((
            64,
            String::from("scen001_adamw32_mse_biasless_fp32"),
            true,
            TRAINING.to_vec(),
        ))
    );
}

/// Exercises the caller's serialization operation on the fixed training fixture.
///
/// # Panics
/// Panics if the actual facade violates the expected configuration contract.
pub fn assert_canonical_serialization(
    parse_configuration: fn(&[u8], u64, &str) -> Result<ParsedConfiguration, ConfigurationError>,
    validate_configuration: fn(
        ParsedConfiguration,
    ) -> Result<AdmittedConfiguration, ConfigurationError>,
    serialize_configuration: fn(&ConfigurationRecord) -> Result<Vec<u8>, ConfigurationError>,
) {
    // Given: a fresh complete record reconstructed from validated immutable values.
    let parsed = parse_configuration(TRAINING, TRAINING.len() as u64, &TRAINING_SHA256);

    // When: The caller consumes the shared free-standing serialization operation.
    let observed = parsed
        .and_then(validate_configuration)
        .and_then(|admitted| {
            let record = ConfigurationRecord::new(
                *admitted.model_configuration(),
                admitted.optimizer_configuration().copied(),
                admitted.execution_configuration().clone(),
                admitted.workload_configuration().copied(),
            );
            serialize_configuration(&record)
        });

    // Then: the fresh typed record reproduces the current RFC 8785 codec fixture exactly.
    assert_eq!(observed.as_deref(), Ok(TRAINING));
}

/// Exercises the caller's parameter planning operation on the fixed training fixture.
///
/// # Panics
/// Panics if the actual facade violates the expected configuration contract.
pub fn assert_parameter_planning(
    parse_configuration: fn(&[u8], u64, &str) -> Result<ParsedConfiguration, ConfigurationError>,
    validate_configuration: fn(
        ParsedConfiguration,
    ) -> Result<AdmittedConfiguration, ConfigurationError>,
    plan_parameter_shapes: fn(&ModelConfiguration) -> ParameterShapePlan,
) {
    // Given: the current local training configuration admitted into immutable typed values.
    let parsed = parse_configuration(TRAINING, TRAINING.len() as u64, &TRAINING_SHA256);

    // When: The caller consumes the shared parameter-shape planning operation.
    let observed = parsed
        .and_then(validate_configuration)
        .and_then(|admitted| {
            let plan = plan_parameter_shapes(admitted.model_configuration());
            let first = plan.descriptor(0)?;
            let last = plan.descriptor(plan.parameter_count() - 1)?;
            Ok((
                plan.parameter_count(),
                plan.matrix_count(),
                first.canonical_name().to_owned(),
                first.shape().dimensions().to_vec(),
                last.canonical_name().to_owned(),
                last.shape().dimensions().to_vec(),
            ))
        });

    // Then: GRAPH-001 order, counts, and boundary shapes match the frozen biasless model.
    assert_eq!(
        observed,
        Ok((
            11,
            8,
            String::from("input_projection.weight"),
            vec![64, 64],
            String::from("output_projection.weight"),
            vec![64, 64],
        ))
    );
}
