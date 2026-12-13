//! Authentication-first admission of complete pre- and post-reset snapshots.

use crate::DiagnosticError;
use kamerton_configuration::{
    AdmittedConfiguration, ModelConfiguration, OptimizerVariant, ParameterShapeDescriptor,
    ParameterShapePlan,
};

use super::primitives::{
    BINARY32_REPRESENTATION, BLOCKWISE_Q8_BLOCK_SIZE, expected_cohort_count,
    expected_representation, failure, is_lower_sha256, require_binary32_payload,
    require_byte_payload, require_finite,
};
use super::{
    CompletedResetCohortSnapshot, CompletedResetLedgerEntrySnapshot, CompletedResetLedgerSnapshot,
    CompletedResetMomentSnapshot, CompletedResetParameterSnapshot, CompletedResetStateSnapshot,
    CompletedResetValidationRule,
};

pub(super) fn require_inventory(
    configuration: &AdmittedConfiguration,
    parameter_plan: &ParameterShapePlan,
    snapshot: &CompletedResetStateSnapshot,
) -> Result<(), DiagnosticError> {
    let optimizer_variant = optimizer_variant(configuration)?;
    require_top_level(configuration, parameter_plan, snapshot, optimizer_variant)?;
    for parameter_index in 0..parameter_plan.parameter_count() {
        let expected = parameter_plan.descriptor(parameter_index)?;
        let actual = snapshot
            .parameters()
            .get(
                usize::try_from(parameter_index)
                    .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?,
            )
            .ok_or_else(|| failure(CompletedResetValidationRule::SnapshotInventory))?;
        require_entry(&expected, actual, optimizer_variant)?;
    }
    require_cohorts(configuration.model_configuration(), snapshot.cohorts())?;
    require_ledger(configuration.model_configuration(), snapshot.ledger())?;
    if let Some(event) = snapshot.last_reset_event() {
        require_byte_payload(
            event.canonical_payload(),
            event.canonical_payload().bytes().len(),
            CompletedResetValidationRule::SnapshotPayload,
        )?;
    }
    Ok(())
}

fn optimizer_variant(
    configuration: &AdmittedConfiguration,
) -> Result<OptimizerVariant, DiagnosticError> {
    configuration
        .optimizer_configuration()
        .map(|optimizer| optimizer.optimizer_variant())
        .ok_or_else(|| failure(CompletedResetValidationRule::InputAuthentication))
}

fn require_top_level(
    configuration: &AdmittedConfiguration,
    parameter_plan: &ParameterShapePlan,
    snapshot: &CompletedResetStateSnapshot,
    optimizer_variant: OptimizerVariant,
) -> Result<(), DiagnosticError> {
    let fields = snapshot.fields();
    let expected_count = usize::try_from(parameter_plan.parameter_count())
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    let valid = fields.schema_id == CompletedResetStateSnapshot::SCHEMA_ID
        && fields.configuration_sha256 == configuration.configuration_sha256()
        && fields.optimizer_variant_id == optimizer_variant.identifier()
        && is_lower_sha256(&fields.parameter_generation_id)
        && snapshot.parameters().len() == expected_count;
    if !valid {
        return Err(failure(CompletedResetValidationRule::SnapshotAuthority));
    }
    Ok(())
}

fn require_entry(
    expected: &ParameterShapeDescriptor,
    actual: &CompletedResetParameterSnapshot,
    optimizer_variant: OptimizerVariant,
) -> Result<(), DiagnosticError> {
    if actual.canonical_name() != expected.canonical_name()
        || actual.dimensions() != expected.shape().dimensions()
    {
        return Err(failure(CompletedResetValidationRule::SnapshotInventory));
    }
    let element_count = usize::try_from(expected.shape().element_count())
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    require_binary32_payload(
        actual.parameter(),
        element_count,
        CompletedResetValidationRule::SnapshotPayload,
    )?;
    require_finite(actual.parameter().bits(), false)?;
    let representation = expected_representation(optimizer_variant, expected);
    require_moment(
        actual.first_moment(),
        representation,
        element_count,
        expected,
    )?;
    require_moment(
        actual.second_moment(),
        representation,
        element_count,
        expected,
    )?;
    if representation == BINARY32_REPRESENTATION {
        require_finite(required_binary32(actual.first_moment())?.bits(), false)?;
        require_finite(required_binary32(actual.second_moment())?.bits(), true)?;
    }
    Ok(())
}

fn require_moment(
    moment: &CompletedResetMomentSnapshot,
    expected_representation: &str,
    element_count: usize,
    descriptor: &ParameterShapeDescriptor,
) -> Result<(), DiagnosticError> {
    if moment.representation_id() != expected_representation {
        return Err(failure(
            CompletedResetValidationRule::SnapshotRepresentation,
        ));
    }
    if expected_representation == BINARY32_REPRESENTATION {
        return require_binary32_moment(moment, element_count);
    }
    require_q8_moment(moment, element_count, descriptor)
}

fn require_binary32_moment(
    moment: &CompletedResetMomentSnapshot,
    element_count: usize,
) -> Result<(), DiagnosticError> {
    if moment.codes().is_some() || moment.scales().is_some() {
        return Err(failure(
            CompletedResetValidationRule::SnapshotRepresentation,
        ));
    }
    require_binary32_payload(
        required_binary32(moment)?,
        element_count,
        CompletedResetValidationRule::SnapshotPayload,
    )
}

fn required_binary32(
    moment: &CompletedResetMomentSnapshot,
) -> Result<&super::CompletedResetBinary32Payload, DiagnosticError> {
    moment
        .binary32()
        .ok_or_else(|| failure(CompletedResetValidationRule::SnapshotRepresentation))
}

fn require_q8_moment(
    moment: &CompletedResetMomentSnapshot,
    element_count: usize,
    descriptor: &ParameterShapeDescriptor,
) -> Result<(), DiagnosticError> {
    let (None, Some(codes), Some(scales)) = (moment.binary32(), moment.codes(), moment.scales())
    else {
        return Err(failure(
            CompletedResetValidationRule::SnapshotRepresentation,
        ));
    };
    require_byte_payload(
        codes,
        element_count,
        CompletedResetValidationRule::SnapshotPayload,
    )?;
    let scale_count = descriptor
        .shape()
        .element_count()
        .div_ceil(BLOCKWISE_Q8_BLOCK_SIZE);
    require_binary32_payload(
        scales,
        usize::try_from(scale_count)
            .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?,
        CompletedResetValidationRule::SnapshotPayload,
    )?;
    require_finite(scales.bits(), true)
}

fn require_cohorts(
    configuration: &ModelConfiguration,
    cohorts: &CompletedResetCohortSnapshot,
) -> Result<(), DiagnosticError> {
    let expected = usize::try_from(expected_cohort_count(configuration))
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    require_binary32_payload(
        cohorts.first_beta_product(),
        expected,
        CompletedResetValidationRule::SnapshotPayload,
    )?;
    require_binary32_payload(
        cohorts.second_beta_product(),
        expected,
        CompletedResetValidationRule::SnapshotPayload,
    )?;
    require_product_domain(cohorts.first_beta_product().bits())?;
    require_product_domain(cohorts.second_beta_product().bits())
}

fn require_product_domain(bits: &[u32]) -> Result<(), DiagnosticError> {
    let invalid = bits.iter().copied().any(|word| {
        let value = f32::from_bits(word);
        !value.is_finite() || word == 0x8000_0000 || !(0.0..=1.0).contains(&value)
    });
    if invalid {
        return Err(failure(CompletedResetValidationRule::SnapshotFiniteDomain));
    }
    Ok(())
}

fn require_ledger(
    configuration: &ModelConfiguration,
    ledger: &CompletedResetLedgerSnapshot,
) -> Result<(), DiagnosticError> {
    require_byte_payload(
        ledger.canonical_payload(),
        ledger.canonical_payload().bytes().len(),
        CompletedResetValidationRule::SnapshotPayload,
    )?;
    if !is_lower_sha256(ledger.initialization_identity_sha256()) {
        return Err(failure(CompletedResetValidationRule::LedgerDomain));
    }
    let mut previous = None;
    for entry in ledger.entries() {
        require_ledger_entry(configuration, previous, *entry)?;
        previous = Some(*entry);
    }
    Ok(())
}

fn require_ledger_entry(
    configuration: &ModelConfiguration,
    previous: Option<CompletedResetLedgerEntrySnapshot>,
    entry: CompletedResetLedgerEntrySnapshot,
) -> Result<(), DiagnosticError> {
    let coordinate = (entry.block_number(), entry.intermediate_index());
    let ordered = previous
        .is_none_or(|prior| coordinate > (prior.block_number(), prior.intermediate_index()));
    let in_domain = entry.block_number() < configuration.block_count() as u64
        && entry.intermediate_index() < configuration.intermediate_width() as u64
        && (1..=super::primitives::MAXIMUM_RESET_GENERATION).contains(&entry.reset_generation());
    if !ordered || !in_domain {
        return Err(failure(CompletedResetValidationRule::LedgerDomain));
    }
    Ok(())
}
