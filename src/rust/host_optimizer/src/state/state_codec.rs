//! Authenticated atomic whole-byte adapters for optimizer-state persistence.

use kamerton_cryptography::{sha256_hex, sha256_hex_eq_constant_time};
use kamerton_tensorpack::{decode_tensorpack, encode_tensorpack};

use crate::configuration::{InitializationRecord, OptimizerVariant, ParameterShapePlan};

use super::OptimizerStateCodecError;
use super::authentication::{authenticate, authenticate_headers};
use super::neuron_reset_ledger_codec::{decode_ledger, encode_ledger, measured_ledger_byte_count};
use super::state_artifact::{
    OptimizerStateArtifact, PayloadIdentity, decode_descriptor, encode_descriptor,
};
use super::state_payloads::{
    MAXIMUM_MEMBER_BYTE_COUNT, OptimizerStateAndLedger, OptimizerStateArtifactPayloads,
};
use super::state_records::{records_from_authenticated_state, state_from_records};
use super::state_resource_budget::state_resource_budget;
use super::state_validation::{validate_state, validate_state_headers};

pub use super::state_bindings::OptimizerStateBindings;

/// Authenticates complete state and ledger, then emits self-reread canonical members.
///
/// No member becomes observable unless both semantic values, all three encodings, and an
/// independent load through the same public boundary succeed.
///
/// # Errors
///
/// Returns a typed authority, state-domain, ledger, resource, allocation, or TensorPack refusal.
pub fn dump_state(
    bindings: &OptimizerStateBindings<'_>,
    candidate: &OptimizerStateAndLedger,
    initialization_record: &InitializationRecord,
) -> Result<OptimizerStateArtifactPayloads, OptimizerStateCodecError> {
    #[cfg(any(test, feature = "test-support"))]
    persistence_observation::record_dump();
    let context = validate_live_state(bindings, candidate, initialization_record)?;
    let state_bytes = dump_state_tensorpack(bindings, candidate.optimizer_state())?;
    let ledger_bytes = encode_ledger(
        bindings.parameter_plan,
        candidate.neuron_reset_generation_ledger(),
    )?;
    let producer = candidate.optimizer_state().persisted_descriptor();
    let configuration_sha256 = producer.map_or(bindings.configuration_sha256.as_str(), |value| {
        value.configuration_sha256()
    });
    let artifact = OptimizerStateArtifact::new(
        configuration_sha256,
        bindings.compatibility.clone(),
        context.variant,
        &context.parameter_generation_id,
        PayloadIdentity::from_bytes(&state_bytes)?,
        PayloadIdentity::from_bytes(&ledger_bytes)?,
    )?;
    if producer.is_some_and(|original| original != &artifact) {
        return Err(OptimizerStateCodecError::InvalidDescriptor);
    }
    let descriptor_bytes = encode_descriptor(&artifact)?;
    let payloads =
        OptimizerStateArtifactPayloads::from_owned(descriptor_bytes, state_bytes, ledger_bytes)?;
    let descriptor_byte_count = u64::try_from(payloads.descriptor_bytes().len())
        .map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    let descriptor_sha256 = sha256_hex(payloads.descriptor_bytes());
    let _authenticated_candidate = load_state(
        bindings,
        &payloads,
        descriptor_byte_count,
        &descriptor_sha256,
        initialization_record,
    )?;
    Ok(payloads)
}

/// Reuses persistence's typed authority/domain/budget checks without constructing or loading bytes.
///
/// # Errors
///
/// Returns the existing live-state authority, compatibility, or domain refusal.
pub fn require_live_state(
    bindings: &OptimizerStateBindings<'_>,
    candidate: &OptimizerStateAndLedger,
    initialization_record: &InitializationRecord,
) -> Result<(), OptimizerStateCodecError> {
    validate_live_state(bindings, candidate, initialization_record).map(|_| ())
}

/// Validates live state authority, compatibility, per-parameter inventory headers, budgets, and
/// lineage without re-scanning every element payload. Callers pair this with an inline
/// element-validating step transition such as [`super::apply_step_parallel`].
///
/// # Errors
///
/// Returns the existing live-state authority, compatibility, inventory, budget, or lineage refusal.
pub fn require_live_state_authority(
    bindings: &OptimizerStateBindings<'_>,
    candidate: &OptimizerStateAndLedger,
    initialization_record: &InitializationRecord,
) -> Result<(), OptimizerStateCodecError> {
    candidate.optimizer_state().require_mutation_compatibility(
        bindings.parameter_plan,
        &bindings.optimizer_configuration,
    )?;
    let context = authenticate_header_context(bindings)?;
    validate_state_headers(
        bindings.parameter_plan,
        context.variant,
        &context.parameter_generation_id,
        candidate.optimizer_state(),
    )?;
    require_live_state_outer_guards(bindings, &context, candidate, initialization_record)
}

fn validate_live_state(
    bindings: &OptimizerStateBindings<'_>,
    candidate: &OptimizerStateAndLedger,
    initialization_record: &InitializationRecord,
) -> Result<AuthenticatedContext, OptimizerStateCodecError> {
    candidate.optimizer_state().require_mutation_compatibility(
        bindings.parameter_plan,
        &bindings.optimizer_configuration,
    )?;
    let context = authenticate_context(bindings)?;
    validate_state(
        bindings.parameter_plan,
        context.variant,
        &context.parameter_generation_id,
        candidate.optimizer_state(),
    )?;
    require_live_state_outer_guards(bindings, &context, candidate, initialization_record)?;
    Ok(context)
}

fn require_live_state_outer_guards(
    bindings: &OptimizerStateBindings<'_>,
    context: &AuthenticatedContext,
    candidate: &OptimizerStateAndLedger,
    initialization_record: &InitializationRecord,
) -> Result<(), OptimizerStateCodecError> {
    require_adapter_budgets(bindings.parameter_plan, context.variant, candidate)?;
    require_initialization_lineage(
        bindings,
        candidate.neuron_reset_generation_ledger(),
        initialization_record,
    )?;
    require_persisted_descriptor_authority(bindings, context, candidate.optimizer_state())
}

fn require_persisted_descriptor_authority(
    bindings: &OptimizerStateBindings<'_>,
    context: &AuthenticatedContext,
    state: &super::OptimizerState,
) -> Result<(), OptimizerStateCodecError> {
    if let Some(producer) = state.persisted_descriptor() {
        // Only authenticated load can attach this immutable descriptor. No mutable state port
        // exists; its payload authentication is therefore retained, not re-encoded per step.
        require_outer_authority(context, producer)?;
        if let Some(field) = producer
            .optimizer_state_compatibility()
            .first_mismatch(&bindings.compatibility)
        {
            return Err(OptimizerStateCodecError::CompatibilityMismatch(field));
        }
    }
    Ok(())
}

/// Encodes a fully authenticated live optimizer TensorPack.
///
/// # Errors
///
/// Returns an authority, state-domain, encoding, or resource refusal.
pub fn dump_state_tensorpack(
    bindings: &OptimizerStateBindings<'_>,
    state: &super::OptimizerState,
) -> Result<Vec<u8>, OptimizerStateCodecError> {
    let context = authenticate_context(bindings)?;
    validate_state(
        bindings.parameter_plan,
        context.variant,
        &context.parameter_generation_id,
        state,
    )?;
    let records =
        records_from_authenticated_state(bindings.parameter_plan, context.variant, state)?;
    let bytes = encode_tensorpack(records)?;
    require_exact_state_extent(bindings.parameter_plan, context.variant, &bytes)?;
    Ok(bytes)
}

fn require_adapter_budgets(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    candidate: &OptimizerStateAndLedger,
) -> Result<(), OptimizerStateCodecError> {
    // Fail-closed overflow preflight on state tensorpack budget before ledger evaluation.
    state_resource_budget(plan, variant)?;
    if measured_ledger_byte_count(plan, candidate.neuron_reset_generation_ledger())?
        > MAXIMUM_MEMBER_BYTE_COUNT
    {
        return Err(OptimizerStateCodecError::PayloadExtentOutOfBounds);
    }
    Ok(())
}

/// Authenticates three exact members into one private complete adoption candidate.
///
/// # Errors
///
/// Returns a typed refusal without publishing partial state or ledger values.
pub fn load_state(
    bindings: &OptimizerStateBindings<'_>,
    payloads: &OptimizerStateArtifactPayloads,
    descriptor_byte_count: u64,
    descriptor_sha256: &str,
    initialization_record: &InitializationRecord,
) -> Result<OptimizerStateAndLedger, OptimizerStateCodecError> {
    #[cfg(any(test, feature = "test-support"))]
    persistence_observation::record_load();
    let descriptor = decode_descriptor(
        payloads.descriptor_bytes(),
        descriptor_byte_count,
        descriptor_sha256,
    )?;
    if let Some(field) = descriptor
        .optimizer_state_compatibility()
        .first_mismatch(&bindings.compatibility)
    {
        return Err(OptimizerStateCodecError::CompatibilityMismatch(field));
    }
    let context = authenticate_context(bindings)?;
    require_outer_authority(&context, &descriptor)?;
    require_member_extents(payloads, &descriptor)?;
    let ledger = decode_ledger(
        bindings.parameter_plan,
        payloads.neuron_reset_generation_ledger_bytes(),
        &descriptor.neuron_reset_generation_ledger(),
    )?;
    require_initialization_lineage(bindings, &ledger, initialization_record)?;
    let budget = state_resource_budget(bindings.parameter_plan, context.variant)?;
    if descriptor.state_tensorpack().byte_count() != budget.maximum_file_byte_count() {
        return Err(OptimizerStateCodecError::StateInventoryMismatch);
    }
    let records = decode_tensorpack(
        payloads.state_tensorpack_bytes(),
        descriptor.state_tensorpack().sha256(),
        budget,
    )?;
    let state = state_from_records(
        bindings.parameter_plan,
        context.variant,
        context.parameter_generation_id,
        &records,
    )?;
    Ok(OptimizerStateAndLedger::new(
        state.with_persisted_descriptor(descriptor),
        ledger,
    ))
}

struct AuthenticatedContext {
    variant: OptimizerVariant,
    parameter_generation_id: String,
}

fn authenticate_context(
    bindings: &OptimizerStateBindings<'_>,
) -> Result<AuthenticatedContext, OptimizerStateCodecError> {
    let parameter_generation_id = authenticate(bindings.parameter_plan, bindings.parameter_source)?;
    Ok(AuthenticatedContext {
        variant: bindings.optimizer_configuration.optimizer_variant(),
        parameter_generation_id,
    })
}

fn authenticate_header_context(
    bindings: &OptimizerStateBindings<'_>,
) -> Result<AuthenticatedContext, OptimizerStateCodecError> {
    let parameter_generation_id =
        authenticate_headers(bindings.parameter_plan, bindings.parameter_source)?;
    Ok(AuthenticatedContext {
        variant: bindings.optimizer_configuration.optimizer_variant(),
        parameter_generation_id,
    })
}

fn require_outer_authority(
    context: &AuthenticatedContext,
    artifact: &OptimizerStateArtifact,
) -> Result<(), OptimizerStateCodecError> {
    if context.variant != artifact.optimizer_variant() {
        return Err(OptimizerStateCodecError::OptimizerVariantMismatch);
    }
    if !sha256_hex_eq_constant_time(
        &context.parameter_generation_id,
        artifact.parameter_generation_id(),
    ) {
        return Err(OptimizerStateCodecError::ParameterGenerationMismatch);
    }
    Ok(())
}

fn require_initialization_lineage(
    bindings: &OptimizerStateBindings<'_>,
    ledger: &super::NeuronResetGenerationLedger,
    initialization_record: &InitializationRecord,
) -> Result<(), OptimizerStateCodecError> {
    initialization_record
        .require_training_lineage(
            bindings.parameter_plan.model_configuration(),
            ledger.initialization_event_identity_sha256(),
        )
        .map_err(|_| OptimizerStateCodecError::InitializationLineageMismatch)
}

fn require_member_extents(
    payloads: &OptimizerStateArtifactPayloads,
    artifact: &OptimizerStateArtifact,
) -> Result<(), OptimizerStateCodecError> {
    let state_actual = u64::try_from(payloads.state_tensorpack_bytes().len())
        .map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    if state_actual != artifact.state_tensorpack().byte_count() {
        return Err(OptimizerStateCodecError::StateTensorPackByteCountMismatch {
            declared: artifact.state_tensorpack().byte_count(),
            actual: state_actual,
        });
    }
    let ledger_actual = u64::try_from(payloads.neuron_reset_generation_ledger_bytes().len())
        .map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    if ledger_actual != artifact.neuron_reset_generation_ledger().byte_count() {
        return Err(
            OptimizerStateCodecError::NeuronResetLedgerByteCountMismatch {
                declared: artifact.neuron_reset_generation_ledger().byte_count(),
                actual: ledger_actual,
            },
        );
    }
    Ok(())
}

fn require_exact_state_extent(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    bytes: &[u8],
) -> Result<(), OptimizerStateCodecError> {
    let actual =
        u64::try_from(bytes.len()).map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    if state_resource_budget(plan, variant)?.maximum_file_byte_count() != actual {
        return Err(OptimizerStateCodecError::StateInventoryMismatch);
    }
    Ok(())
}

#[cfg(any(test, feature = "test-support"))]
/// Test-only observation of persistence calls, never enabled in normal engine builds.
pub mod persistence_observation {
    kamerton_configuration::host_persistence_receipts!();
}
