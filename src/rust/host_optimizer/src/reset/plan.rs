//! Shared optimizer reset planning, coordinate validation, ledger advancement, and lineage joins.

use kamerton_configuration::{AdmittedConfiguration, InitializationRecord, ModelConfiguration};
use kamerton_contracts::v1::{
    MAXIMUM_NEURON_RESET_GENERATION, OptimizerResetAuthorityValues, OptimizerResetCoordinate,
    OptimizerResetEventSlice, OptimizerResetSelection,
};
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex_eq_constant_time};

use super::ResetFailureKind;
use super::material::AuthenticatedResetSlice;
use crate::reset_contract::{RESET_CONFIGURATION_IDENTITY, neuron_reset_prng_identity};

/// Complete immutable request-local reset authority and selected coordinates for resident engines.
pub struct ResidentResetRequest<'input> {
    /// Authenticated ordinary training initialization record owning the source seed and lineage.
    pub initialization_record: &'input InitializationRecord,
    /// Explicitly selected neuron reset coordinates in canonical ascending order.
    pub selected_coordinates: &'input [OptimizerResetCoordinate],
    /// Exact canonical serialized bytes of the prior neuron reset generation ledger.
    pub generation_ledger_payload: &'input [u8],
    /// External identities and semantic law authenticated for this reset action.
    pub authorities: OptimizerResetAuthorityValues<'input>,
}

impl<'input> ResidentResetRequest<'input> {
    /// Binds a current canonical ledger, explicit selection, and all external identities.
    #[must_use]
    pub const fn new(
        initialization_record: &'input InitializationRecord,
        selected_coordinates: &'input [OptimizerResetCoordinate],
        generation_ledger_payload: &'input [u8],
        authorities: OptimizerResetAuthorityValues<'input>,
    ) -> Self {
        Self {
            initialization_record,
            selected_coordinates,
            generation_ledger_payload,
            authorities,
        }
    }
}

/// Builds the dense cohort selection mask (`1` where selected, `0` elsewhere) for `slices`.
///
/// # Errors
///
/// Refuses unrepresentable cohort counts, allocation failure, or out-of-range cohort ordinals.
pub fn selected_cohorts(
    cohort_count: u64,
    slices: &[AuthenticatedResetSlice],
) -> Result<Vec<u8>, ResetFailureKind> {
    let count =
        usize::try_from(cohort_count).map_err(|_| ResetFailureKind::ExtentUnrepresentable)?;
    let mut selected = Vec::new();
    selected
        .try_reserve_exact(count)
        .map_err(|_| ResetFailureKind::AllocationFailed)?;
    selected.resize(count, 0);
    for slice in slices {
        let index = usize::try_from(slice.selection.update_cohort_ordinal())
            .map_err(|_| ResetFailureKind::ExtentUnrepresentable)?;
        *selected
            .get_mut(index)
            .ok_or(ResetFailureKind::InvalidSelection)? = 1;
    }
    Ok(selected)
}

/// Authenticates frozen reset configuration, SHA-256 authority bindings, seed, lineage, and PRNG law.
///
/// # Errors
///
/// Refuses configuration mismatches, malformed authority digests, foreign seeds/lineages, or wrong PRNG laws.
pub fn authenticate_reset_authorities(
    configuration: &AdmittedConfiguration,
    values: OptimizerResetAuthorityValues<'_>,
    initialization_record: &InitializationRecord,
    identity_role: &'static str,
    domain_role: &'static str,
    lineage_before_identity: bool,
) -> Result<(), ResetFailureKind> {
    let configuration_valid = values.configuration_identity == RESET_CONFIGURATION_IDENTITY
        && is_lowercase_sha256_hex(values.configuration_sha256)
        && sha256_hex_eq_constant_time(
            configuration.configuration_sha256(),
            values.configuration_sha256,
        );
    if !configuration_valid {
        return Err(ResetFailureKind::InvalidAuthority("configuration"));
    }
    if lineage_before_identity {
        initialization_record.require_training_lineage(
            configuration.model_configuration(),
            values.initialization_event_identity_sha256,
        )?;
    }
    let required = [
        values.current_parameter_generation_id,
        values.generation_ledger_sha256,
        values.initialization_event_identity_sha256,
        values.action_identity_sha256,
    ];
    if required.iter().any(|value| !is_lowercase_sha256_hex(value))
        || values
            .policy_identity_sha256
            .is_some_and(|value| !is_lowercase_sha256_hex(value))
    {
        return Err(ResetFailureKind::InvalidAuthority(identity_role));
    }
    if !lineage_before_identity {
        initialization_record.require_training_lineage(
            configuration.model_configuration(),
            values.initialization_event_identity_sha256,
        )?;
    }
    let expected_seed = format!("0x{:016x}", initialization_record.parameter_seed());
    let expected_prng = neuron_reset_prng_identity().map_err(ResetFailureKind::InvalidAuthority)?;
    if values.parameter_seed_identity != expected_seed
        || values.neuron_reset_prng_id != expected_prng
    {
        return Err(ResetFailureKind::InvalidAuthority(domain_role));
    }
    Ok(())
}

/// Validates that `coordinates` is non-empty and strictly ascending in `(block_number, intermediate_index)`.
///
/// # Errors
///
/// Refuses empty, duplicate, or out-of-order coordinate selections.
pub fn check_ascending_coordinates(
    coordinates: &[OptimizerResetCoordinate],
) -> Result<(), ResetFailureKind> {
    if coordinates.is_empty() || !coordinates.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(ResetFailureKind::InvalidSelection);
    }
    Ok(())
}

/// Inserts or increments one sorted ledger entry for `coordinate`, refusing PRNG generation exhaustion.
///
/// # Errors
///
/// Refuses coordinates at or above the closed PRNG generation ceiling or entry construction failure.
pub fn upsert_ledger_coordinate<Entry, Error>(
    entries: &mut Vec<Entry>,
    coordinate: OptimizerResetCoordinate,
    entry_record: impl Fn(&Entry) -> (u64, u64, u32),
    build_entry: impl FnOnce(u64, u64, u32) -> Result<Entry, Error>,
    map_failure: impl FnOnce(ResetFailureKind) -> Error,
) -> Result<u32, Error> {
    let key = (coordinate.block_number(), coordinate.intermediate_index());
    let position = entries.binary_search_by_key(&key, |entry| {
        let (block, intermediate, _) = entry_record(entry);
        (block, intermediate)
    });
    let generation = match position {
        Ok(index) => entry_record(&entries[index])
            .2
            .checked_add(1)
            .filter(|value| *value <= MAXIMUM_NEURON_RESET_GENERATION)
            .ok_or_else(|| map_failure(ResetFailureKind::GenerationExhausted))?,
        Err(_) => 1,
    };
    let entry = build_entry(key.0, key.1, generation)?;
    match position {
        Ok(index) => entries[index] = entry,
        Err(index) => entries.insert(index, entry),
    }
    Ok(generation)
}

/// Validates coordinates against `model`, advances sorted ledger entries, and builds selections.
///
/// # Errors
///
/// Refuses invalid selections, unrepresentable bounds, generation exhaustion, or allocation failure.
pub fn advance_ledger_selections<Entry: Clone, Error>(
    model: &ModelConfiguration,
    prior_entries: &[Entry],
    coordinates: &[OptimizerResetCoordinate],
    entry_record: impl Fn(&Entry) -> (u64, u64, u32),
    mut build_entry: impl FnMut(u64, u64, u32) -> Result<Entry, Error>,
    mut cohort_ordinal: impl FnMut(OptimizerResetCoordinate) -> Result<u64, Error>,
    map_failure: fn(ResetFailureKind) -> Error,
) -> Result<(Vec<Entry>, Vec<OptimizerResetSelection>), Error> {
    check_ascending_coordinates(coordinates).map_err(map_failure)?;
    let block_count = u64::try_from(model.block_count())
        .map_err(|_| map_failure(ResetFailureKind::ExtentUnrepresentable))?;
    let intermediate_width = u64::try_from(model.intermediate_width())
        .map_err(|_| map_failure(ResetFailureKind::ExtentUnrepresentable))?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(
            prior_entries
                .len()
                .checked_add(coordinates.len())
                .ok_or_else(|| map_failure(ResetFailureKind::ExtentUnrepresentable))?,
        )
        .map_err(|_| map_failure(ResetFailureKind::AllocationFailed))?;
    entries.extend_from_slice(prior_entries);
    let mut selections = Vec::new();
    selections
        .try_reserve_exact(coordinates.len())
        .map_err(|_| map_failure(ResetFailureKind::AllocationFailed))?;
    for coordinate in coordinates {
        if coordinate.block_number() >= block_count
            || coordinate.intermediate_index() >= intermediate_width
        {
            return Err(map_failure(ResetFailureKind::InvalidSelection));
        }
        let generation = upsert_ledger_coordinate(
            &mut entries,
            *coordinate,
            &entry_record,
            &mut build_entry,
            map_failure,
        )?;
        let ordinal = cohort_ordinal(*coordinate)?;
        selections.push(OptimizerResetSelection::new(
            *coordinate,
            ordinal,
            generation,
        ));
    }
    Ok((entries, selections))
}

/// Finds the recorded neuron reset generation for `coordinate` inside sorted `entries`.
#[must_use]
pub fn find_recorded_generation<Entry>(
    entries: &[Entry],
    coordinate: OptimizerResetCoordinate,
    entry_record: impl Fn(&Entry) -> (u64, u64, u32),
) -> Option<u32> {
    let key = (coordinate.block_number(), coordinate.intermediate_index());
    entries
        .binary_search_by_key(&key, |entry| {
            let (block, intermediate, _) = entry_record(entry);
            (block, intermediate)
        })
        .ok()
        .and_then(|index| entries.get(index))
        .map(|entry| entry_record(entry).2)
}

/// Verifies every saved reset slice against its recorded ledger generation and expected cohort ordinal.
#[must_use]
pub fn verify_event_slices<Entry>(
    slices: &[OptimizerResetEventSlice],
    entries: &[Entry],
    entry_record: impl Fn(&Entry) -> (u64, u64, u32),
    expected_cohort: impl Fn(OptimizerResetCoordinate) -> Option<u64>,
) -> bool {
    slices.iter().all(|slice| {
        let selection = slice.selection();
        let coordinate = selection.coordinate();
        let recorded = find_recorded_generation(entries, coordinate, &entry_record);
        let cohort = expected_cohort(coordinate);
        recorded == Some(selection.neuron_reset_generation())
            && cohort == Some(selection.update_cohort_ordinal())
    })
}
