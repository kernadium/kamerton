//! Focused behavior contracts for the persisted reset-continuity ledger and descriptor.

use super::persistence_test_support::initialization_record;
use std::error::Error;

use kamerton_cryptography::sha256_hex;
use rstest::rstest;

use super::neuron_reset_ledger_codec::{decode_ledger, encode_ledger};
use super::persistence_test_support::{
    INITIALIZATION_SHA256, adam_fixture, bindings, descriptor, fresh_state, load_exact,
    optimizer_configuration, payloads_with_descriptor,
};
use super::{
    MAXIMUM_NEURON_RESET_GENERATION, NeuronResetGenerationEntry, NeuronResetGenerationLedger,
    NeuronResetGenerationLedgerError, OptimizerStateAndLedger, OptimizerStateArtifact,
    OptimizerStateArtifactPayloads, OptimizerStateCodecError, PayloadIdentity, dump_state,
    load_state,
};
use crate::configuration::{OptimizerVariant, ParameterShapePlan};
use crate::test_support::model_configuration;

#[test]
fn should_match_exact_known_answer_when_authenticated_root_is_encoded() -> Result<(), Box<dyn Error>>
{
    // Given: one authenticated initialization lineage and its lawful empty ledger root.
    let plan = two_block_plan()?;
    let root = NeuronResetGenerationLedger::root(
        "0101010101010101010101010101010101010101010101010101010101010101",
    )?;

    // When: the root is encoded and its exact payload identity is computed.
    let bytes = encode_ledger(&plan, &root)?;

    // Then: frozen canonical bytes, digest, and no-newline boundary all match .NET.
    let expected = concat!(
        "{\"initialization_event_identity_sha256\":\"",
        "0101010101010101010101010101010101010101010101010101010101010101",
        "\",\"neuron_reset_generation_entries\":[],",
        "\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}"
    );
    assert_eq!(bytes, expected.as_bytes());
    assert_eq!(
        sha256_hex(&bytes),
        "3f85cbdb387dbc3f847d1384e2332f9573a90ceda70a29d51b17581a8c47a576"
    );
    assert_ne!(bytes.last(), Some(&b'\n'));
    Ok(())
}

#[test]
fn should_round_trip_exact_known_answer_with_multiple_sorted_entries() -> Result<(), Box<dyn Error>>
{
    // Given: two sparse entries in strict numeric coordinate order.
    let plan = two_block_plan()?;
    let ledger = NeuronResetGenerationLedger::new(
        "0101010101010101010101010101010101010101010101010101010101010101",
        vec![
            NeuronResetGenerationEntry::new(0, 2, 1)?,
            NeuronResetGenerationEntry::new(1, 0, 1)?,
        ],
    )?;

    // When: encode, authenticate, decode, and re-encode traverse the closed grammar.
    let bytes = encode_ledger(&plan, &ledger)?;
    let identity = PayloadIdentity::from_bytes(&bytes)?;
    let decoded = decode_ledger(&plan, &bytes, &identity)?;

    // Then: semantic value, wire digest, and repeated bytes match the independent fixture.
    assert_eq!(decoded, ledger);
    assert_eq!(encode_ledger(&plan, &decoded)?, bytes);
    assert_eq!(
        sha256_hex(&bytes),
        "f4947a36c076d59ff42131e5a4da3eac507a290ccf8f78ffa0dc54f8ccdf12b4"
    );
    Ok(())
}

#[rstest]
#[case::zero(0)]
#[case::above_maximum(MAXIMUM_NEURON_RESET_GENERATION + 1)]
fn should_refuse_generation_outside_complete_prng_domain(#[case] generation: u32) {
    // Given: one reset coordinate with an out-of-domain generation boundary.
    // When: the immutable entry is constructed.
    let observed = NeuronResetGenerationEntry::new(0, 0, generation);
    // Then: the public representation refuses before persistence can observe it.
    assert_eq!(
        observed,
        Err(NeuronResetGenerationLedgerError::InvalidLedger)
    );
}

#[test]
fn should_admit_maximum_generation_and_preserve_caller_independence() -> Result<(), Box<dyn Error>>
{
    // Given: one maximum-domain entry and a caller-owned mutable source vector.
    let maximum = NeuronResetGenerationEntry::new(0, 1, MAXIMUM_NEURON_RESET_GENERATION)?;
    let mut source = vec![maximum];
    let ledger = NeuronResetGenerationLedger::new(INITIALIZATION_SHA256, source.clone())?;

    // When: the caller replaces its source entry after ledger construction.
    source[0] = NeuronResetGenerationEntry::new(1, 0, 1)?;
    let bytes = encode_ledger(&two_block_plan()?, &ledger)?;

    // Then: the captured maximum entry remains exact and survives canonical encoding.
    assert_eq!(ledger.entries(), &[maximum]);
    assert!(std::str::from_utf8(&bytes)?.contains(":30023997}"));
    Ok(())
}

#[test]
fn should_refuse_unsorted_duplicate_and_plan_out_of_bound_coordinates() -> Result<(), Box<dyn Error>>
{
    // Given: repeated, descending, and syntactically valid but plan-external coordinates.
    let duplicate = vec![
        NeuronResetGenerationEntry::new(0, 1, 1)?,
        NeuronResetGenerationEntry::new(0, 1, 2)?,
    ];
    let descending = vec![
        NeuronResetGenerationEntry::new(1, 0, 1)?,
        NeuronResetGenerationEntry::new(0, 2, 1)?,
    ];
    let outside = NeuronResetGenerationLedger::new(
        INITIALIZATION_SHA256,
        vec![NeuronResetGenerationEntry::new(2, 0, 1)?],
    )?;

    // When: values are constructed or validated against the exact two-block plan.
    let repeated = NeuronResetGenerationLedger::new(INITIALIZATION_SHA256, duplicate);
    let reversed = NeuronResetGenerationLedger::new(INITIALIZATION_SHA256, descending);
    let persisted = encode_ledger(&two_block_plan()?, &outside);

    // Then: every noncanonical or out-of-plan ledger is refused as a whole.
    assert_eq!(
        repeated,
        Err(NeuronResetGenerationLedgerError::InvalidLedger)
    );
    assert_eq!(
        reversed,
        Err(NeuronResetGenerationLedgerError::InvalidLedger)
    );
    assert!(matches!(
        persisted,
        Err(OptimizerStateCodecError::InvalidNeuronResetLedger)
    ));
    Ok(())
}

#[test]
fn should_refuse_noncanonical_coordinate_decimal_after_complete_authentication()
-> Result<(), Box<dyn Error>> {
    // Given: canonical multi-entry bytes changed to a leading-zero coordinate and reidentified.
    let plan = two_block_plan()?;
    let ledger = NeuronResetGenerationLedger::new(
        INITIALIZATION_SHA256,
        vec![NeuronResetGenerationEntry::new(0, 2, 1)?],
    )?;
    let mut bytes = encode_ledger(&plan, &ledger)?;
    let marker = bytes
        .windows(b"\"block_number\":\"0\"".len())
        .position(|part| part == b"\"block_number\":\"0\"")
        .ok_or("missing coordinate")?;
    bytes.insert(marker + b"\"block_number\":\"".len(), b'0');
    let identity = PayloadIdentity::from_bytes(&bytes)?;

    // When: strict decoding follows successful exact count and digest authentication.
    let observed = decode_ledger(&plan, &bytes, &identity);

    // Then: canonical unsigned-decimal grammar refuses the whole ledger.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::InvalidNeuronResetLedger)
    ));
    Ok(())
}

#[rstest]
#[case::zero(0, OptimizerStateCodecError::PayloadExtentOutOfBounds)]
#[case::wrong_count(1, OptimizerStateCodecError::DescriptorByteCountMismatch { declared: 1, actual: 509 })]
fn should_refuse_descriptor_extent_authority_before_parsing(
    #[case] declared: u64,
    #[case] expected: OptimizerStateCodecError,
) -> Result<(), Box<dyn Error>> {
    // Given: valid three-member bytes and an invalid external descriptor extent authority.
    let fixture = adam_fixture()?;

    // When: load authenticates the descriptor boundary before its JSON grammar.
    let observed = load_state(
        &fixture.bindings()?,
        &fixture.dump,
        declared,
        &sha256_hex(fixture.dump.descriptor_bytes()),
        &initialization_record(&fixture.plan)?,
    );

    // Then: the exact extent refusal is returned without a composite candidate.
    let expected = match expected {
        OptimizerStateCodecError::DescriptorByteCountMismatch { declared, .. } => {
            OptimizerStateCodecError::DescriptorByteCountMismatch {
                declared,
                actual: fixture.dump.descriptor_bytes().len() as u64,
            }
        }
        other => other,
    };
    assert!(matches!(observed, Err(error) if error == expected));
    Ok(())
}

#[test]
fn should_refuse_canonical_descriptor_whitespace_under_a_new_valid_identity()
-> Result<(), Box<dyn Error>> {
    // Given: a descriptor with forbidden whitespace and a matching new external identity.
    let fixture = adam_fixture()?;
    let mut bytes = fixture.dump.descriptor_bytes().to_vec();
    bytes.insert(1, b' ');
    let payloads = OptimizerStateArtifactPayloads::capture(
        &bytes,
        fixture.dump.state_tensorpack_bytes(),
        fixture.dump.neuron_reset_generation_ledger_bytes(),
    )?;

    // When: load authenticates and then parses the modified descriptor.
    let observed = load_state(
        &fixture.bindings()?,
        &payloads,
        u64::try_from(bytes.len())?,
        &sha256_hex(&bytes),
        &initialization_record(&fixture.plan)?,
    );

    // Then: the exact closed canonical descriptor grammar refuses atomically.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::InvalidDescriptor)
    ));
    Ok(())
}

#[rstest]
#[case::state("state")]
#[case::ledger("ledger")]
fn should_refuse_forged_member_extent_at_its_named_boundary(
    #[case] role: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one descriptor member identity whose byte count is forged by one.
    let fixture = adam_fixture()?;
    let original = descriptor(&fixture.dump)?;
    let changed = OptimizerStateArtifact::new(
        original.configuration_sha256(),
        original.optimizer_state_compatibility().clone(),
        original.optimizer_variant(),
        original.parameter_generation_id(),
        if role == "state" {
            PayloadIdentity::new(
                original.state_tensorpack().byte_count() + 1,
                original.state_tensorpack().sha256(),
            )?
        } else {
            original.state_tensorpack().clone()
        },
        if role == "ledger" {
            PayloadIdentity::new(
                original.neuron_reset_generation_ledger().byte_count() + 1,
                original.neuron_reset_generation_ledger().sha256(),
            )?
        } else {
            original.neuron_reset_generation_ledger().clone()
        },
    )?;
    let payloads = payloads_with_descriptor(&fixture.dump, &changed)?;

    // When: load checks both descriptor-owned member extents before decoding either member.
    let observed = load_exact(&fixture.bindings()?, &payloads);

    // Then: the forged named member refuses the complete adoption candidate.
    assert!(matches!(
        (role, observed),
        (
            "state",
            Err(OptimizerStateCodecError::StateTensorPackByteCountMismatch { .. })
        ) | (
            "ledger",
            Err(OptimizerStateCodecError::NeuronResetLedgerByteCountMismatch { .. })
        )
    ));
    Ok(())
}

#[test]
fn should_refuse_forged_ledger_digest_before_state_authentication() -> Result<(), Box<dyn Error>> {
    // Given: a valid artifact whose descriptor carries a same-extent forged ledger digest.
    let fixture = adam_fixture()?;
    let original = descriptor(&fixture.dump)?;
    let changed = OptimizerStateArtifact::new(
        original.configuration_sha256(),
        original.optimizer_state_compatibility().clone(),
        original.optimizer_variant(),
        original.parameter_generation_id(),
        original.state_tensorpack().clone(),
        PayloadIdentity::new(
            original.neuron_reset_generation_ledger().byte_count(),
            "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
        )?,
    )?;
    let payloads = payloads_with_descriptor(&fixture.dump, &changed)?;

    // When: load authenticates contained payload identities in frozen order.
    let observed = load_exact(&fixture.bindings()?, &payloads);

    // Then: the ledger digest refuses before state authentication or publication.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::NeuronResetLedgerAuthenticationFailed)
    ));
    Ok(())
}

#[test]
fn should_persist_nonempty_ledger_with_state_as_one_atomic_candidate() -> Result<(), Box<dyn Error>>
{
    // Given: one fresh state and one maximum-domain ledger entry within the same plan.
    let plan = two_block_plan()?;
    let source = super::persistence_test_support::StableParameterSource::new(&plan)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;
    let ledger = NeuronResetGenerationLedger::new(
        INITIALIZATION_SHA256,
        vec![NeuronResetGenerationEntry::new(
            1,
            2,
            MAXIMUM_NEURON_RESET_GENERATION,
        )?],
    )?;
    let ledger = NeuronResetGenerationLedger::new(
        &initialization_record(&plan)?.sha256()?,
        ledger.entries().to_vec(),
    )?;
    let exact = OptimizerStateAndLedger::new(fresh_state(&plan, &configuration, &source)?, ledger);

    // When: dump and load authenticate all three members together.
    let live_bindings = bindings(&plan, &configuration, &source)?;
    let payloads = dump_state(&live_bindings, &exact, &initialization_record(&plan)?)?;
    let loaded = load_exact(&live_bindings, &payloads)?;

    // Then: reset continuity is preserved exactly beside an independently decoded state.
    assert_eq!(
        loaded.neuron_reset_generation_ledger(),
        exact.neuron_reset_generation_ledger()
    );
    assert_eq!(
        loaded.optimizer_state().parameter_generation_id(),
        exact.optimizer_state().parameter_generation_id()
    );
    Ok(())
}

fn two_block_plan() -> Result<ParameterShapePlan, Box<dyn Error>> {
    let model = model_configuration(2, 2, 3, 2, 2, false)?;
    Ok(ParameterShapePlan::new(&model))
}
