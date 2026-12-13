//! Focused behavior contracts for authenticated optimizer-state persistence.

use super::persistence_test_support::initialization_record;
use std::error::Error;

use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use rstest::rstest;

use super::persistence_test_support::{
    GENERATION_ONE, Q8StateFault, RecordMutation, StableParameterSource, adam_fixture,
    adam_state_with_nonfinite_tail, binary32_first, binary32_second, bindings, candidate,
    descriptor, fresh_state, hybrid_fixture, load_exact, mutate_q8_bytes, mutate_record,
    optimizer_configuration, payloads_with_descriptor, payloads_with_ledger, payloads_with_state,
};
use super::{
    OptimizerStateArtifact, OptimizerStateArtifactPayloads, OptimizerStateCodecError,
    OptimizerStateError, dump_state, load_state,
};
use crate::configuration::{OptimizerVariant, ParameterShapePlan};
use crate::test_support::model_configuration;

#[rstest]
#[case::adamw32(
    2,
    OptimizerVariant::AdamW32,
    2_512,
    "c12ca3f0177feb4c22f9a033167112f2e3d94407faa8f649a7deceead39c3f5c"
)]
#[case::hybrid_blockwise(
    64,
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    49_408,
    "c0b2099b004d55cc87aca5bc2f0d6c12391a769ea2a759d26c382674357114da"
)]
fn should_preserve_state_known_answers_and_bind_ordinary_initialization_lineage(
    #[case] width: i32,
    #[case] variant: OptimizerVariant,
    #[case] state_count: u64,
    #[case] state_sha256: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the exact fresh state, root ledger, and authorities used by the .NET fixtures.
    let model = model_configuration(
        width,
        width,
        if width == 2 { 3 } else { width },
        1,
        width,
        true,
    )?;
    let plan = ParameterShapePlan::new(&model);
    let source = StableParameterSource::new(&plan)?;
    let configuration = optimizer_configuration(variant)?;
    let exact_candidate = candidate(&plan, fresh_state(&plan, &configuration, &source)?)?;
    let live_bindings = bindings(&plan, &configuration, &source)?;

    // When: dump encodes and self-rereads the descriptor, TensorPack, and ledger.
    let observed = dump_state(
        &live_bindings,
        &exact_candidate,
        &initialization_record(&plan)?,
    )?;

    // Then: all independent canonical known-answer extents and digests match byte exactly.
    assert_eq!(
        u64::try_from(observed.state_tensorpack_bytes().len())?,
        state_count
    );
    assert_eq!(sha256_hex(observed.state_tensorpack_bytes()), state_sha256);
    assert_eq!(observed.neuron_reset_generation_ledger_bytes().len(), 198);
    let decoded = descriptor(&observed)?;
    assert_eq!(
        decoded.optimizer_state_compatibility(),
        live_bindings.optimizer_state_compatibility()
    );
    assert_eq!(
        decoded.configuration_sha256(),
        live_bindings.configuration_sha256()
    );
    let loaded = load_exact(&live_bindings, &observed)?;
    assert_eq!(
        loaded
            .neuron_reset_generation_ledger()
            .initialization_event_identity_sha256(),
        initialization_record(&plan)?.sha256()?
    );
    Ok(())
}

#[test]
fn should_round_trip_all_members_stably_into_independent_state_storage()
-> Result<(), Box<dyn Error>> {
    // Given: one authenticated state-and-ledger candidate and its first complete dump.
    let fixture = adam_fixture()?;
    let first = &fixture.dump;

    // When: load creates a private candidate and a second dump traverses the same boundary.
    let live_bindings = fixture.bindings()?;
    let loaded = load_exact(&live_bindings, first)?;
    let repeated = dump_state(
        &live_bindings,
        &loaded,
        &initialization_record(&fixture.plan)?,
    )?;

    // Then: all bytes are stable, the ledger survives, and state arrays never alias the source.
    assert_eq!(first, &repeated);
    assert_eq!(
        loaded.neuron_reset_generation_ledger(),
        fixture.candidate.neuron_reset_generation_ledger()
    );
    let source_first = binary32_first(fixture.candidate.optimizer_state(), 0)?;
    let loaded_first = binary32_first(loaded.optimizer_state(), 0)?;
    let loaded_second = binary32_second(loaded.optimizer_state(), 0)?;
    assert!(!std::ptr::eq(source_first, loaded_first));
    assert!(!std::ptr::eq(loaded_first, loaded_second));
    Ok(())
}

#[test]
fn should_refuse_parameter_generation_before_malformed_members_are_decoded()
-> Result<(), Box<dyn Error>> {
    // Given: malformed state bytes and an authenticated descriptor naming another generation.
    let fixture = adam_fixture()?;
    let original = descriptor(&fixture.dump)?;
    let changed = OptimizerStateArtifact::new(
        original.configuration_sha256(),
        original.optimizer_state_compatibility().clone(),
        original.optimizer_variant(),
        GENERATION_ONE,
        original.state_tensorpack().clone(),
        original.neuron_reset_generation_ledger().clone(),
    )?;
    let mut state = fixture.dump.state_tensorpack_bytes().to_vec();
    state[0] ^= 0xff;
    let payloads = OptimizerStateArtifactPayloads::capture(
        payloads_with_descriptor(&fixture.dump, &changed)?.descriptor_bytes(),
        &state,
        fixture.dump.neuron_reset_generation_ledger_bytes(),
    )?;
    // When: load authenticates current parameter-generation authority.
    let observed = load_exact(&fixture.bindings()?, &payloads);
    // Then: the named generation mismatch wins without state adoption.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::ParameterGenerationMismatch)
    ));
    Ok(())
}

#[test]
fn should_authenticate_descriptor_before_parsing_or_publication() -> Result<(), Box<dyn Error>> {
    // Given: one same-length descriptor corruption and its original external identity.
    let fixture = adam_fixture()?;
    let mut descriptor_bytes = fixture.dump.descriptor_bytes().to_vec();
    descriptor_bytes[32] ^= 1;
    let payloads = OptimizerStateArtifactPayloads::capture(
        &descriptor_bytes,
        fixture.dump.state_tensorpack_bytes(),
        fixture.dump.neuron_reset_generation_ledger_bytes(),
    )?;
    let expected_count = u64::try_from(fixture.dump.descriptor_bytes().len())?;
    let expected_sha = sha256_hex(fixture.dump.descriptor_bytes());

    // When: load receives the corrupted complete descriptor under the original authority.
    let observed = load_state(
        &fixture.bindings()?,
        &payloads,
        expected_count,
        &expected_sha,
        &initialization_record(&fixture.plan)?,
    );

    // Then: complete-file authentication refuses before parsing and no candidate is returned.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::DescriptorAuthenticationFailed)
    ));
    Ok(())
}

#[test]
fn should_authenticate_ledger_before_malformed_state_semantics() -> Result<(), Box<dyn Error>> {
    // Given: same-length corruptions in both contained members under the original descriptor.
    let fixture = adam_fixture()?;
    let mut state = fixture.dump.state_tensorpack_bytes().to_vec();
    let mut ledger = fixture.dump.neuron_reset_generation_ledger_bytes().to_vec();
    state[0] ^= 0xff;
    ledger[0] ^= 0xff;
    let payloads =
        OptimizerStateArtifactPayloads::capture(fixture.dump.descriptor_bytes(), &state, &ledger)?;

    // When: load prepares one complete private adoption candidate.
    let observed = load_exact(&fixture.bindings()?, &payloads);

    // Then: ledger complete-file authentication wins before TensorPack parsing.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::NeuronResetLedgerAuthenticationFailed)
    ));
    Ok(())
}

#[test]
fn should_refuse_named_member_transposition_at_the_extent_boundary() -> Result<(), Box<dyn Error>> {
    // Given: canonical state and ledger bytes supplied under the opposite named roles.
    let fixture = adam_fixture()?;
    let swapped = OptimizerStateArtifactPayloads::capture(
        fixture.dump.descriptor_bytes(),
        fixture.dump.neuron_reset_generation_ledger_bytes(),
        fixture.dump.state_tensorpack_bytes(),
    )?;

    // When: load checks named member extents before semantic decoding.
    let observed = load_exact(&fixture.bindings()?, &swapped);

    // Then: state-member extent mismatch refuses the complete candidate.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::StateTensorPackByteCountMismatch { .. })
    ));
    Ok(())
}

#[test]
fn should_refuse_noncanonical_ledger_after_its_descriptor_identity_authenticates()
-> Result<(), Box<dyn Error>> {
    // Given: an authenticated ledger whose empty array carries forbidden JSON whitespace.
    let fixture = adam_fixture()?;
    let wire = fixture.dump.neuron_reset_generation_ledger_bytes();
    let marker = wire
        .windows(2)
        .position(|part| part == b"[]")
        .ok_or("missing array")?;
    let mut malformed = wire.to_vec();
    malformed.insert(marker + 1, b' ');
    let payloads = payloads_with_ledger(&fixture.dump, &malformed)?;

    // When: load parses the exact closed ledger grammar after authenticating its new identity.
    let observed = load_exact(&fixture.bindings()?, &payloads);

    // Then: the noncanonical JSON refuses without publishing either state or ledger.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::InvalidNeuronResetLedger)
    ));
    Ok(())
}

#[rstest]
#[case::negative_second(
    "input_projection.weight.second_moment",
    RecordMutation::FirstBinary32Bits((-1.0_f32).to_bits()),
    OptimizerStateCodecError::InvalidStateValue
)]
#[case::nonfinite_age(
    "optimizer_state.second_beta_product",
    RecordMutation::FirstBinary32Bits(f32::NAN.to_bits()),
    OptimizerStateCodecError::NonFiniteStateValue
)]
#[case::negative_zero_age(
    "optimizer_state.first_beta_product",
    RecordMutation::FirstBinary32Bits((-0.0_f32).to_bits()),
    OptimizerStateCodecError::InvalidStateValue
)]
#[case::wrong_dtype(
    "input_projection.weight.first_moment",
    RecordMutation::DataType(ElementDataType::Unsigned32),
    OptimizerStateCodecError::StateInventoryMismatch
)]
fn should_publish_nothing_when_authenticated_state_semantics_are_invalid(
    #[case] record_name: &str,
    #[case] mutation: RecordMutation,
    #[case] expected: OptimizerStateCodecError,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated canonical members with one late state-record corruption.
    let fixture = adam_fixture()?;
    let state = mutate_record(fixture.dump.state_tensorpack_bytes(), record_name, mutation)?;
    let payloads = payloads_with_state(&fixture.dump, &state)?;

    // When: load validates the entire private candidate.
    let observed = load_exact(&fixture.bindings()?, &payloads);

    // Then: the exact state-domain refusal escapes without a partial composite.
    assert!(matches!(observed, Err(error) if error == expected));
    Ok(())
}

#[rstest]
#[case::zero_code(Q8StateFault::NoncanonicalZeroCode)]
#[case::endpoint(Q8StateFault::MissingNonzeroEndpoint)]
#[case::negative_zero(Q8StateFault::NegativeZeroScale)]
fn should_refuse_noncanonical_q8_blocks_atomically(
    #[case] fault: Q8StateFault,
) -> Result<(), Box<dyn Error>> {
    // Given: one authenticated hybrid artifact with a malformed first q8 block.
    let fixture = hybrid_fixture()?;
    let state = mutate_q8_bytes(fixture.dump.state_tensorpack_bytes(), fault)?;
    let payloads = payloads_with_state(&fixture.dump, &state)?;

    // When: load validates all q8 scale, zero-code, and endpoint laws.
    let observed = load_exact(&fixture.bindings()?, &payloads);

    // Then: the complete state-and-ledger candidate is refused.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::InvalidStateValue)
    ));
    Ok(())
}

#[test]
fn should_preserve_authenticated_state_when_negative_endpoint_decode_is_lossy()
-> Result<(), Box<dyn Error>> {
    // Given: a signed block with its required negative endpoint and the original unit absmax.
    let fixture = hybrid_fixture()?;
    let scaled = mutate_record(
        fixture.dump.state_tensorpack_bytes(),
        "input_projection.weight.first_moment.moment_scale",
        RecordMutation::FirstBinary32Bits(1.0_f32.to_bits()),
    )?;
    let state = mutate_record(
        &scaled,
        "input_projection.weight.first_moment.moment_code",
        RecordMutation::FirstByte(0),
    )?;
    let payloads = payloads_with_state(&fixture.dump, &state)?;

    // When: structural admission authenticates the source and dump serializes the loaded state.
    let live_bindings = fixture.bindings()?;
    let loaded = load_exact(&live_bindings, &payloads)?;
    let repeated = dump_state(
        &live_bindings,
        &loaded,
        &initialization_record(&fixture.plan)?,
    )?;

    // Then: no decoded-absmax or lossy re-encoding requirement changes the persisted source.
    assert_eq!(repeated, payloads);
    Ok(())
}

#[test]
fn should_publish_nothing_when_live_generation_changes_during_either_operation()
-> Result<(), Box<dyn Error>> {
    // Given: valid payloads and a live source that will change within each next authentication.
    let fixture = adam_fixture()?;
    let live_bindings = fixture.bindings()?;
    fixture.source.set_generation_unstable(true);

    // When: dump and load independently observe an in-operation generation transition.
    let dump_error = dump_state(
        &live_bindings,
        &fixture.candidate,
        &initialization_record(&fixture.plan)?,
    );
    fixture.source.set_generation_unstable(true);
    let load_error = load_exact(&live_bindings, &fixture.dump);

    // Then: both operations refuse atomically under the shared authority error.
    let expected = OptimizerStateCodecError::State(OptimizerStateError::ParameterSourceChanged);
    assert!(matches!(dump_error, Err(error) if error == expected));
    assert!(matches!(load_error, Err(error) if error == expected));
    Ok(())
}

#[test]
fn should_publish_no_artifact_when_dump_candidate_has_a_late_nonfinite_value()
-> Result<(), Box<dyn Error>> {
    // Given: a complete-shaped state whose final parameter contains a nonfinite moment.
    let model = model_configuration(2, 3, 4, 1, 2, true)?;
    let plan = ParameterShapePlan::new(&model);
    let source = StableParameterSource::new(&plan)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;
    let exact_candidate = candidate(&plan, adam_state_with_nonfinite_tail(&plan)?)?;

    // When: dump authenticates all semantic state before returning any members.
    let observed = dump_state(
        &bindings(&plan, &configuration, &source)?,
        &exact_candidate,
        &initialization_record(&plan)?,
    );

    // Then: finite refusal leaves the operation without a published artifact.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::NonFiniteStateValue)
    ));
    Ok(())
}

#[test]
fn should_capture_all_caller_owned_member_buffers_independently() -> Result<(), Box<dyn Error>> {
    // Given: mutable copies of three valid members and a capturing payload composite.
    let fixture = adam_fixture()?;
    let mut descriptor_bytes = fixture.dump.descriptor_bytes().to_vec();
    let mut state = fixture.dump.state_tensorpack_bytes().to_vec();
    let mut ledger = fixture.dump.neuron_reset_generation_ledger_bytes().to_vec();
    let captured = OptimizerStateArtifactPayloads::capture(&descriptor_bytes, &state, &ledger)?;

    // When: every caller-owned source buffer changes after capture.
    descriptor_bytes[0] ^= 0xff;
    state[0] ^= 0xff;
    ledger[0] ^= 0xff;
    let loaded = load_exact(&fixture.bindings()?, &captured)?;

    // Then: private captured bytes remain valid and produce the complete candidate.
    assert_eq!(
        loaded.optimizer_state().optimizer_variant(),
        OptimizerVariant::AdamW32
    );
    assert_eq!(captured, fixture.dump);
    Ok(())
}

#[test]
fn should_round_trip_optimizer_state_when_model_bounded_payload_exceeds_sixteen_mib()
-> Result<(), Box<dyn Error>> {
    // Given: one modest one-block model whose two FP32 moments exceed the old 16 MiB ceiling.
    let model = model_configuration(2, 512, 1370, 1, 1, false)?;
    let plan = ParameterShapePlan::new(&model);
    let source = StableParameterSource::new(&plan)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;
    let candidate = candidate(&plan, fresh_state(&plan, &configuration, &source)?)?;
    let bindings = bindings(&plan, &configuration, &source)?;
    let initialization = initialization_record(&plan)?;

    // When: ordinary dump and load use the shape-derived state resource budget.
    let dumped = dump_state(&bindings, &candidate, &initialization)?;
    let loaded = load_exact(&bindings, &dumped)?;
    let repeated = dump_state(&bindings, &loaded, &initialization)?;

    // Then: the state TensorPack exceeds 16 MiB and round-trips byte-identically.
    assert!(dumped.state_tensorpack_bytes().len() > 16 * 1024 * 1024);
    assert_eq!(dumped, repeated);
    Ok(())
}
