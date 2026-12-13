//! Physical upload, canonical artifact, and failure-atomic tests for optimizer-state loading.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::OptimizerVariant;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

use super::{InitializedCubeClEngine, initialize};
use crate::optimizer::load_test_support::{
    OptimizerStateLoadFixture, load_fixture, training_configuration,
};
use crate::optimizer::{
    OptimizerMomentState, OptimizerStateLoadError, OptimizerStateTensor,
    load_state as load_optimizer_state,
};
use crate::{CubeClOptimizerAllocation, CubeClOptimizerAllocationPort, CubeClOptimizerState};

const LEDGER_SHA256: &str = "81dd14e70bb5cb6a3954159df1d1cf13764d04ccfb150a3ce8c344a7bdc235f8";

#[test]
fn should_match_retained_known_answers_when_cpu_loads_both_variants() -> Result<(), Box<dyn Error>>
{
    // Given: CubeCL's deterministic CPU comparison device.
    // When: both optimizer variants authenticate, upload, synchronize, and read back.
    exercise_load(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
        2_512,
        "c12ca3f0177feb4c22f9a033167112f2e3d94407faa8f649a7deceead39c3f5c",
    )?;
    let observed = exercise_load(
        &cubecl::Device::Cpu(CpuDevice),
        64,
        64,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        49_408,
        "c0b2099b004d55cc87aca5bc2f0d6c12391a769ea2a759d26c382674357114da",
    );

    // Then: both complete resident states match the retained independent artifact bytes.
    observed
}

#[cfg(feature = "hip")]
#[test]
fn should_match_retained_known_answers_when_hip_loads_both_variants() -> Result<(), Box<dyn Error>>
{
    use cubecl::hip::AmdDevice;

    // Given: the selected physical AMD device through CubeCL HIP.
    // When: both optimizer variants authenticate, upload, synchronize, and read back.
    exercise_load(
        &cubecl::Device::Hip(AmdDevice::default()),
        2,
        3,
        OptimizerVariant::AdamW32,
        2_512,
        "c12ca3f0177feb4c22f9a033167112f2e3d94407faa8f649a7deceead39c3f5c",
    )?;
    exercise_load(
        &cubecl::Device::Hip(AmdDevice::default()),
        64,
        64,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        49_408,
        "c0b2099b004d55cc87aca5bc2f0d6c12391a769ea2a759d26c382674357114da",
    )?;
    let observed = exercise_member_failure(&cubecl::Device::Hip(AmdDevice::default()));

    // Then: both states match retained bytes and a physical late refusal preserves prior state.
    observed
}

#[test]
fn should_preserve_prior_state_when_authenticated_members_are_invalid() -> Result<(), Box<dyn Error>>
{
    // Given: CubeCL's CPU comparison device with one live optimizer state.
    // When: authenticated trailing state and ledger artifacts are loaded independently.
    let observed = exercise_member_failure(&cubecl::Device::Cpu(CpuDevice));

    // Then: each refusal preserves the complete prior resident state.
    observed
}

fn exercise_member_failure(device: &cubecl::Device) -> Result<(), Box<dyn Error>> {
    let configuration = training_configuration(2, 3, OptimizerVariant::AdamW32)?;
    let engine = initialize(
        device,
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or("missing optimizer")?;
    let port = CubeClOptimizerAllocationPort::new(&engine);
    let prior = crate::optimizer::create_state(
        optimizer,
        configuration.model_configuration(),
        engine.parameter_registry(),
        &port,
    )?;
    let before = resident_bytes(&engine, &prior)?;
    let fixture = load_fixture(&configuration, engine.parameter_generation_id().as_str())?;

    // When: each complete malformed member is authenticated before its exact grammar is parsed.
    let mut trailing_state = fixture.clone();
    let mut state = trailing_state.state_bytes.clone();
    state[20..24].copy_from_slice(&0_u32.to_le_bytes());
    trailing_state.replace_state(state)?;
    let state_result = load_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        trailing_state.artifacts()?,
        &port,
    );
    let mut trailing_ledger = fixture;
    let mut ledger = trailing_ledger.ledger_bytes.clone();
    ledger.push(b' ');
    trailing_ledger.replace_ledger(ledger)?;
    let ledger_result = load_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        trailing_ledger.artifacts()?,
        &port,
    );

    // Then: neither refused transaction can replace or mutate the prior resident owner.
    assert!(matches!(
        state_result,
        Err(OptimizerStateLoadError::TensorPack(_))
    ));
    assert_eq!(
        ledger_result.err(),
        Some(OptimizerStateLoadError::InvalidLedger)
    );
    assert_eq!(resident_bytes(&engine, &prior)?, before);
    Ok(())
}

#[test]
fn should_check_outer_authority_before_decoding_malformed_state() -> Result<(), Box<dyn Error>> {
    // Given: malformed state bytes nested under each independently wrong outer binding.
    let configuration = training_configuration(2, 3, OptimizerVariant::AdamW32)?;
    let engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let port = CubeClOptimizerAllocationPort::new(&engine);
    let base = load_fixture(&configuration, engine.parameter_generation_id().as_str())?;
    for (configuration_sha, variant, generation, expected) in [
        (
            configuration.configuration_sha256(),
            OptimizerVariant::HybridBlockwiseAdamW8Bit,
            engine.parameter_generation_id().as_str(),
            OptimizerStateLoadError::InvalidDescriptor,
        ),
        (
            configuration.configuration_sha256(),
            OptimizerVariant::AdamW32,
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
            OptimizerStateLoadError::ParameterGenerationMismatch,
        ),
    ] {
        let mut fixture = base.clone();
        fixture.state_bytes[0] ^= 0xff;
        fixture.replace_outer_authority(configuration_sha, variant, generation)?;

        // When: the candidate is loaded against the live engine authorities.
        let observed = load_optimizer_state(
            &configuration,
            engine.parameter_registry(),
            fixture.artifacts()?,
            &port,
        );

        // Then: the named outer refusal wins before malformed contained bytes are decoded.
        assert_eq!(observed.err(), Some(expected));
    }
    Ok(())
}

#[test]
fn should_refuse_each_noncanonical_q8_block_without_replacing_prior_state()
-> Result<(), Box<dyn Error>> {
    // Given: one live hybrid state and the retained canonical hybrid artifact.
    let configuration = training_configuration(64, 64, OptimizerVariant::HybridBlockwiseAdamW8Bit)?;
    let engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or("missing optimizer")?;
    let port = CubeClOptimizerAllocationPort::new(&engine);
    let prior = crate::optimizer::create_state(
        optimizer,
        configuration.model_configuration(),
        engine.parameter_registry(),
        &port,
    )?;
    let before = resident_bytes(&engine, &prior)?;
    let base = load_fixture(&configuration, engine.parameter_generation_id().as_str())?;

    // When: each zero-code, endpoint, or negative-zero-scale violation is loaded.
    for fault in [Q8Fault::ZeroCode, Q8Fault::Endpoint, Q8Fault::NegativeZero] {
        let mut fixture = base.clone();
        fixture.replace_state(mutate_q8(&fixture.state_bytes, fault)?)?;
        let observed = load_optimizer_state(
            &configuration,
            engine.parameter_registry(),
            fixture.artifacts()?,
            &port,
        );
        assert_eq!(
            observed.err(),
            Some(OptimizerStateLoadError::InvalidStateValue)
        );
        assert_eq!(resident_bytes(&engine, &prior)?, before);
    }
    // Then: every malformed q8 block was refused and the prior owner stayed byte-identical.
    Ok(())
}

fn exercise_load(
    device: &cubecl::Device,
    width: i32,
    intermediate_width: i32,
    variant: OptimizerVariant,
    expected_state_byte_count: usize,
    expected_state_sha256: &str,
) -> Result<(), Box<dyn Error>> {
    let (configuration, engine, mut fixture) =
        super::optimizer_reset_test_support::initialized_load_fixture(
            device,
            width,
            intermediate_width,
            variant,
        )?;
    assert_eq!(fixture.state_bytes.len(), expected_state_byte_count);
    assert_eq!(sha256_hex(&fixture.state_bytes), expected_state_sha256);
    assert_eq!(fixture.ledger_bytes.len(), 198);
    assert_eq!(sha256_hex(&fixture.ledger_bytes), LEDGER_SHA256);
    fixture.make_nonzero()?;
    let port = CubeClOptimizerAllocationPort::new(&engine);
    let candidate = load_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        fixture.artifacts()?,
        &port,
    )?;
    assert_eq!(candidate.optimizer_state().optimizer_variant(), variant);
    assert_eq!(
        candidate.optimizer_state().parameter_generation_id(),
        engine.parameter_generation_id().as_str()
    );
    assert_eq!(
        candidate
            .neuron_reset_ledger()
            .initialization_event_identity_sha256(),
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    );
    let entries = candidate.neuron_reset_ledger().entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].block_number(), 0);
    assert_eq!(entries[0].intermediate_index(), 0);
    assert_eq!(entries[0].neuron_reset_generation(), 1);
    assert_resident_matches(&engine, candidate.optimizer_state(), &fixture)
}

pub(super) fn assert_resident_matches(
    engine: &InitializedCubeClEngine,
    state: &CubeClOptimizerState,
    fixture: &OptimizerStateLoadFixture,
) -> Result<(), Box<dyn Error>> {
    let records = decoded_records(&fixture.state_bytes)?;
    for parameter in state.parameter_states() {
        assert_moment(engine, parameter.first_moment(), &records)?;
        assert_moment(engine, parameter.second_moment(), &records)?;
    }
    for tensor in [
        state.cohort_ages().first_beta_product(),
        state.cohort_ages().second_beta_product(),
        state.cohort_ages().update_count(),
    ] {
        assert_tensor(engine, tensor, &records)?;
    }
    Ok(())
}

fn assert_moment(
    engine: &InitializedCubeClEngine,
    moment: &OptimizerMomentState<CubeClOptimizerAllocation>,
    records: &[TensorRecord],
) -> Result<(), Box<dyn Error>> {
    if let Some(tensor) = moment.binary32() {
        return assert_tensor(engine, tensor, records);
    }
    let state = moment.blockwise_q8().ok_or("missing q8 state")?;
    assert_tensor(engine, state.moment_code(), records)?;
    assert_tensor(engine, state.moment_scale(), records)
}

fn assert_tensor(
    engine: &InitializedCubeClEngine,
    tensor: &OptimizerStateTensor<CubeClOptimizerAllocation>,
    records: &[TensorRecord],
) -> Result<(), Box<dyn Error>> {
    let expected = records
        .iter()
        .find(|record| record.name().as_str() == tensor.descriptor().canonical_name())
        .ok_or("missing expected state record")?;
    let observed = engine
        .client()
        .read_one(tensor.allocation().tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    assert_eq!(&observed[..], expected.payload());
    Ok(())
}

fn resident_bytes(
    engine: &InitializedCubeClEngine,
    state: &CubeClOptimizerState,
) -> Result<Vec<Vec<u8>>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    for parameter in state.parameter_states() {
        append_moment_bytes(engine, parameter.first_moment(), &mut bytes)?;
        append_moment_bytes(engine, parameter.second_moment(), &mut bytes)?;
    }
    for tensor in [
        state.cohort_ages().first_beta_product(),
        state.cohort_ages().second_beta_product(),
        state.cohort_ages().update_count(),
    ] {
        bytes.push(read_tensor(engine, tensor)?);
    }
    Ok(bytes)
}

fn append_moment_bytes(
    engine: &InitializedCubeClEngine,
    moment: &OptimizerMomentState<CubeClOptimizerAllocation>,
    bytes: &mut Vec<Vec<u8>>,
) -> Result<(), Box<dyn Error>> {
    if let Some(tensor) = moment.binary32() {
        bytes.push(read_tensor(engine, tensor)?);
    } else {
        let state = moment.blockwise_q8().ok_or("missing q8 state")?;
        bytes.push(read_tensor(engine, state.moment_code())?);
        bytes.push(read_tensor(engine, state.moment_scale())?);
    }
    Ok(())
}

fn read_tensor(
    engine: &InitializedCubeClEngine,
    tensor: &OptimizerStateTensor<CubeClOptimizerAllocation>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes = engine
        .client()
        .read_one(tensor.allocation().tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    Ok(bytes.to_vec())
}

fn decoded_records(bytes: &[u8]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(u64::MAX, u32::MAX, u64::MAX),
    )?)
}

#[derive(Clone, Copy)]
enum Q8Fault {
    ZeroCode,
    Endpoint,
    NegativeZero,
}

fn mutate_q8(bytes: &[u8], fault: Q8Fault) -> Result<Vec<u8>, Box<dyn Error>> {
    const CODE: &str = "input_projection.weight.first_moment.moment_code";
    const SCALE: &str = "input_projection.weight.first_moment.moment_scale";
    let mut mutated = Vec::new();
    for record in decoded_records(bytes)? {
        let mut payload = record.payload().to_vec();
        if record.name().as_str() == CODE {
            payload[0] = match fault {
                // Signed zero code 128 is rejected; only 127 is valid in a zero block.
                Q8Fault::ZeroCode => 128,
                Q8Fault::Endpoint | Q8Fault::NegativeZero => payload[0],
            };
        }
        if record.name().as_str() == SCALE {
            let bits = match fault {
                Q8Fault::Endpoint => 1.0_f32.to_bits(),
                Q8Fault::NegativeZero => (-0.0_f32).to_bits(),
                Q8Fault::ZeroCode => u32::from_le_bytes(payload[..4].try_into()?),
            };
            payload[..4].copy_from_slice(&bits.to_le_bytes());
        }
        mutated.push(TensorRecord::new(
            TensorName::parse(record.name().as_str())?,
            record.data_type(),
            record.dimensions().to_vec(),
            payload,
        )?);
    }
    Ok(encode_tensorpack(mutated)?)
}
