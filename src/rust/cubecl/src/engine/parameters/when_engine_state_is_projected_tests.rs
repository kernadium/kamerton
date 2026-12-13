//! Behavior and known-answer tests for rust_cubecl checkpoint projection and adoption.

use std::error::Error;

use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
    tensorpack_sha256,
};

use super::test_support::{configuration, constant_engine};
use super::{
    CubeClEngineStateArtifact, CubeClEngineStateError, CubeClGraphBackwardError, CubeClGraphTarget,
    backward, dump_state, forward, load_state,
};

const KNOWN_CHECKPOINT_SHA256: &str =
    "079f0f06fb6a8feb2609ebcdf627dadd43b034f03522d388e85a18d252409ce4";
const KNOWN_GENERATION: &str = "1f69f8621dda0674d23c2744f015ee4dd385b142915957d4fab74f639f6d392e";
const KNOWN_CHECKPOINT_HEX: &str = concat!(
    "6b616d6572746f6e5f74706b0000000001000000080000004000000000000000",
    "26000102000000000100000000000000040000000000000021f2229700000000",
    "01000000000000000100000000000000626c6f636b732e30303030303030302e",
    "646f776e5f70726f6a656374696f6e2e77656967687400000000000000000000",
    "0000003f26000102000000000100000000000000040000000000000021f22297",
    "0000000001000000000000000100000000000000626c6f636b732e3030303030",
    "3030302e676174655f70726f6a656374696f6e2e776569676874000000000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000003f2300010100000000010000000000000004000000000000006a6aa1ac",
    "000000000100000000000000626c6f636b732e30303030303030302e6e6f726d",
    "616c697a6174696f6e5f7363616c650000000000000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000803f24000102000000000100000000000000040000000000000021f22297",
    "0000000001000000000000000100000000000000626c6f636b732e3030303030",
    "3030302e75705f70726f6a656374696f6e2e7765696768740000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000003f2700010100000000010000000000000004000000000000006a6aa1ac",
    "00000000010000000000000066696e616c5f6e6f726d616c697a6174696f6e2e",
    "6e6f726d616c697a6174696f6e5f7363616c6500000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000803f17000102000000000100000000000000040000000000000021f22297",
    "0000000001000000000000000100000000000000696e7075745f70726f6a6563",
    "74696f6e2e776569676874000000000000000000000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000003f160001010000000001000000000000000400000000000000dcd91e36",
    "0000000001000000000000006f75747075745f70726f6a656374696f6e2e6269",
    "6173000000000000000000000000000000000000000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "000080be18000102000000000100000000000000040000000000000021f22297",
    "00000000010000000000000001000000000000006f75747075745f70726f6a65",
    "6374696f6e2e7765696768740000000000000000000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000003f",
);

#[test]
fn should_match_independent_wire_when_checkpoint_is_materialized() -> Result<(), Box<dyn Error>> {
    // Given: a one-block registry with independently specified binary32 values.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let engine = constant_engine(&configuration, 0.5, -0.25)?;
    let expected_bytes = decode_hex(KNOWN_CHECKPOINT_HEX)?;

    // When: rust_cubecl explicitly materializes and fully rereads its complete checkpoint.
    let observed = dump_state(&engine)?;

    // Then: every header, record, ordering, padding, checksum, payload, and identity byte matches.
    assert_eq!(observed.bytes(), expected_bytes);
    assert_eq!(observed.artifact().byte_count(), 1_028);
    assert_eq!(observed.artifact().sha256(), KNOWN_CHECKPOINT_SHA256);
    assert_eq!(
        observed.artifact().parameter_generation_id().as_str(),
        KNOWN_GENERATION
    );
    Ok(())
}

#[test]
fn should_adopt_complete_generation_and_invalidate_old_cache_when_checkpoint_authenticates()
-> Result<(), Box<dyn Error>> {
    // Given: distinct same-shape source and target engines with live target forward authority.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let source = constant_engine(&configuration, 0.5, -0.25)?;
    let mut target = constant_engine(&configuration, -0.5, 0.25)?;
    let input_shape = TensorShape::new(&[1, 1])?;
    let _old_forward = forward(
        &mut target,
        *configuration.workload_configuration().ok_or("workload")?,
        &input_shape,
        &[0.25],
        "checkpoint-old-cache",
    )?;
    let source_dump = dump_state(&source)?;

    // When: target authenticates, uploads, synchronizes, and adopts the candidate generation.
    load_state(&mut target, source_dump.bytes(), source_dump.artifact())?;
    let round_trip = dump_state(&target)?;

    // Then: the whole source generation is present and both prior execution authorities are gone.
    assert_eq!(round_trip, source_dump);
    assert!(target.activation_cache().is_none());
    assert!(target.forward_state.is_none());
    Ok(())
}

#[test]
fn should_invalidate_old_cache_when_loaded_generation_is_unchanged() -> Result<(), Box<dyn Error>> {
    // Given: one live engine, its own checkpoint, and a newer forward authority.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let mut engine = constant_engine(&configuration, 0.5, -0.25)?;
    let dump = dump_state(&engine)?;
    let input_shape = TensorShape::new(&[1, 1])?;
    let old_forward = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &input_shape,
        &[0.25],
        "same-generation-cache",
    )?;

    // When: the exact same parameter generation is successfully loaded.
    load_state(&mut engine, dump.bytes(), dump.artifact())?;

    // Then: cache invalidation follows the adoption event rather than identity inequality.
    assert_eq!(
        engine.parameter_generation_id(),
        dump.artifact().parameter_generation_id()
    );
    assert!(engine.activation_cache().is_none());
    assert!(engine.forward_state.is_none());
    let target_shape = TensorShape::new(&[1, 1])?;
    assert!(matches!(
        backward(
            &mut engine,
            &old_forward,
            &CubeClGraphTarget::MeanSquaredError {
                shape: &target_shape,
                values: &[0.0],
            },
            "same-generation-cache",
        ),
        Err(CubeClGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    Ok(())
}

#[test]
fn should_preserve_engine_and_cache_when_candidate_generation_does_not_authenticate()
-> Result<(), Box<dyn Error>> {
    // Given: a live target and canonical state bytes whose finite payload no longer matches the
    // declared generation.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let mut engine = constant_engine(&configuration, 0.5, -0.25)?;
    let input_shape = TensorShape::new(&[1, 1])?;
    let _old_forward = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &input_shape,
        &[0.25],
        "refused-generation",
    )?;
    let dump = dump_state(&constant_engine(&configuration, -0.5, 0.25)?)?;
    let mut records = decoded_records(&dump)?;
    replace_payload(&mut records, 0, 0.75_f32.to_le_bytes().to_vec())?;
    let bytes = encode_tensorpack(records)?;
    let artifact = artifact_for(&bytes, &dump)?;
    let old_generation = engine.parameter_generation_id().clone();

    // When: all wire and inventory checks pass but independent generation authentication fails.
    let observed = load_state(&mut engine, &bytes, &artifact);

    // Then: no candidate allocation is adopted and the complete old forward authority survives.
    assert_eq!(
        observed,
        Err(CubeClEngineStateError::ParameterGenerationMismatch)
    );
    assert_eq!(engine.parameter_generation_id(), &old_generation);
    assert!(engine.activation_cache().is_some());
    assert!(engine.forward_state.is_some());
    Ok(())
}

#[test]
fn should_preserve_engine_when_declared_extent_refuses_before_digest() -> Result<(), Box<dyn Error>>
{
    // Given: valid state bytes whose artifact carries both a wrong extent and a wrong digest.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let mut engine = constant_engine(&configuration, 0.5, -0.25)?;
    let input_shape = TensorShape::new(&[1, 1])?;
    let _old_forward = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &input_shape,
        &[0.25],
        "refused-artifact",
    )?;
    let dump = dump_state(&engine)?;
    let artifact = CubeClEngineStateArtifact::new(
        dump.artifact().byte_count() + 1,
        "0".repeat(64),
        dump.artifact().parameter_generation_id().clone(),
        dump.artifact().parameter_fingerprint().clone(),
    )?;
    let old_generation = engine.parameter_generation_id().clone();

    // When: load evaluates the authenticated checkpoint boundary in its fixed refusal order.
    let observed = load_state(&mut engine, dump.bytes(), &artifact);

    // Then: extent wins before digest and no live registry or cache authority changes.
    assert_eq!(
        observed,
        Err(CubeClEngineStateError::ArtifactByteCountMismatch {
            declared: artifact.byte_count(),
            actual: dump.artifact().byte_count(),
        })
    );
    assert_eq!(engine.parameter_generation_id(), &old_generation);
    assert!(engine.activation_cache().is_some());
    assert!(engine.forward_state.is_some());
    Ok(())
}

#[test]
fn should_preserve_engine_when_shape_or_data_type_disagrees_with_inventory()
-> Result<(), Box<dyn Error>> {
    // Given: a live engine and two separately authenticated canonical files with one wrong field.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let mut engine = constant_engine(&configuration, 0.5, -0.25)?;
    let dump = dump_state(&engine)?;
    let mut wrong_data_type = decoded_records(&dump)?;
    replace_record(
        &mut wrong_data_type,
        0,
        ElementDataType::Unsigned32,
        vec![1, 1],
    )?;
    let mut wrong_shape = decoded_records(&dump)?;
    replace_record(&mut wrong_shape, 0, ElementDataType::Binary32, vec![1])?;
    let candidates = [
        encode_tensorpack(wrong_data_type)?,
        encode_tensorpack(wrong_shape)?,
    ];
    let old_generation = engine.parameter_generation_id().clone();

    // When: each exact dtype or shape mismatch is offered for load.
    let mut observed = Vec::new();
    for bytes in candidates {
        let artifact = artifact_for(&bytes, &dump)?;
        observed.push(load_state(&mut engine, &bytes, &artifact));
    }

    // Then: both refuse before upload and the live owner keeps its generation.
    assert_eq!(
        observed,
        [
            Err(CubeClEngineStateError::ParameterInventoryMismatch),
            Err(CubeClEngineStateError::ParameterInventoryMismatch),
        ]
    );
    assert_eq!(engine.parameter_generation_id(), &old_generation);
    Ok(())
}

#[test]
fn should_publish_no_dump_when_live_inventory_disagrees_with_configuration()
-> Result<(), Box<dyn Error>> {
    // Given: a test-only malformed owner whose retained model demands a different output extent.
    let admitted = configuration(1, 1, 1, 1, 1, true)?;
    let mismatched = configuration(1, 1, 1, 1, 2, true)?;
    let mut engine = constant_engine(&admitted, 0.5, -0.25)?;
    engine.model_configuration = *mismatched.model_configuration();

    // When: dump preflights the complete inventory before materializing any returned artifact.
    let observed = dump_state(&engine);

    // Then: the only public result is a typed refusal; no partial byte container exists.
    assert_eq!(
        observed,
        Err(CubeClEngineStateError::ParameterInventoryMismatch)
    );
    Ok(())
}

fn decoded_records(
    dump: &super::CubeClEngineStateDump,
) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(decode_tensorpack(
        dump.bytes(),
        dump.artifact().sha256(),
        TensorPackResourceBudget::new(u64::MAX, u32::MAX, u64::MAX),
    )?)
}

fn artifact_for(
    bytes: &[u8],
    source: &super::CubeClEngineStateDump,
) -> Result<CubeClEngineStateArtifact, Box<dyn Error>> {
    Ok(CubeClEngineStateArtifact::new(
        u64::try_from(bytes.len())?,
        tensorpack_sha256(bytes),
        source.artifact().parameter_generation_id().clone(),
        source.artifact().parameter_fingerprint().clone(),
    )?)
}

fn replace_payload(
    records: &mut [TensorRecord],
    index: usize,
    payload: Vec<u8>,
) -> Result<(), Box<dyn Error>> {
    let record = records.get(index).ok_or("missing checkpoint record")?;
    let replacement = TensorRecord::new(
        TensorName::parse(record.name().as_str())?,
        record.data_type(),
        record.dimensions().to_vec(),
        payload,
    )?;
    records[index] = replacement;
    Ok(())
}

fn replace_record(
    records: &mut [TensorRecord],
    index: usize,
    data_type: ElementDataType,
    dimensions: Vec<u64>,
) -> Result<(), Box<dyn Error>> {
    let record = records.get(index).ok_or("missing checkpoint record")?;
    let replacement = TensorRecord::new(
        TensorName::parse(record.name().as_str())?,
        data_type,
        dimensions,
        record.payload().to_vec(),
    )?;
    records[index] = replacement;
    Ok(())
}

fn decode_hex(value: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let (pairs, remainder) = value.as_bytes().as_chunks::<2>();
    if !remainder.is_empty() {
        return Err("odd checkpoint hex extent".into());
    }
    let mut decoded = Vec::new();
    decoded.try_reserve_exact(pairs.len())?;
    for pair in pairs {
        decoded.push((hex_nibble(pair[0])? << 4) | hex_nibble(pair[1])?);
    }
    Ok(decoded)
}

const fn hex_nibble(value: u8) -> Result<u8, &'static str> {
    match value {
        b'0'..=b'9' => Ok(value - b'0'),
        b'a'..=b'f' => Ok(value - b'a' + 10),
        _ => Err("checkpoint hex contains a non-lowercase digit"),
    }
}
