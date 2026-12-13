//! Exact checkpoint and failure-atomic rust_burn engine-state dump tests.

use std::error::Error;

use burn::tensor::Device;
use kamerton_configuration::{ParameterKind, ParameterShapePlan};
use kamerton_contracts::v1::ElementDataType;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
    tensorpack_sha256,
};

use super::registry::{BurnParameterRegistry, HostParameter};
use super::when_engine_initialization_is_exercised_tests::configuration_with_dimensions;
use super::{
    BurnEngineStateArtifact, BurnEngineStateError, BurnRuntimeRoute, InitializedBurnEngine,
    dump_state, load_state,
};
use crate::graph_support::cpu_autodiff_device;

const KNOWN_CHECKPOINT_SHA256: &str =
    "079f0f06fb6a8feb2609ebcdf627dadd43b034f03522d388e85a18d252409ce4";
const KNOWN_GENERATION: &str = "1f69f8621dda0674d23c2744f015ee4dd385b142915957d4fab74f639f6d392e";

#[test]
fn should_match_independent_bytes_when_checkpoint_is_dumped() -> Result<(), Box<dyn Error>> {
    // Given: a tiny registry and independently constructed canonical records for its exact values.
    let configuration = configuration_with_dimensions(1, 1, 1, 1, 1, true)?;
    let device = cpu_autodiff_device();
    let engine = constant_engine(&configuration, &device, BurnRuntimeRoute::HostFlex)?;
    let expected = encode_tensorpack(expected_records(
        configuration.model_configuration(),
        0.5,
        -0.25,
    )?)?;

    // When: rust_burn performs its explicit complete parameter checkpoint transaction and full reread.
    let observed = dump_state(&engine)?;

    // Then: exact bytes, complete identity, and generation match the independent known answer.
    assert_eq!(observed.bytes(), expected);
    assert_eq!(observed.artifact().byte_count(), 1_028);
    assert_eq!(observed.artifact().sha256(), KNOWN_CHECKPOINT_SHA256);
    assert_eq!(tensorpack_sha256(&expected), KNOWN_CHECKPOINT_SHA256);
    assert_eq!(
        observed.artifact().parameter_generation_id().as_str(),
        KNOWN_GENERATION
    );
    assert_eq!(
        observed.artifact().parameter_generation_id(),
        engine.parameter_generation_id()
    );
    Ok(())
}

#[test]
fn should_bind_each_readback_to_its_name_and_shape_when_checkpoint_is_dumped()
-> Result<(), Box<dyn Error>> {
    // Given: distinct multi-element values for every canonical parameter in a non-square graph.
    let configuration = configuration_with_dimensions(2, 2, 3, 1, 2, true)?;
    let device = cpu_autodiff_device();
    let values = distinct_parameter_values();
    let engine = engine_from_values(
        &configuration,
        &device,
        BurnRuntimeRoute::HostFlex,
        values.clone(),
    )?;
    let expected = encode_tensorpack(vec![
        expected_record("input_projection.weight", &[2, 2], &values[0])?,
        expected_record("blocks.00000000.normalization_scale", &[2], &values[1])?,
        expected_record("blocks.00000000.up_projection.weight", &[3, 2], &values[2])?,
        expected_record(
            "blocks.00000000.gate_projection.weight",
            &[3, 2],
            &values[3],
        )?,
        expected_record(
            "blocks.00000000.down_projection.weight",
            &[2, 3],
            &values[4],
        )?,
        expected_record("final_normalization.normalization_scale", &[2], &values[5])?,
        expected_record("output_projection.weight", &[2, 2], &values[6])?,
        expected_record("output_projection.bias", &[2], &values[7])?,
    ])?;

    // When: checkpoint readback associates transaction results with registry descriptors.
    let observed = dump_state(&engine)?;

    // Then: every byte remains bound to its independently stated name, shape, and coordinate.
    assert_eq!(observed.bytes(), expected);
    assert_eq!(observed.artifact().sha256(), tensorpack_sha256(&expected));
    Ok(())
}

#[test]
fn should_return_no_dump_when_live_inventory_disagrees_with_configuration()
-> Result<(), Box<dyn Error>> {
    // Given: a test-only malformed owner whose retained model demands a different output extent.
    let admitted = configuration_with_dimensions(1, 1, 1, 1, 1, true)?;
    let mismatched = configuration_with_dimensions(1, 1, 1, 1, 2, true)?;
    let device = cpu_autodiff_device();
    let mut engine = constant_engine(&admitted, &device, BurnRuntimeRoute::HostFlex)?;
    engine.model_configuration = *mismatched.model_configuration();
    let old_generation = engine.parameter_generation_id().clone();

    // When: dump preflights the complete live inventory before registering any readback tensor.
    let observed = dump_state(&engine);

    // Then: the only public value is the typed refusal; the live generation remains untouched.
    assert_eq!(
        observed,
        Err(BurnEngineStateError::ParameterInventoryMismatch)
    );
    assert_eq!(engine.parameter_generation_id(), &old_generation);
    Ok(())
}

#[test]
fn should_adopt_complete_generation_when_checkpoint_authenticates() -> Result<(), Box<dyn Error>> {
    // Given: distinct same-shape source and target owners on the eager host route.
    let configuration = configuration_with_dimensions(2, 2, 3, 1, 2, true)?;
    let device = cpu_autodiff_device();
    let source = engine_from_values(
        &configuration,
        &device,
        BurnRuntimeRoute::HostFlex,
        distinct_parameter_values(),
    )?;
    let mut target = constant_engine(&configuration, &device, BurnRuntimeRoute::HostFlex)?;
    let source_dump = dump_state(&source)?;
    let old_target_dump = dump_state(&target)?;

    // When: target authenticates, uploads, completes, and adopts the whole checkpoint candidate.
    load_state(&mut target, source_dump.bytes(), source_dump.artifact())?;
    let observed = dump_state(&target)?;

    // Then: every byte and the generation changed together; no partial prior value remains.
    assert_ne!(old_target_dump, source_dump);
    assert_eq!(observed, source_dump);
    assert_eq!(
        target.parameter_generation_id(),
        source.parameter_generation_id()
    );
    Ok(())
}

#[test]
fn should_preserve_engine_when_checkpoint_fingerprint_does_not_authenticate()
-> Result<(), Box<dyn Error>> {
    // Given: a live target and canonical finite bytes that do not match the declared fingerprint.
    let configuration = configuration_with_dimensions(2, 2, 3, 1, 2, true)?;
    let device = cpu_autodiff_device();
    let mut target = constant_engine(&configuration, &device, BurnRuntimeRoute::HostFlex)?;
    let source = engine_from_values(
        &configuration,
        &device,
        BurnRuntimeRoute::HostFlex,
        distinct_parameter_values(),
    )?;
    let source_dump = dump_state(&source)?;
    let mut records = decode_records(&source_dump)?;
    replace_first_value(&mut records, 0.125)?;
    let changed_bytes = encode_tensorpack(records)?;
    let changed_artifact = BurnEngineStateArtifact::new(
        u64::try_from(changed_bytes.len())?,
        tensorpack_sha256(&changed_bytes),
        source_dump.artifact().parameter_generation_id().clone(),
        source_dump.artifact().parameter_fingerprint().clone(),
    )?;
    let old_target_dump = dump_state(&target)?;

    // When: wire authentication succeeds but independent content authentication refuses.
    let observed = load_state(&mut target, &changed_bytes, &changed_artifact);

    // Then: the candidate is never uploaded or adopted and the complete old registry survives.
    assert_eq!(
        observed,
        Err(BurnEngineStateError::ParameterGenerationMismatch)
    );
    assert_eq!(dump_state(&target)?, old_target_dump);
    Ok(())
}

#[test]
fn should_preserve_opaque_later_generation_separately_from_parameter_fingerprint()
-> Result<(), Box<dyn Error>> {
    // Given: unchanged parameter bytes paired with a distinct opaque later transaction generation.
    let configuration = configuration_with_dimensions(2, 2, 3, 1, 2, true)?;
    let device = cpu_autodiff_device();
    let mut engine = constant_engine(&configuration, &device, BurnRuntimeRoute::HostFlex)?;
    let source = dump_state(&engine)?;
    let later =
        super::BurnParameterGenerationId::parse(&"a".repeat(64)).ok_or("later generation")?;
    assert_ne!(&later, source.artifact().parameter_fingerprint());
    let authority = BurnEngineStateArtifact::new(
        source.artifact().byte_count(),
        source.artifact().sha256(),
        later.clone(),
        source.artifact().parameter_fingerprint().clone(),
    )?;
    // When: adopt and dump that authenticated later state.
    load_state(&mut engine, source.bytes(), &authority)?;
    let observed = dump_state(&engine)?;
    // Then: parameter bytes/fingerprint stay fixed while the later generation is preserved.
    assert_eq!(observed.bytes(), source.bytes());
    assert_eq!(observed.artifact().parameter_generation_id(), &later);
    assert_eq!(
        observed.artifact().parameter_fingerprint(),
        source.artifact().parameter_fingerprint()
    );
    assert_eq!(engine.parameter_generation_id(), &later);
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_match_host_bytes_when_rocm_checkpoint_is_dumped() -> Result<(), Box<dyn Error>> {
    // Given: identical asymmetric generations on host and the unregistered ROCm route.
    let configuration = configuration_with_dimensions(2, 2, 3, 1, 2, true)?;
    let host_device = cpu_autodiff_device();
    let rocm_device = crate::graph_support::rocm_autodiff_device(0);
    let values = distinct_parameter_values();
    let host = engine_from_values(
        &configuration,
        &host_device,
        BurnRuntimeRoute::HostFlex,
        values.clone(),
    )?;
    let rocm = engine_from_values(&configuration, &rocm_device, BurnRuntimeRoute::Rocm, values)?;

    // When: each owner explicitly materializes and fully rereads its complete checkpoint.
    let host_dump = dump_state(&host)?;
    let rocm_dump = dump_state(&rocm)?;

    // Then: physical ROCm readback has exactly the backend-free canonical host bytes and identity.
    assert_eq!(rocm_dump, host_dump);
    assert_eq!(
        rocm_dump.artifact().parameter_generation_id(),
        host.parameter_generation_id()
    );
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_preserve_or_invalidate_cache_with_checkpoint_adoption_result()
-> Result<(), Box<dyn Error>> {
    use kamerton_contracts::v1::TensorShape;

    // Given: one physical engine, its own checkpoint, and a latest successful forward authority.
    let configuration = crate::test_support::with_execution(
        configuration_with_dimensions(2, 2, 2, 1, 2, true)?,
        &crate::process::test_admitted_execution(),
    )?;
    let mut engine = super::initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    let dump = dump_state(&engine)?;
    let shape = TensorShape::new(&[2, 2])?;
    let _forward = super::forward(
        &mut engine,
        &shape,
        &[1.0, 2.0, 3.0, 4.0],
        "checkpoint-cache",
    )?;
    let generation = engine.parameter_generation_id().clone();
    let invalid_artifact = BurnEngineStateArtifact::new(
        dump.artifact().byte_count() + 1,
        "0".repeat(64),
        generation.clone(),
        dump.artifact().parameter_fingerprint().clone(),
    )?;

    // When: attempt checkpoint adoption with an invalid declared byte count.
    let observed = load_state(&mut engine, dump.bytes(), &invalid_artifact);
    // Then: prevalidation refuses and preserves both registry and latest forward authority.
    assert_eq!(
        observed,
        Err(BurnEngineStateError::ArtifactByteCountMismatch {
            declared: invalid_artifact.byte_count(),
            actual: dump.artifact().byte_count(),
        })
    );
    assert_eq!(engine.parameter_generation_id(), &generation);
    assert!(engine.activation_cache().is_some());

    // And: successful same-generation adoption replaces the registry and invalidates that cache.
    load_state(&mut engine, dump.bytes(), dump.artifact())?;
    assert_eq!(engine.parameter_generation_id(), &generation);
    assert!(engine.activation_cache().is_none());
    Ok(())
}

fn distinct_parameter_values() -> Vec<Vec<f32>> {
    vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![11.0, 12.0],
        vec![21.0, 22.0, 23.0, 24.0, 25.0, 26.0],
        vec![31.0, 32.0, 33.0, 34.0, 35.0, 36.0],
        vec![41.0, 42.0, 43.0, 44.0, 45.0, 46.0],
        vec![51.0, 52.0],
        vec![61.0, 62.0, 63.0, 64.0],
        vec![71.0, 72.0],
    ]
}

fn constant_engine(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    device: &Device,
    runtime_route: BurnRuntimeRoute,
) -> Result<InitializedBurnEngine, Box<dyn Error>> {
    #[cfg(not(any(feature = "cpu", feature = "rocm")))]
    let _ = runtime_route;
    let model = *configuration.model_configuration();
    let plan = ParameterShapePlan::new(&model);
    let mut values = Vec::new();
    values.try_reserve_exact(usize::try_from(plan.parameter_count())?)?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let value = parameter_value(descriptor.kind(), 0.5, -0.25);
        values.push(vec![
            value;
            usize::try_from(descriptor.shape().element_count())?
        ]);
    }
    engine_from_values(configuration, device, runtime_route, values)
}

fn engine_from_values(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    device: &Device,
    runtime_route: BurnRuntimeRoute,
    values: Vec<Vec<f32>>,
) -> Result<InitializedBurnEngine, Box<dyn Error>> {
    let model = *configuration.model_configuration();
    let plan = ParameterShapePlan::new(&model);
    if u64::try_from(values.len())? != plan.parameter_count() {
        return Err("test parameter inventory has the wrong count".into());
    }
    let mut parameters = Vec::new();
    parameters.try_reserve_exact(values.len())?;
    for (parameter_index, values) in values.into_iter().enumerate() {
        let descriptor = plan.descriptor(u64::try_from(parameter_index)?)?;
        parameters.push(HostParameter::new(descriptor, values)?);
    }
    let parameter_registry = BurnParameterRegistry::upload(device, parameters)?;
    Ok(super::from_registry(
        configuration,
        parameter_registry,
        device,
        runtime_route,
    )?)
}

fn expected_record(
    name: &str,
    dimensions: &[u64],
    values: &[f32],
) -> Result<TensorRecord, Box<dyn Error>> {
    let mut payload = Vec::new();
    payload.try_reserve_exact(size_of_val(values))?;
    for value in values {
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        dimensions.to_vec(),
        payload,
    )?)
}

fn decode_records(dump: &super::BurnEngineStateDump) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(decode_tensorpack(
        dump.bytes(),
        dump.artifact().sha256(),
        TensorPackResourceBudget::new(1 << 20, 64, 1 << 18),
    )?)
}

fn replace_first_value(records: &mut [TensorRecord], value: f32) -> Result<(), Box<dyn Error>> {
    let first = records
        .first()
        .ok_or("checkpoint has no parameter records")?;
    let mut payload = first.payload().to_vec();
    let destination = payload
        .get_mut(..size_of::<f32>())
        .ok_or("checkpoint parameter payload is truncated")?;
    destination.copy_from_slice(&value.to_bits().to_le_bytes());
    let replacement = TensorRecord::new(
        TensorName::parse(first.name().as_str())?,
        first.data_type(),
        first.dimensions().to_vec(),
        payload,
    )?;
    records[0] = replacement;
    Ok(())
}

fn expected_records(
    model: &kamerton_configuration::ModelConfiguration,
    matrix_value: f32,
    bias_value: f32,
) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    let plan = ParameterShapePlan::new(model);
    let mut records = Vec::new();
    records.try_reserve_exact(usize::try_from(plan.parameter_count())?)?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let value = parameter_value(descriptor.kind(), matrix_value, bias_value);
        let mut payload = Vec::new();
        for _ in 0..descriptor.shape().element_count() {
            payload.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        records.push(TensorRecord::new(
            TensorName::parse(descriptor.canonical_name())?,
            ElementDataType::Binary32,
            descriptor.shape().dimensions().to_vec(),
            payload,
        )?);
    }
    Ok(records)
}

const fn parameter_value(kind: ParameterKind, matrix_value: f32, bias_value: f32) -> f32 {
    match kind {
        ParameterKind::MatrixWeight => matrix_value,
        ParameterKind::NormalizationScale => 1.0,
        ParameterKind::Bias => bias_value,
    }
}
