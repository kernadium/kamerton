//! rust_cubecl's persisted activation cache: a restored cache reproduces the live backward bit for bit, and
//! restoration refuses every inventory, metadata and binding difference without installing anything.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, LossIdentity};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_tensorpack::{TensorName, TensorRecord};

use super::test_support::{
    bfloat16_configuration_with_loss, configuration_with_loss, initialization_configuration,
    initialization_input,
};
use super::{
    CubeClActivationCacheError, CubeClGraphTarget, InitializedCubeClEngine, backward,
    export_activation_cache, forward, initialize, restore_activation_cache,
};

const CONFIGURATION: &str = "1111111111111111111111111111111111111111111111111111111111111111";

/// Broken cache copies, each with the refusal variant it must meet.
type BrokenCopies = Vec<(Vec<TensorRecord>, &'static str)>;

/// One seeded engine over `configuration`'s model and execution.
fn engine(
    configuration: &AdmittedConfiguration,
    seed: u64,
) -> Result<InitializedCubeClEngine, Box<dyn Error>> {
    Ok(initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &initialization_configuration(configuration)?,
        &initialization_input(seed)?,
    )?)
}

/// The four graph cells: fp32 and bf16 storage, each with a biased MSE and a biasless CE head.
fn cells() -> Result<Vec<AdmittedConfiguration>, Box<dyn Error>> {
    let mse = LossIdentity::MeanSquaredError;
    let entropy = LossIdentity::SoftmaxCrossEntropy;
    Ok(vec![
        configuration_with_loss(3, 4, 5, 2, 3, true, mse)?,
        configuration_with_loss(3, 4, 5, 2, 3, false, entropy)?,
        bfloat16_configuration_with_loss(3, 4, 5, 2, 3, true, mse)?,
        bfloat16_configuration_with_loss(3, 4, 5, 2, 3, false, entropy)?,
    ])
}

/// The live forward's exported cache and backward bits: loss, input gradient, then every gradient.
fn live(
    configuration: &AdmittedConfiguration,
) -> Result<(Vec<TensorRecord>, Vec<u32>), Box<dyn Error>> {
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = engine(configuration, 0x123)?;
    let shape = TensorShape::new(&[1, 3])?;
    let result = forward(
        &mut engine,
        workload,
        &shape,
        &[0.75, -0.5, 1.25],
        "batch-cache",
    )?;
    let records = export_activation_cache(&engine, &result, CONFIGURATION)?;
    let bits = run_backward(&mut engine, configuration, &result, "batch-cache")?;
    Ok((records, bits))
}

fn run_backward(
    engine: &mut InitializedCubeClEngine,
    configuration: &AdmittedConfiguration,
    result: &super::CubeClGraphForwardResult,
    batch: &str,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let loss = configuration
        .workload_configuration()
        .and_then(|workload| workload.loss_identity());
    let (values, shape, classes, class_shape) = (
        [0.5, -1.0, 0.25],
        TensorShape::new(&[1, 3])?,
        [2_u32],
        TensorShape::new(&[1])?,
    );
    let target = match loss {
        Some(LossIdentity::SoftmaxCrossEntropy) => CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &classes,
        },
        _ => CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &values,
        },
    };
    let backward = backward(engine, result, &target, batch)?;
    let mut bits = vec![backward.loss().to_bits()];
    bits.extend(
        backward
            .input_gradient_values()
            .iter()
            .map(|value| value.to_bits()),
    );
    for entry in backward.gradient_registry().entries() {
        bits.extend(entry.values().iter().map(|value| value.to_bits()));
    }
    Ok(bits)
}

#[test]
fn should_reproduce_the_live_backward_when_a_restored_cache_is_consumed()
-> Result<(), Box<dyn Error>> {
    for configuration in cells()? {
        // Given: one live forward's exported cache and the bits of its own backward.
        let (records, expected) = live(&configuration)?;
        let workload = *configuration.workload_configuration().ok_or("workload")?;

        // When: a fresh engine over the same parameters restores the cache and runs backward.
        let mut restoring = engine(&configuration, 0x123)?;
        let (result, batch) =
            restore_activation_cache(&mut restoring, workload, CONFIGURATION, records)?;
        let restored = run_backward(&mut restoring, &configuration, &result, &batch)?;

        // Then: the batch identity is the forward's and every backward bit is identical.
        assert_eq!(batch, "batch-cache");
        assert_eq!(restored, expected);
        assert!(restoring.activation_cache().is_none());
    }
    Ok(())
}

/// Copies of `records` that each break one inventory, metadata or binding rule, with the refusal
/// each must meet.
fn broken(records: &[TensorRecord]) -> Result<BrokenCopies, Box<dyn Error>> {
    let replace = |name: &str, payload: &[u8]| -> Result<Vec<TensorRecord>, Box<dyn Error>> {
        records
            .iter()
            .map(|record| {
                if record.name().as_str() != name {
                    return Ok(record.clone());
                }
                Ok(TensorRecord::new(
                    TensorName::parse(name)?,
                    ElementDataType::Unsigned8,
                    vec![u64::try_from(payload.len())?],
                    payload.to_vec(),
                )?)
            })
            .collect()
    };
    let without = |name: &str| {
        records
            .iter()
            .filter(|record| record.name().as_str() != name)
            .cloned()
            .collect::<Vec<_>>()
    };
    let mut extra = records.to_vec();
    extra.push(TensorRecord::new(
        TensorName::parse("extra")?,
        ElementDataType::Unsigned8,
        vec![1],
        vec![0],
    )?);
    let retyped = records
        .iter()
        .map(|record| {
            if record.name().as_str() != "output" {
                return Ok(record.clone());
            }
            let dimensions = record.dimensions().to_vec();
            let count = usize::try_from(dimensions.iter().product::<u64>())?;
            Ok(TensorRecord::new(
                record.name().clone(),
                ElementDataType::Binary64,
                dimensions,
                vec![0; count * 8],
            )?)
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    Ok(vec![
        (without("blocks.00000001.next_residual_stream"), "Inventory"),
        (extra, "Inventory"),
        (retyped, "Inventory"),
        (replace("metadata.cache_schema", b"other")?, "Metadata"),
        (
            replace("metadata.snapshot_type", b"gradient_snapshot_v1")?,
            "Metadata",
        ),
        (replace("metadata.numeric_mode", b"fp64")?, "Metadata"),
        (
            replace("metadata.invocation_identities", b"final_normalization")?,
            "Metadata",
        ),
        (
            replace("metadata.batch_identity", b"not a batch")?,
            "Metadata",
        ),
        (
            replace("metadata.configuration_sha256", &[b'2'; 64])?,
            "Binding",
        ),
        (
            replace("metadata.parameter_generation_id", &[b'3'; 64])?,
            "Binding",
        ),
    ])
}

#[test]
fn should_refuse_a_cache_that_breaks_its_inventory_metadata_or_binding()
-> Result<(), Box<dyn Error>> {
    // Given: one fp32 cell's exported cache and copies that each break one rule.
    let configuration = cells()?.remove(0);
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let (records, _) = live(&configuration)?;

    // When: a fresh engine restores each copy.
    let mut refusals = Vec::new();
    for (copy, expected) in broken(&records)? {
        let mut restoring = engine(&configuration, 0x123)?;
        let refusal = restore_activation_cache(&mut restoring, workload, CONFIGURATION, copy)
            .err()
            .map(|error| format!("{error:?}"));
        refusals.push((refusal, expected, restoring.activation_cache().is_none()));
    }

    // Then: each is refused under its own rule and nothing is installed.
    for (refusal, expected, clean) in refusals {
        let refusal = refusal.ok_or(expected)?;
        assert!(refusal.starts_with(expected), "{refusal} is not {expected}");
        assert!(clean, "{expected}");
    }
    Ok(())
}

#[test]
fn should_refuse_export_and_restore_without_the_right_authority() -> Result<(), Box<dyn Error>> {
    // Given: one live forward consumed by its backward, and one engine with a live forward.
    let configuration = cells()?.remove(0);
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let (records, _) = live(&configuration)?;
    let mut consumed = engine(&configuration, 0x123)?;
    let shape = TensorShape::new(&[1, 3])?;
    let result = forward(
        &mut consumed,
        workload,
        &shape,
        &[0.75, -0.5, 1.25],
        "batch-cache",
    )?;
    run_backward(&mut consumed, &configuration, &result, "batch-cache")?;
    let mut outstanding = engine(&configuration, 0x123)?;
    forward(
        &mut outstanding,
        workload,
        &shape,
        &[0.75, -0.5, 1.25],
        "batch-cache",
    )?;

    // When: the consumed authority is exported and the cache is restored over a live one.
    let exported = export_activation_cache(&consumed, &result, CONFIGURATION).err();
    let restored =
        restore_activation_cache(&mut outstanding, workload, CONFIGURATION, records).err();

    // Then: both are refused for their authority.
    assert!(matches!(
        exported,
        Some(CubeClActivationCacheError::ForwardAuthority)
    ));
    assert!(matches!(
        restored,
        Some(CubeClActivationCacheError::ForwardAuthority)
    ));
    Ok(())
}
