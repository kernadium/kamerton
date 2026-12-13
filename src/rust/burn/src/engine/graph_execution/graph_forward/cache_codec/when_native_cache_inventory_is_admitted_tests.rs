//! Device-free complete inventory and metadata refusal controls.

use super::*;
use crate::test_support::configuration_with_loss;
use kamerton_configuration::{AdmittedConfiguration, LossIdentity};
use std::error::Error;

fn fixture(bias: bool) -> Result<(AdmittedConfiguration, Vec<TensorRecord>), Box<dyn Error>> {
    let configuration = configuration_with_loss(bias, LossIdentity::MeanSquaredError)?;
    let model = configuration.model_configuration();
    let mut records = inventory::slots(model, 2, ElementDataType::BFloat16)
        .into_iter()
        .map(|slot| {
            let width = if slot.dtype == ElementDataType::Binary32 {
                4
            } else {
                2
            };
            let payload = vec![0; slot.shape.iter().product::<u64>() as usize * width];
            record(&slot.name, slot.dtype, slot.shape, payload)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let text = [
        "batch-cache".to_owned(),
        SCHEMA.to_owned(),
        configuration.configuration_sha256().to_owned(),
        invocation_identities(model).join("\n"),
        numeric_mode(configuration.execution_configuration())
            .0
            .to_owned(),
        "generation-cache".to_owned(),
        ENGINE_PROTOCOL_CONTRACT_ID.to_owned(),
        "activation_cache_v1".to_owned(),
    ];
    for (name, value) in METADATA.into_iter().zip(text) {
        records.push(record(
            name,
            ElementDataType::Unsigned8,
            vec![value.len() as u64],
            value.into_bytes(),
        )?);
    }
    Ok((configuration, records))
}

fn validate(
    configuration: &AdmittedConfiguration,
    records: Vec<TensorRecord>,
) -> Result<(), ActivationCacheError> {
    validate_activation_cache_records(
        configuration.model_configuration(),
        configuration.configuration_sha256(),
        "generation-cache",
        configuration.execution_configuration(),
        records,
    )
}

#[test]
fn should_restore_exact_stored_dtype_and_bits_independently_of_device_defaults()
-> Result<(), Box<dyn Error>> {
    // Given: finite raw BF16/FP32 words and a host device whose default float dtype is FP32.
    let device = Device::flex().autodiff();
    let words = [0x3f81_u16, 0x8000];
    let binary32 = [0x3f800001_u32, 0x80000000];
    let records = [
        record(
            "stored.bf16",
            ElementDataType::BFloat16,
            vec![2],
            words.into_iter().flat_map(u16::to_le_bytes).collect(),
        )?,
        record(
            "stored.fp32",
            ElementDataType::Binary32,
            vec![2],
            binary32.into_iter().flat_map(u32::to_le_bytes).collect(),
        )?,
    ];
    let mut records = CacheRecords {
        records: records
            .into_iter()
            .map(|record| (record.name().as_str().to_owned(), record))
            .collect(),
    };
    // When: the actual decoder uploads each record without an arithmetic conversion/store.
    let stored = records.take("stored.bf16", [2], DType::BF16, &device)?;
    let wide = records.take("stored.fp32", [2], DType::F32, &device)?;
    // Then: device defaults cannot silently widen BF16 cached primitive state.
    assert_eq!(stored.dtype(), DType::BF16);
    assert_eq!(wide.dtype(), DType::F32);
    assert_eq!(
        stored
            .into_data()
            .as_slice::<bf16>()?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        words
    );
    assert_eq!(
        wide.into_data()
            .as_slice::<f32>()?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        binary32
    );
    records.require_empty()?;
    Ok(())
}

#[rstest::rstest]
#[case::unbiased(false)]
#[case::biased(true)]
fn should_admit_exact_inventory_for_both_heads_without_numerical_execution(
    #[case] bias: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: complete producer-specific tensors and metadata for each selected output head.
    let (configuration, records) = fixture(bias)?;
    let names = records
        .iter()
        .map(|value| value.name().as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        inventory::record_count(configuration.model_configuration()),
        Some(records.len() - METADATA.len())
    );
    // When: pure admission validates the saved immutable inventory.
    validate(&configuration, records.clone())?;
    // Then: source inventory includes real primitive interiors, not merely logical cache names.
    assert_eq!(names.contains(&"output"), bias);
    assert!(names.contains(&"blocks.00000000.normalization.squared"));
    assert!(names.contains(&"final_normalization.root"));
    assert!(names.contains(&"input_projection.compute_weight"));
    Ok(())
}

#[rstest::rstest]
#[case::missing(InventoryMutation::Missing, false)]
#[case::extra(InventoryMutation::Extra, false)]
#[case::duplicate(InventoryMutation::Duplicate, false)]
#[case::wrong_shape(InventoryMutation::Replacement(ElementDataType::BFloat16, vec![1, 4], vec![0; 8]), false)]
#[case::wrong_dtype(InventoryMutation::Replacement(ElementDataType::Binary32, vec![2, 2], vec![0; 16]), false)]
#[case::nonfinite(InventoryMutation::Replacement(ElementDataType::BFloat16, vec![2, 2], [0x7fc0_u16; 4].into_iter().flat_map(u16::to_le_bytes).collect()), true)]
fn should_refuse_missing_extra_duplicate_wrong_shape_dtype_and_nonfinite_native_records(
    #[case] mutation: InventoryMutation,
    #[case] nonfinite: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one independently named malformed native cache inventory.
    let (configuration, _) = fixture(true)?;
    let altered = malformed_inventory(mutation)?;
    // When: the mutation reaches the actual production admission implementation.
    let observed = validate(&configuration, altered);
    // Then: it refuses before any upload or backward registration.
    if nonfinite {
        assert!(matches!(observed, Err(ActivationCacheError::NonFinite)));
    } else {
        assert!(matches!(observed, Err(ActivationCacheError::Inventory)));
    }
    Ok(())
}

enum InventoryMutation {
    Missing,
    Extra,
    Duplicate,
    Replacement(ElementDataType, Vec<u64>, Vec<u8>),
}

fn malformed_inventory(mutation: InventoryMutation) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    // Given: an admitted complete cache and mutations to actual primitive records.
    let (_, mut records) = fixture(true)?;
    let index = records
        .iter()
        .position(|value| value.name().as_str() == "input_tensor")
        .ok_or("input absent")?;
    match mutation {
        InventoryMutation::Missing => {
            records.remove(index);
        }
        InventoryMutation::Extra => records.push(record(
            "unknown",
            ElementDataType::Binary32,
            vec![1],
            vec![0; 4],
        )?),
        InventoryMutation::Duplicate => records.push(records[index].clone()),
        InventoryMutation::Replacement(dtype, shape, payload) => {
            records[index] = record("input_tensor", dtype, shape, payload)?;
        }
    }
    Ok(records)
}

#[rstest::rstest]
#[case::batch("metadata.batch_identity")]
#[case::schema("metadata.cache_schema")]
#[case::configuration("metadata.configuration_sha256")]
#[case::invocations("metadata.invocation_identities")]
#[case::numeric_mode("metadata.numeric_mode")]
#[case::generation("metadata.parameter_generation_id")]
#[case::protocol("metadata.protocol_contract_id")]
#[case::snapshot_type("metadata.snapshot_type")]
fn should_bind_all_metadata_leaves_and_reject_foreign_configuration_or_generation(
    #[case] name: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a complete cache and one independent mutation per metadata leaf.
    let (configuration, records) = fixture(false)?;
    let index = records
        .iter()
        .position(|value| value.name().as_str() == name)
        .ok_or("metadata absent")?;
    let mut altered = records.clone();
    altered[index] = record(
        name,
        ElementDataType::Unsigned8,
        vec![7],
        if name == "metadata.batch_identity" {
            b"bad\nkey".to_vec()
        } else {
            b"foreign".to_vec()
        },
    )?;
    // When: each altered authority/inventory claim is independently admitted.
    let result = validate(&configuration, altered);
    // Then: configuration/generation are binding failures; all other metadata differs exactly.
    if [
        "metadata.configuration_sha256",
        "metadata.parameter_generation_id",
    ]
    .contains(&name)
    {
        assert!(matches!(result, Err(ActivationCacheError::Binding)));
    } else {
        assert!(matches!(result, Err(ActivationCacheError::Metadata)));
    }
    Ok(())
}

#[test]
fn should_refuse_impossible_record_count_before_expanding_a_large_model_inventory()
-> Result<(), Box<dyn Error>> {
    use kamerton_configuration::{ModelConfiguration, ModelConfigurationValues};
    // Given: a valid large model and a small authenticated cache that cannot contain its native inventory.
    let model = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 1,
        model_width: 1,
        intermediate_width: 1,
        block_count: 100_000_000,
        output_width: 1,
        output_bias: false,
        rms_epsilon: 1.0,
    })?;
    let (configuration, records) = fixture(false)?;
    // When: production admission checks count before deriving names or invocation metadata.
    let observed = validate_activation_cache_records(
        &model,
        configuration.configuration_sha256(),
        "generation-cache",
        configuration.execution_configuration(),
        records,
    );
    // Then: a bounded refusal occurs without expanding billions of producer slots or identifiers.
    assert!(matches!(observed, Err(ActivationCacheError::Inventory)));
    Ok(())
}
