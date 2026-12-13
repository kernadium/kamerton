//! Retained-cache round trips execute backward from immutable typed intermediate stores.

use super::super::graph_execution::graph_test_support::{binary32, engine};
use super::super::{
    GraphTarget, backward, dump_activation_cache, forward, restore_activation_cache,
};
use crate::configuration::{
    AdmittedConfiguration, ConfigurationRecord, ExecutionConfiguration,
    ExecutionConfigurationValues, LossIdentity, NumericDataType, WorkloadConfiguration,
    serialize_configuration,
};
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};
use std::error::Error;

fn configuration(bf16: bool) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    configuration_with_bias(bf16, true)
}

fn configuration_with_bias(
    bf16: bool,
    bias: bool,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let dtype = if bf16 {
        NumericDataType::Bfloat16
    } else {
        NumericDataType::Float32
    };
    let execution = ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_educational".into(),
        backend_id: "cpu_scalar".into(),
        provider_id: "project_owned_scalar".into(),
        configuration_id: "cache_test".into(),

        target_id: "cpu".into(),
        device_id: "host_cpu".into(),
        master_data_type: NumericDataType::Float32,
        compute_data_type: dtype,
        accumulation_data_type: NumericDataType::Float32,
        storage_data_type: dtype,
        materialization_permission: "forbid".into(),
    })?;
    let record = ConfigurationRecord::new(
        crate::test_support::model_configuration(2, 3, 4, 2, 2, bias)?,
        None,
        execution,
        Some(WorkloadConfiguration::new(
            2,
            Some(LossIdentity::MeanSquaredError),
        )?),
    );
    let bytes = serialize_configuration(&record)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

fn round_trip(bf16: bool, bias: bool) -> Result<(), Box<dyn Error>> {
    // Given: Real retained intermediate stores from a nondefault two-block graph.
    let configuration = configuration_with_bias(bf16, bias)?;
    let mut producer = engine(*configuration.model_configuration())?;
    let mut consumer = engine(*configuration.model_configuration())?;
    let profile = if bf16 {
        EducationalExecutionProfile::BFloat16Conformance
    } else {
        EducationalExecutionProfile::Binary32Diagnostic
    };
    let input = binary32(&[0.1, 0.2, 0.3, 0.4], &[2, 2])?;
    let target = binary32(&[0.5, 0.6, 0.7, 0.8], &[2, 2])?;
    let original = forward(
        &mut producer,
        *configuration.workload_configuration().ok_or("workload")?,
        &input.view()?,
        "cache-batch",
        profile,
    )?;
    let bytes = dump_activation_cache(&producer, &original, &configuration)?;

    // When: A fresh engine restores only the stored cache and performs backward.
    let restored = restore_activation_cache(
        &mut consumer,
        &configuration,
        &bytes,
        &sha256_hex(&bytes),
        "cache-batch",
        profile,
    )?;
    assert_eq!(
        dump_activation_cache(&consumer, &restored, &configuration)?,
        bytes
    );
    let actual = backward(
        &mut consumer,
        &restored,
        &GraphTarget::MeanSquaredError(target.view()?),
        "cache-batch",
    )?;
    let expected = backward(
        &mut producer,
        &original,
        &GraphTarget::MeanSquaredError(target.view()?),
        "cache-batch",
    )?;

    // Then: Stored-state evaluation is bit-identical and authority is consumed once.
    assert_eq!(actual.loss().values(), expected.loss().values());
    for (left, right) in actual
        .gradient_registry()
        .entries()
        .iter()
        .zip(expected.gradient_registry().entries())
    {
        assert_eq!(left.canonical_name(), right.canonical_name());
        assert_eq!(left.tensor().values(), right.tensor().values());
    }
    assert!(
        backward(
            &mut consumer,
            &restored,
            &GraphTarget::MeanSquaredError(target.view()?),
            "cache-batch"
        )
        .is_err()
    );
    Ok(())
}

#[rstest::rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_restore_typed_intermediates_for_exact_backward(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: separate FP32 and BF16 cases retaining a biased two-block graph cache.
    // When: the selected stored dtype is restored and consumed by exact backward.
    let result = round_trip(bf16, true);
    // Then: the existing helper checks every output bit, gradient and single-use authority.
    result
}

#[test]
fn should_restore_bias_free_output_without_dense_cache_binding() -> Result<(), Box<dyn Error>> {
    // Given: a bias-free output projection under both existing stored dtype profiles.
    // When: FP32 then BF16 caches are restored with the original failure ordering.
    let result = round_trip(false, false).and_then(|()| round_trip(true, false));
    // Then: both existing round-trip batteries preserve every assertion and no bias cache.
    result
}

struct DumpedCacheFixture {
    configuration: AdmittedConfiguration,
    bytes: Vec<u8>,
}

fn dump_cache_fixture(
    profile: EducationalExecutionProfile,
) -> Result<DumpedCacheFixture, Box<dyn Error>> {
    let bf16 = matches!(profile, EducationalExecutionProfile::BFloat16Conformance);
    let configuration = configuration(bf16)?;
    let mut producer = engine(*configuration.model_configuration())?;
    let input = binary32(&[0.1, 0.2, 0.3, 0.4], &[2, 2])?;
    let result = forward(
        &mut producer,
        *configuration.workload_configuration().ok_or("workload")?,
        &input.view()?,
        "cache-batch",
        profile,
    )?;
    let bytes = dump_activation_cache(&producer, &result, &configuration)?;
    Ok(DumpedCacheFixture {
        configuration,
        bytes,
    })
}

fn decode_cache_records(bytes: &[u8]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(bytes.len() as u64, 100, bytes.len() as u64),
    )?)
}

#[test]
fn should_refuse_bad_identity_and_integrity_without_publishing_authority()
-> Result<(), Box<dyn Error>> {
    // Given: An authenticated cache and an empty consumer with matching masters.
    let DumpedCacheFixture {
        configuration,
        bytes,
    } = dump_cache_fixture(EducationalExecutionProfile::Binary32Diagnostic)?;
    let mut consumer = engine(*configuration.model_configuration())?;
    let profile = EducationalExecutionProfile::Binary32Diagnostic;
    let digest = sha256_hex(&bytes);
    // When: Integrity, batch and profile are each independently wrong.
    for (sha, batch, selected) in [
        ("0".repeat(64), "cache-batch", profile),
        (digest.clone(), "other-batch", profile),
        (
            digest.clone(),
            "cache-batch",
            EducationalExecutionProfile::BFloat16Conformance,
        ),
    ] {
        assert!(
            restore_activation_cache(&mut consumer, &configuration, &bytes, &sha, batch, selected)
                .is_err()
        );
        assert!(consumer.activation_cache().is_none());
        assert!(consumer.forward_state.is_none());
    }
    // Then: The same untouched consumer still accepts the correct artifact, once.
    let restored = restore_activation_cache(
        &mut consumer,
        &configuration,
        &bytes,
        &digest,
        "cache-batch",
        profile,
    )?;
    assert!(
        restore_activation_cache(
            &mut consumer,
            &configuration,
            &bytes,
            &digest,
            "cache-batch",
            profile
        )
        .is_err()
    );
    assert_eq!(
        dump_activation_cache(&consumer, &restored, &configuration)?,
        bytes
    );
    Ok(())
}

#[test]
fn should_store_bf16_residuals_in_two_bytes_per_element() -> Result<(), Box<dyn Error>> {
    // Given: A BF16 forward cache with actual reduced-width retained activations.
    let dumped = dump_cache_fixture(EducationalExecutionProfile::BFloat16Conformance)?;
    // When: The immutable artifact's declared dtype and physical payload are inspected.
    let records = decode_cache_records(&dumped.bytes)?;
    // Then: Residual/activation stores are BF16; normalization statistics remain FP32.
    for record in records {
        if record.name().as_str().starts_with("metadata.") {
            continue;
        }
        let statistics = record.name().as_str().ends_with("mean_square")
            || record.name().as_str().ends_with("inverse_rms");
        let (dtype, width) = if statistics {
            (ElementDataType::Binary32, 4)
        } else {
            (ElementDataType::BFloat16, 2)
        };
        assert_eq!(record.data_type(), dtype);
        assert_eq!(
            record.payload().len() as u64,
            record.dimensions().iter().product::<u64>() * width
        );
    }
    Ok(())
}

#[test]
fn should_use_saved_output_instead_of_recomputing_forward() -> Result<(), Box<dyn Error>> {
    // Given: A well-formed cache whose stored output is replaced by explicit zeros.
    let DumpedCacheFixture {
        configuration,
        bytes,
    } = dump_cache_fixture(EducationalExecutionProfile::Binary32Diagnostic)?;
    let records = decode_cache_records(&bytes)?;
    let records = records
        .into_iter()
        .map(|record| {
            if record.name().as_str() == "output" {
                TensorRecord::new(
                    record.name().clone(),
                    record.data_type(),
                    record.dimensions().to_vec(),
                    vec![0; record.payload().len()],
                )
            } else {
                Ok(record)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let changed = encode_tensorpack(records)?;
    // When: Native restore trusts the explicitly authenticated stored values, without graph replay.
    let mut consumer = engine(*configuration.model_configuration())?;
    let restored = restore_activation_cache(
        &mut consumer,
        &configuration,
        &changed,
        &sha256_hex(&changed),
        "cache-batch",
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let target = binary32(&[0.0; 4], &[2, 2])?;
    let actual = backward(
        &mut consumer,
        &restored,
        &GraphTarget::MeanSquaredError(target.view()?),
        "cache-batch",
    )?;
    // Then: Zero saved output and zero target produce zero loss and gradients.
    assert_eq!(actual.loss().values(), &[0.0]);
    assert!(
        actual
            .gradient_registry()
            .entries()
            .iter()
            .flat_map(|entry| entry.tensor().values())
            .all(|value| *value == 0.0)
    );
    Ok(())
}

#[test]
fn should_reject_closed_record_and_numeric_mutations_atomically() -> Result<(), Box<dyn Error>> {
    // Given: A valid FP32 artifact and independently re-authenticated malformed variants.
    let DumpedCacheFixture {
        configuration,
        bytes,
    } = dump_cache_fixture(EducationalExecutionProfile::Binary32Diagnostic)?;
    let profile = EducationalExecutionProfile::Binary32Diagnostic;
    let records = decode_cache_records(&bytes)?;
    // When: Each closed-layout or semantic store requirement is violated separately.
    for mutation in [
        "absent",
        "extra",
        "shape",
        "dtype",
        "nonfinite",
        "generation",
        "fingerprint",
        "config",
    ] {
        let changed = mutated_records(&records, mutation)?;
        let mut consumer = engine(*configuration.model_configuration())?;
        assert!(
            restore_activation_cache(
                &mut consumer,
                &configuration,
                &changed,
                &sha256_hex(&changed),
                "cache-batch",
                profile
            )
            .is_err(),
            "{mutation}"
        );
        // Then: No partial forward state or authority escapes failed admission.
        assert!(consumer.activation_cache().is_none(), "{mutation}");
        assert!(consumer.forward_state.is_none(), "{mutation}");
    }
    Ok(())
}

fn mutated_records(records: &[TensorRecord], mutation: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut records = records.to_vec();
    let name = mutation_record_name(mutation);
    let index = records
        .iter()
        .position(|record| record.name().as_str() == name)
        .ok_or("record")?;
    let record = &records[index];
    let mut dimensions = record.dimensions().to_vec();
    let mut payload = record.payload().to_vec();
    let mut dtype = record.data_type();
    match mutation {
        "shape" => dimensions = vec![4],
        "dtype" => dtype = ElementDataType::Unsigned32,
        "nonfinite" => payload[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
        "generation" | "fingerprint" | "config" => {
            payload[0] = if payload[0] == b'a' { b'b' } else { b'a' }
        }
        _ => {}
    }
    records[index] = TensorRecord::new(record.name().clone(), dtype, dimensions, payload)?;
    if mutation == "absent" {
        records.remove(index);
    }
    if mutation == "extra" {
        records.push(super::cache_tensor::metadata("unknown", b"value")?);
    }
    Ok(encode_tensorpack(records)?)
}

fn mutation_record_name(mutation: &str) -> &'static str {
    match mutation {
        "generation" => "metadata.parameter_generation_id",
        "fingerprint" => "metadata.parameter_fingerprint_sha256",
        "config" => "metadata.configuration_sha256",
        _ => "output",
    }
}
