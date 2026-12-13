//! Exact loss-specific target admission controls, independent of native execution.

use super::*;
use rstest::rstest;

#[rstest]
#[case::mse_dtype(LossIdentity::MeanSquaredError, ElementDataType::Unsigned32, vec![1, 1], 0, "target dtype or shape differs")]
#[case::mse_shape(LossIdentity::MeanSquaredError, ElementDataType::Binary32, vec![1], 0, "target dtype or shape differs")]
#[case::class_dtype(LossIdentity::SoftmaxCrossEntropy, ElementDataType::Binary32, vec![1], 0, "target dtype or shape differs")]
#[case::class_shape(LossIdentity::SoftmaxCrossEntropy, ElementDataType::Unsigned32, vec![1, 1], 0, "target dtype or shape differs")]
#[case::class_boundary(LossIdentity::SoftmaxCrossEntropy, ElementDataType::Unsigned32, vec![1], 1, "class target is outside output width")]
fn should_refuse_the_exact_target_violation_when_a_record_is_not_loss_compatible(
    #[case] loss: LossIdentity,
    #[case] dtype: ElementDataType,
    #[case] dimensions: Vec<u64>,
    #[case] word: u32,
    #[case] reason: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: one structurally valid TensorPack record with a loss-specific violation.
    let record = TensorRecord::new(
        TensorName::parse("target")?,
        dtype,
        dimensions,
        word.to_le_bytes().to_vec(),
    )?;
    // When: the same admission used by ordinary requests and selftest reads the record.
    let observed = Target::from_record(loss, &record, 1, 1);
    // Then: every refusal fires with its usage status and exact reason, before native math.
    assert_eq!(observed.err(), Some((2, reason.into())));
    Ok(())
}

#[rstest]
#[case::mse(LossIdentity::MeanSquaredError, ElementDataType::Binary32, vec![1, 1])]
#[case::class(LossIdentity::SoftmaxCrossEntropy, ElementDataType::Unsigned32, vec![1])]
fn should_preserve_the_target_values_when_a_record_matches_its_loss(
    #[case] loss: LossIdentity,
    #[case] dtype: ElementDataType,
    #[case] dimensions: Vec<u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: an admitted target containing one zero word for the selected loss.
    let record = TensorRecord::new(
        TensorName::parse("target")?,
        dtype,
        dimensions.clone(),
        vec![0; 4],
    )?;
    // When: the record is admitted without a backend or native execution.
    let observed = Target::from_record(loss, &record, 1, 1).map_err(|(_, reason)| reason)?;
    // Then: admission preserves the exact shape and loss-specific values.
    match observed {
        Target::MeanSquaredError(shape, values) => {
            assert_eq!(shape.dimensions(), dimensions);
            assert_eq!(values, [0.0]);
        }
        Target::SoftmaxCrossEntropy(shape, values) => {
            assert_eq!(shape.dimensions(), dimensions);
            assert_eq!(values, [0]);
        }
    }
    Ok(())
}

#[test]
fn should_classify_every_burn_engine_state_error_into_its_protocol_exit_class() {
    // Given: each distinct BurnEngineStateError variant encountered during parameter capture.
    let nonfinite = BurnEngineStateError::NonFiniteMaterialized {
        canonical_name: "input_projection.weight".into(),
        index: 0,
    };
    let byte_mismatch = BurnEngineStateError::ArtifactByteCountMismatch {
        declared: 16,
        actual: 8,
    };
    let bad_pack =
        BurnEngineStateError::TensorPack(kamerton_tensorpack::TensorPackError::InvalidFormat {
            reason: "truncated",
        });
    let bad_config = BurnEngineStateError::Configuration(
        kamerton_configuration::ConfigurationError::Semantic("invalid"),
    );
    let runtime = BurnEngineStateError::Runtime {
        detail: "device status".into(),
    };
    // When: state_failure maps each variant to its protocol failure class.
    let codes = [
        state_failure(nonfinite).0,
        state_failure(byte_mismatch).0,
        state_failure(bad_pack).0,
        state_failure(bad_config).0,
        state_failure(BurnEngineStateError::ResourceBudgetOverflow).0,
        state_failure(BurnEngineStateError::ParameterInventoryMismatch).0,
        state_failure(BurnEngineStateError::ParameterGenerationMismatch).0,
        state_failure(runtime).0,
    ];
    // Then: nonfinite uses 3, format/byte mismatches use 4, semantic/inventory use 2, runtime uses 1.
    assert_eq!(codes, [3, 4, 4, 2, 2, 2, 2, 1]);
}

#[test]
fn should_encode_stored_payload_bytes_matching_declared_activation_dtype() {
    // Given: exact finite f32 values converted for BF16 and Binary32 activation storage.
    let values = [1.5_f32, -0.25_f32];
    // When: stored_payload serializes little-endian bytes for each storage dtype.
    let bf16_bytes = stored_payload(&values, ElementDataType::BFloat16);
    let fp32_bytes = stored_payload(&values, ElementDataType::Binary32);
    // Then: BF16 emits 2 bytes per lane matching burn::tensor::bf16, and FP32 emits 4 bytes per lane.
    let expected_bf16: Vec<u8> = values
        .iter()
        .flat_map(|v| burn::tensor::bf16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    let expected_fp32: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(bf16_bytes, expected_bf16);
    assert_eq!(fp32_bytes, expected_fp32);
}

#[test]
fn should_refuse_null_workload_missing_declared_role_and_negative_extent()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::process::when_ordinary_boundary_is_admitted_tests::{Fixture, base_request};
    use kamerton_runner_support::authenticate_inputs;
    // Given: a graph request with null workload and no declared input roles.
    let fixture = Fixture::new()?;
    let null_base = base_request("null")?;
    let null_cfg = crate::process::initialization::configuration(&null_base)?;
    let empty_auth = authenticate_inputs(&fixture.0.join("request.json"), &null_base, &[])
        .map_err(|error| format!("{error:?}"))?;
    // When: graph helpers inspect workload, declared role lookup, and negative extents.
    let missing_workload = sources_named(&null_base, &empty_auth, &null_cfg, ("input", "target"))
        .err()
        .map(|error| error.0);
    let missing_role = declared(&null_base, "missing").err().map(|error| error.0);
    let negative_extent = extent(-1).err().map(|error| error.0);
    // Then: each boundary violation returns protocol usage status 2.
    assert_eq!(
        (missing_workload, missing_role, negative_extent),
        (Some(2), Some(2), Some(2))
    );
    Ok(())
}

#[rstest]
#[case::corrupt("corrupt", 4)]
#[case::multi_record("multi", 2)]
#[case::wrong_name("wrong_name", 2)]
#[case::nonfinite("nonfinite", 3)]
fn should_classify_malformed_and_nonfinite_graph_input_packs(
    #[case] kind: &str,
    #[case] expected_code: u8,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::process::when_ordinary_boundary_is_admitted_tests::{Fixture, base_request};
    use kamerton_contracts::v1::{ArtifactReference, EngineRequestValues};
    use kamerton_cryptography::sha256_hex;
    use kamerton_runner_support::authenticate_inputs;
    // Given: an authenticated input artifact violating encoding, cardinality, naming, or finiteness.
    let fixture = Fixture::new()?;
    let base = base_request(r#"{"batch_size":1,"loss_identity":null}"#)?;
    let cfg = crate::process::initialization::configuration(&base)?;
    let bytes = malformed_input_pack(kind)?;
    let filename = format!("{kind}.tpk");
    std::fs::write(fixture.0.join(&filename), &bytes)?;
    let input_ref = ArtifactReference::new(
        "input".into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        filename.into(),
        bytes.len().to_string().into(),
        sha256_hex(&bytes).into(),
    );
    let req = EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: kind.into(),
        verb: "forward".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: vec![input_ref].into(),
        expected_outputs: Box::new([]),
    });
    let auth = authenticate_inputs(&fixture.0.join("request.json"), &req, &["input"])
        .map_err(|error| format!("{error:?}"))?;
    // When: sources_named decodes the authenticated input artifact.
    let observed = sources_named(&req, &auth, &cfg, ("input", "target"))
        .err()
        .map(|error| error.0);
    // Then: format (4), semantic (2), and nonfinite (3) refusals remain distinct.
    assert_eq!(observed, Some(expected_code));
    Ok(())
}

fn malformed_input_pack(kind: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let make = |name: &str, values: [f32; 2]| -> Result<TensorRecord, Box<dyn std::error::Error>> {
        let payload = values.into_iter().flat_map(f32::to_le_bytes).collect();
        Ok(TensorRecord::new(
            TensorName::parse(name)?,
            ElementDataType::Binary32,
            vec![1, 2],
            payload,
        )?)
    };
    match kind {
        "corrupt" => Ok(b"not-a-tensorpack".to_vec()),
        "multi" => Ok(encode_tensorpack(vec![
            make("input", [1.0, 2.0])?,
            make("other", [0.0, 0.0])?,
        ])?),
        "wrong_name" => Ok(encode_tensorpack(vec![make("wrong", [0.0, 0.0])?])?),
        "nonfinite" => Ok(encode_tensorpack(vec![make("input", [f32::NAN, 0.0])?])?),
        _ => Err(format!("unknown kind {kind}").into()),
    }
}
