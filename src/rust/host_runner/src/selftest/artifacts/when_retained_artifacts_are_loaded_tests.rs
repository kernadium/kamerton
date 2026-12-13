//! Behaviour tests for retained selftest artifact decoding and execution rebinding.

use std::error::Error;

use kamerton_contracts::v1::{
    ElementDataType, ExecutionConfiguration, ProtocolJsonValue, educational_fp32_execution,
    request_schema::parse_execution,
};
use kamerton_tensorpack::{TensorName, TensorRecord};

use super::super::fixtures::{FixtureInventory, array, field, json, text};
use super::{artifact, binary32_values, rebind_execution_configuration, single_tensor};

fn bfloat16_execution_configuration(
    base: &ExecutionConfiguration,
) -> Result<ExecutionConfiguration, Box<dyn Error>> {
    let mut members = base
        .to_protocol_json()
        .object_members()
        .ok_or("execution JSON must be an object")?
        .to_vec();
    for (name, value) in &mut members {
        if matches!(name.as_ref(), "compute_dtype" | "storage_dtype") {
            *value = ProtocolJsonValue::String("bf16".into());
        }
    }
    parse_execution(ProtocolJsonValue::Object(members.into()))
        .map_err(|error| format!("{error:?}").into())
}

fn first_route_manifest(
    inventory: &FixtureInventory,
    execution_configuration: &ExecutionConfiguration,
) -> Result<ProtocolJsonValue, String> {
    for row in inventory.applicable_rows(execution_configuration)? {
        let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
        if let Ok(manifests) = field(&input, "source_case_manifests").and_then(array)
            && let Some(reference) = manifests.first()
        {
            return json(inventory.reference_bytes(reference)?);
        }
    }
    Err("no retained route manifest found".into())
}

#[test]
fn should_rebind_retained_configuration_and_refuse_numeric_mode_mismatch_when_loaded()
-> Result<(), Box<dyn Error>> {
    // Given: the authenticated retained educational selftest inventory and its first FP32 manifest.
    let fp32_execution = educational_fp32_execution();
    let bfloat16_execution = bfloat16_execution_configuration(&fp32_execution)?;
    let inventory =
        FixtureInventory::load("rust_educational", std::slice::from_ref(&fp32_execution))?;
    let manifest = first_route_manifest(&inventory, &fp32_execution)?;

    // When: configuration rebinding runs with the matching FP32 identity and a mismatched BF16 identity.
    let rebound = rebind_execution_configuration(&inventory.document, &manifest, &fp32_execution)?;
    let mismatched =
        rebind_execution_configuration(&inventory.document, &manifest, &bfloat16_execution);

    // Then: matching execution rebinding succeeds while a numeric-mode mismatch is refused.
    assert_eq!(
        rebound.execution_configuration().engine_id(),
        "rust_educational"
    );
    assert_eq!(
        rebound.execution_configuration().compute_data_type(),
        kamerton_configuration::NumericDataType::Float32
    );
    assert_eq!(
        mismatched.err().as_deref(),
        Some("retained case numeric-mode binding differs")
    );
    Ok(())
}

#[test]
fn should_decode_single_fp32_tensor_and_refuse_multi_tensor_or_non_fp32_sources_when_loaded()
-> Result<(), Box<dyn Error>> {
    // Given: a retained FP32 manifest with singleton logical_input and multi-tensor forward output.
    let fp32_execution = educational_fp32_execution();
    let inventory =
        FixtureInventory::load("rust_educational", std::slice::from_ref(&fp32_execution))?;
    let manifest = first_route_manifest(&inventory, &fp32_execution)?;
    let bfloat16_record = TensorRecord::new(
        TensorName::parse("sample")?,
        ElementDataType::BFloat16,
        vec![2],
        vec![0, 0x3f, 0, 0x40],
    )?;

    // When: single_tensor and binary32_values inspect singleton, multi-tensor, missing, and BF16 inputs.
    let logical_input = single_tensor(&inventory.document, &manifest, "logical_input")?;
    let values = binary32_values(&logical_input)?;
    let multi_tensor_refusal =
        single_tensor(&inventory.document, &manifest, "phase01_expected_forward");
    let missing_role_refusal = artifact(&manifest, "nonexistent_role");
    let non_fp32_refusal = binary32_values(&bfloat16_record);

    // Then: singleton FP32 decoding succeeds and every non-singleton, absent, or non-FP32 case refuses.
    assert!(!values.is_empty());
    assert!(values.iter().all(|value| value.is_finite()));
    assert_eq!(
        multi_tensor_refusal.err().as_deref(),
        Some("retained logical source must contain exactly one tensor")
    );
    assert_eq!(
        missing_role_refusal.err().as_deref(),
        Some("retained source role is absent or duplicated")
    );
    assert_eq!(
        non_fp32_refusal.err().as_deref(),
        Some("retained logical source must contain FP32 values")
    );
    Ok(())
}
