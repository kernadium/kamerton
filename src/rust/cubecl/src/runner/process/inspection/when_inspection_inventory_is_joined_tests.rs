//! Supplied raw capture and unconsumed sibling inventory claims both have closed representations.
use super::{
    inspect_record_inventory, inspection_capture_test_support as fixture,
    operation_failure::OperationFailureClass,
    when_inspection_cache_is_consumed_tests::configuration,
};
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue};
use kamerton_tensorpack::{encode_tensorpack, snapshot_record_inventory};
use std::error::Error;

#[test]
fn should_refuse_malformed_shapes_dtypes_and_ordinals_when_a_capture_is_decoded()
-> Result<(), Box<dyn Error>> {
    // Given: both stored dtypes and one-rule shape, dtype, trace or ordinal defects.
    for dtype in ["fp32", "bf16"] {
        let configuration = configuration(dtype)?;
        let generation = "1".repeat(64);
        let records = fixture::records(&configuration, &generation, &"a".repeat(64), 15)?;
        let output = records
            .iter()
            .find(|record| record.name().as_str() == "output_gradient")
            .ok_or("output")?;
        let mut wrong_ordinal = records.clone();
        let index = wrong_ordinal
            .iter()
            .position(|record| record.name().as_str() == "layers.00000000.activation_gradient")
            .ok_or("layer")?;
        let record = &wrong_ordinal[index];
        wrong_ordinal[index] = fixture::record(
            "layers.00000099.activation_gradient",
            record.data_type(),
            record.dimensions(),
            record.payload(),
        )?;
        let copies = [
            fixture::replace(
                &records,
                "output_gradient",
                output.data_type(),
                &[2, 1],
                output.payload(),
            )?,
            fixture::replace(
                &records,
                "per_sample_loss",
                ElementDataType::BFloat16,
                &[1],
                &0x3fc0_u16.to_le_bytes(),
            )?,
            fixture::replace(
                &records,
                "metadata.capture_numeric_trace",
                ElementDataType::Unsigned8,
                &[1],
                &[0],
            )?,
            wrong_ordinal,
        ];
        for copy in copies {
            // When: a canonical container breaks exactly one closed raw-capture record.
            let failure = fixture::decode(&configuration, copy, &generation)
                .err()
                .ok_or("accepted malformed capture")?;
            // Then: malformed supplied evidence is an authentication failure, never NoEvidence.
            assert_eq!(failure.class, OperationFailureClass::Io);
        }
    }
    Ok(())
}

#[test]
fn should_validate_complete_physical_claims_when_a_report_carries_an_unconsumed_sibling()
-> Result<(), Box<dyn Error>> {
    // Given: real canonical TensorPack inventory, which supplies no numeric port without bytes.
    let records = fixture::records(
        &configuration("fp32")?,
        &"1".repeat(64),
        &"a".repeat(64),
        15,
    )?;
    let bytes = encode_tensorpack(records)?;
    let inventory = snapshot_record_inventory(
        &bytes,
        &[ElementDataType::Unsigned8, ElementDataType::Binary32],
    )?;
    let count = bytes.len().to_string();
    inspect_record_inventory::validate(&inventory, &count, "diagnostic_capture")
        .map_err(|error| error.message)?;
    let ProtocolJsonValue::Array(rows) = &inventory else {
        return Err("rows".into());
    };
    let mut cases = vec![
        ProtocolJsonValue::Array(vec![ProtocolJsonValue::Null].into_boxed_slice()),
        ProtocolJsonValue::Array(vec![rows[0].clone(), rows[0].clone()].into_boxed_slice()),
    ];
    for (name, value) in [
        ("dtype_code", ProtocolJsonValue::Number("99".into())),
        (
            "shape_dimensions",
            ProtocolJsonValue::Array(
                vec![ProtocolJsonValue::String("01".into())].into_boxed_slice(),
            ),
        ),
        ("payload_byte_count", ProtocolJsonValue::String("0".into())),
        (
            "payload_offset_bytes",
            ProtocolJsonValue::String("0".into()),
        ),
    ] {
        let mut copy = rows.to_vec();
        let ProtocolJsonValue::Object(fields) = &mut copy[0] else {
            return Err("record".into());
        };
        fields
            .iter_mut()
            .find(|(key, _)| key.as_ref() == name)
            .ok_or("member")?
            .1 = value;
        cases.push(ProtocolJsonValue::Array(copy.into_boxed_slice()));
    }
    for copy in cases {
        // When: the representation is admitted independently of any supplied numeric payload.
        let failure = inspect_record_inventory::validate(&copy, &count, "diagnostic_capture")
            .err()
            .ok_or("accepted malformed sibling")?;
        // Then: malformed sibling evidence cannot hide inside an otherwise valid producer report.
        assert_eq!(failure.class, OperationFailureClass::Io);
    }
    assert!(inspect_record_inventory::validate(&inventory, "01", "diagnostic_capture").is_err());
    assert!(inspect_record_inventory::validate(&inventory, &count, "gradient_snapshot").is_err());
    Ok(())
}
