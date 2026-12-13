//! Closed statuses, complete route equality and canonical ordering of the training-state residency representation.

use super::*;
use crate::v1::ExecutionConfigurationValues;
use std::error::Error;

fn route(dtype: &str) -> ExecutionConfiguration {
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "test_engine".into(),
        backend_id: "cpu".into(),
        provider_id: "test_provider".into(),
        configuration_id: format!("test_{dtype}").into(),

        target_id: "cpu".into(),
        device_id: "host_cpu".into(),
        master_dtype: "fp32".into(),
        compute_dtype: dtype.into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: dtype.into(),
        materialization_permission: "forbid".into(),
    })
}

fn inventory(
    routes: &[ExecutionConfiguration],
) -> Result<TrainingStateResidencyInventory, CapabilityContractError> {
    TrainingStateResidencyInventory::new(
        routes,
        routes
            .iter()
            .cloned()
            .map(|route| {
                TrainingStateResidencyRow::new(route, TrainingStateResidencyStatus::NotStarted)
            })
            .collect(),
    )
}

#[test]
fn should_roundtrip_the_exact_closed_inventory_in_full_execution_digest_order()
-> Result<(), Box<dyn Error>> {
    // Given: two complete routes supplied in reverse numerical-storage order.
    let routes = [route("fp32"), route("bf16")];
    // When: the required array is projected and decoded against the actual denominator.
    let observed = inventory(&routes)?;
    // Then: both full identities remain present and keys are ascending full SHA-256.
    assert_eq!(observed.rows().len(), 2);
    assert!(
        execution_key(observed.rows()[0].resolved_execution())?
            < execution_key(observed.rows()[1].resolved_execution())?
    );
    assert_eq!(
        TrainingStateResidencyInventory::decode(&observed.to_protocol_json(), &routes)?,
        observed
    );
    let ProtocolJsonValue::Array(mut reversed) = observed.to_protocol_json() else {
        return Err("array".into());
    };
    reversed.reverse();
    assert_eq!(
        TrainingStateResidencyInventory::decode(&ProtocolJsonValue::Array(reversed), &routes)
            .err()
            .map(|error| error.code()),
        Some("noncanonical_residency_order")
    );
    Ok(())
}

#[test]
fn should_refuse_missing_duplicate_extra_and_same_label_foreign_execution_rows()
-> Result<(), Box<dyn Error>> {
    // Given: a real complete two-route denominator and mutations retaining the same route label.
    let routes = [route("fp32"), route("bf16")];
    let row =
        |route| TrainingStateResidencyRow::new(route, TrainingStateResidencyStatus::Implemented);
    // When: cardinality and every full execution field are checked, not just configuration_id.
    assert!(TrainingStateResidencyInventory::new(&routes, vec![]).is_err());
    assert!(TrainingStateResidencyInventory::new(&routes, vec![row(routes[0].clone())]).is_err());
    assert!(
        TrainingStateResidencyInventory::new(
            &routes,
            vec![row(routes[0].clone()), row(routes[0].clone())]
        )
        .is_err()
    );
    let ProtocolJsonValue::Object(original) = routes[0].to_protocol_json() else {
        return Err("execution".into());
    };
    for index in 0..original.len() {
        let mut changed = original.clone();
        changed[index].1 = ProtocolJsonValue::String("foreign".into());
        let ProtocolJsonValue::Array(mut encoded) = inventory(&routes)?.to_protocol_json() else {
            return Err("array".into());
        };
        let ProtocolJsonValue::Object(row) = &mut encoded[0] else {
            return Err("row".into());
        };
        row[0].1 = ProtocolJsonValue::Object(changed);
        assert!(
            TrainingStateResidencyInventory::decode(&ProtocolJsonValue::Array(encoded), &routes)
                .is_err()
        );
    }
    // Then: empty inventories require exactly an empty denominator, and duplicates are never offered.
    assert_eq!(inventory(&[])?.rows().len(), 0);
    assert!(inventory(&[routes[0].clone(), routes[0].clone()]).is_err());
    assert!(TrainingStateResidencyInventory::new(&[], vec![row(routes[0].clone())]).is_err());
    Ok(())
}

#[test]
fn should_refuse_unknown_status_omission_null_extra_and_incomplete_execution()
-> Result<(), Box<dyn Error>> {
    // Given: one exact required row with a closed eleven-string execution identity.
    let routes = [route("bf16")];
    let ProtocolJsonValue::Array(original) = inventory(&routes)?.to_protocol_json() else {
        return Err("array".into());
    };
    let ProtocolJsonValue::Object(fields) = &original[0] else {
        return Err("row".into());
    };
    // When: forbidden statuses and row/identity schema substitutions enter the existing parser.
    for status in [
        "not_applicable",
        "will_not",
        "Implemented",
        "",
        "implemented ",
    ] {
        let mut changed = fields.clone();
        changed[1].1 = ProtocolJsonValue::String(status.into());
        assert!(
            TrainingStateResidencyInventory::decode(
                &ProtocolJsonValue::Array(vec![ProtocolJsonValue::Object(changed)].into()),
                &routes
            )
            .is_err()
        );
    }
    let mut null = fields.clone();
    null[1].1 = ProtocolJsonValue::Null;
    let mut missing = fields.to_vec();
    missing.pop();
    let mut extra = fields.to_vec();
    extra.push(("hardware_fact".into(), ProtocolJsonValue::Boolean(true)));
    let mut incomplete = fields.clone();
    let ProtocolJsonValue::Object(execution) = &mut incomplete[0].1 else {
        return Err("execution".into());
    };
    let mut reduced = execution.to_vec();
    reduced.pop();
    *execution = reduced.into();
    // Then: none can stand in for an exact status over one complete admitted route.
    for fields in [null, missing.into(), extra.into(), incomplete] {
        assert!(
            TrainingStateResidencyInventory::decode(
                &ProtocolJsonValue::Array(vec![ProtocolJsonValue::Object(fields)].into()),
                &routes
            )
            .is_err()
        );
    }
    assert!(TrainingStateResidencyInventory::decode(&ProtocolJsonValue::Null, &routes).is_err());
    Ok(())
}
