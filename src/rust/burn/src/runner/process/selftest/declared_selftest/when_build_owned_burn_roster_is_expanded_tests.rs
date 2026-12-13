//! Existing build-owned roster controls; no numerical or execution verdict.

use super::*;
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};

#[test]
fn should_bind_complete_current_material_to_only_the_compiled_burn_routes()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: exact governed material and independently written finite route identities.
    let mut expected_routes = Vec::new();
    if cfg!(feature = "rocm") {
        expected_routes.push(br#"{"accumulation_dtype":"fp32","backend_id":"burn_rocm","compute_dtype":"bf16","configuration_id":"rust_burn_rocm_bf16","device_id":"hip_device_0","engine_id":"rust_burn","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"burn","storage_dtype":"bf16","target_id":"hip"}"#.as_slice());
    }
    if cfg!(feature = "cpu") {
        expected_routes.push(br#"{"accumulation_dtype":"fp32","backend_id":"burn_flex","compute_dtype":"bf16","configuration_id":"rust_burn_flex_bf16","device_id":"cpu_host","engine_id":"rust_burn","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"burn","storage_dtype":"bf16","target_id":"cpu"}"#.as_slice());
        expected_routes.push(br#"{"accumulation_dtype":"fp32","backend_id":"burn_flex","compute_dtype":"fp32","configuration_id":"rust_burn_flex_fp32","device_id":"cpu_host","engine_id":"rust_burn","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"burn","storage_dtype":"fp32","target_id":"cpu"}"#.as_slice());
    }
    let roster = build_owned_roster()?;
    // When: the declaration, not its numerical answers, is decoded.
    let ProtocolJsonValue::Array(rows) = parse_json(&roster)? else {
        return Err("declared roster is not an array".into());
    };
    // Then: four common and exactly two rows per independent compiled identity are canonical.
    assert_eq!(rows.len(), 4 + 2 * expected_routes.len());
    let mut actual_routes = Vec::new();
    for row in &rows {
        let comparison = kamerton_contracts::v1::snapshot_json::field(row, "comparison")
            .ok_or("comparison absent")?;
        if let Some(observed) =
            kamerton_contracts::v1::snapshot_json::field(&comparison, "admitted_route")
        {
            actual_routes.push(canonicalize_protocol_json(&observed)?);
        }
    }
    let mut expected_rows = Vec::new();
    for route in expected_routes {
        let bytes = canonicalize_protocol_json(&parse_json(route)?)?;
        expected_rows.extend([bytes.clone(), bytes]);
    }
    actual_routes.sort();
    expected_rows.sort();
    assert_eq!(actual_routes, expected_rows);
    assert_eq!(
        canonicalize_protocol_json(&ProtocolJsonValue::Array(rows))?,
        roster
    );
    Ok(())
}

#[rstest::rstest]
#[case::absent(Vec::new())]
#[case::truncated(INVENTORY[..INVENTORY.len() - 1].to_vec())]
#[case::substituted(substituted_inventory())]
fn should_refuse_missing_or_substituted_real_inventory_before_expansion(#[case] bytes: Vec<u8>) {
    // Given: absent, truncated and same-length changed retained declaration bytes.
    // When: absent, truncated and substituted inventory bytes enter the declaration reader.
    // Then: no replacement inventory can produce a capability roster identity.
    assert!(from_inventory(&bytes).is_err());
}

fn substituted_inventory() -> Vec<u8> {
    let mut changed = INVENTORY.to_vec();
    changed[0] = b'[';
    changed
}
