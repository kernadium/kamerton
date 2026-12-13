//! Complete source-offering equality; no default route, preview registration, or qualification.

use super::{admits_protocol, offered_executions};
use kamerton_contracts::v1::{ProtocolJsonValue, request_schema};
use rstest::rstest;
use std::error::Error;

#[test]
fn should_refuse_unknown_suffixes_when_all_current_routes_are_admitted()
-> Result<(), Box<dyn Error>> {
    // Given: the complete portable route denominator.
    for route in offered_executions()? {
        let current = route.to_protocol_execution();
        assert!(admits_protocol(&current));
        for suffix in ["suffix_a", "suffix_b"] {
            assert!(!current.configuration_id().ends_with(&format!("_{suffix}")));
            let ProtocolJsonValue::Object(mut members) = current.to_protocol_json() else {
                return Err("execution object".into());
            };
            let (_, id) = members
                .iter_mut()
                .find(|(name, _)| name.as_ref() == "configuration_id")
                .ok_or("configuration id")?;
            *id = ProtocolJsonValue::String(
                format!("{}_{suffix}", current.configuration_id()).into(),
            );
            // When: each suffixed label is joined against the current source offering.
            // Then: it cannot alias the route, even on identical other fields.
            assert!(!admits_protocol(&request_schema::parse_execution(
                ProtocolJsonValue::Object(members)
            )?));
        }
    }
    Ok(())
}

#[test]
fn should_admit_only_complete_source_offerings_when_portable_routes_are_projected()
-> Result<(), Box<dyn Error>> {
    // Given: both actual implemented compute-storage configurations.
    let offerings = offered_executions()?;
    // When: the configuration-owned transport projects every execution field without selection.
    let routes: Vec<_> = offerings
        .iter()
        .map(|route| route.to_protocol_execution())
        .collect();
    // Then: exact identities join the owner resolver and remain distinct without fallback.
    assert_eq!(routes.len(), 2);
    assert!(routes.iter().all(admits_protocol));
    assert_eq!(routes[0].compute_dtype(), "bf16");
    assert_eq!(routes[0].storage_dtype(), "bf16");
    assert_eq!(routes[1].compute_dtype(), "fp32");
    assert_eq!(routes[1].storage_dtype(), "fp32");
    assert!(
        routes
            .iter()
            .all(|route| route.provider_id() == "project_owned_portable")
    );
    Ok(())
}

#[rstest]
#[case::engine("engine_id", "rust_educational")]
#[case::backend("backend_id", "cpu_scalar")]
#[case::provider("provider_id", "project_owned_scalar")]
#[case::configuration("configuration_id", "foreign_configuration")]
#[case::target("target_id", "other_cpu")]
#[case::device("device_id", "other_host")]
#[case::master("master_dtype", "bf16")]
#[case::compute("compute_dtype", "fp16")]
#[case::accumulator("accumulation_dtype", "fp64")]
#[case::storage("storage_dtype", "fp32")]
#[case::materialization("materialization_permission", "allow")]
fn should_refuse_without_substitution_when_any_admitted_route_field_differs(
    #[case] field: &str,
    #[case] foreign: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the complete BF16 portable offering.
    let offering = offered_executions()?[0].to_protocol_execution();
    let ProtocolJsonValue::Object(mut members) = offering.to_protocol_json() else {
        return Err("execution projection is not an object".into());
    };
    // When: one exact field is changed.
    let (_, value) = members
        .iter_mut()
        .find(|(name, _)| name.as_ref() == field)
        .ok_or("execution field absent")?;
    *value = ProtocolJsonValue::String(foreign.into());
    let mutated = request_schema::parse_execution(ProtocolJsonValue::Object(members))?;
    // Then: the entire offering refuses; no unknown-route, FP16, or provider fallback is selected.
    assert!(!admits_protocol(&mutated), "{field}");
    Ok(())
}

#[rstest]
#[case::unknown_route_a("unknown_route_a", "unknown_provider_a")]
#[case::unknown_route_b("unknown_route_b", "unknown_route_b")]
fn should_refuse_unknown_routes_without_substituting_the_portable_route(
    #[case] unknown_configuration: &str,
    #[case] unknown_provider: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: each real portable dtype and an unregistered configuration and provider identity.
    for offering in offered_executions()? {
        let current = offering.to_protocol_execution();
        let ProtocolJsonValue::Object(mut members) = current.to_protocol_json() else {
            return Err("execution projection is not an object".into());
        };
        for (field, value) in members.iter_mut() {
            match field.as_ref() {
                "provider_id" => {
                    *value = ProtocolJsonValue::String(
                        format!("project_owned_{unknown_provider}").into(),
                    )
                }
                "configuration_id" => {
                    *value = ProtocolJsonValue::String(
                        format!(
                            "rust_optimized_cpu_{unknown_configuration}_{}",
                            current.compute_dtype()
                        )
                        .into(),
                    )
                }
                _ => {}
            }
        }
        // When: the unregistered tuple reaches exact source admission.
        let unknown = request_schema::parse_execution(ProtocolJsonValue::Object(members))?;
        // Then: it refuses, rather than becoming an alias or a narrower fallback.
        assert!(!admits_protocol(&unknown));
        assert!(admits_protocol(&current));
    }
    Ok(())
}
