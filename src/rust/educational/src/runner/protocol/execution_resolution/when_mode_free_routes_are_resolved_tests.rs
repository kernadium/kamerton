//! Current route and unknown-alias controls remain test-only.
use super::{ExecutionIdentityField, RequestDispatchError, admitted_executions, resolve_execution};
#[test]
fn should_admit_current_offerings_without_aliases_when_mode_free_routes_are_resolved()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the entire actual educational source offering, without runtime execution.
    for route in admitted_executions() {
        // When: current eleven-field identities enter the ordinary resolver.
        // Then: they resolve to their existing arithmetic profile.
        assert!(resolve_execution(&route).is_ok());
        for suffix in ["suffix_a", "suffix_b"] {
            let kamerton_contracts::v1::ProtocolJsonValue::Object(mut members) =
                route.to_protocol_json()
            else {
                return Err("execution object".into());
            };
            let (_, id) = members
                .iter_mut()
                .find(|(name, _)| name.as_ref() == "configuration_id")
                .ok_or("configuration id")?;
            *id = kamerton_contracts::v1::ProtocolJsonValue::String(
                format!("{}_{suffix}", route.configuration_id()).into(),
            );
            let unknown = kamerton_contracts::v1::request_schema::parse_execution(
                kamerton_contracts::v1::ProtocolJsonValue::Object(members),
            )?;
            // No suffixed alias, substitution, or fallback selector is accepted.
            assert!(matches!(
                resolve_execution(&unknown),
                Err(RequestDispatchError::UnsupportedExecutionIdentity(
                    ExecutionIdentityField::ConfigurationId
                ))
            ));
        }
    }
    Ok(())
}
