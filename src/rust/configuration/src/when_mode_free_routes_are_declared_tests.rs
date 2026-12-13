//! Mode-free carriers and nonaffirmative route repeatability controls; no numerical oracle.

use crate::{AdmittedConfiguration, configuration_sha256, test_support::GRAPH_ONLY};
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues, ExecutionConfiguration,
    NON_FINITE_EXIT_CODE, NON_FINITE_STATUS, ProtocolJsonValue, TrainingStateResidencyInventory,
    TrainingStateResidencyRow, TrainingStateResidencyStatus, canonicalize_protocol_json,
    parse_json, request_schema, serialize_report,
};
use std::error::Error;

fn configuration() -> Result<AdmittedConfiguration, Box<dyn Error>> {
    Ok(AdmittedConfiguration::admit(
        GRAPH_ONLY,
        GRAPH_ONLY.len() as u64,
        &configuration_sha256(GRAPH_ONLY),
    )?)
}

type Members = [(Box<str>, ProtocolJsonValue)];

fn fields(value: &ProtocolJsonValue) -> Result<&Members, Box<dyn Error>> {
    value
        .object_members()
        .ok_or_else(|| "expected object".into())
}

fn member<'a>(
    value: &'a ProtocolJsonValue,
    name: &str,
) -> Result<&'a ProtocolJsonValue, Box<dyn Error>> {
    fields(value)?
        .iter()
        .find(|(key, _)| key.as_ref() == name)
        .map(|(_, value)| value)
        .ok_or_else(|| format!("missing {name}").into())
}

#[test]
fn should_preserve_all_eleven_fields_when_carriers_are_projected() -> Result<(), Box<dyn Error>> {
    // Given: a current local configuration with the closed eleven-field execution identity.
    let admitted = configuration()?;
    let execution = admitted.execution_configuration().to_protocol_execution();
    // When: configuration, request DTO and resolved DTO each project the same identity.
    let serialized = parse_json(&admitted.serialize()?)?;
    let encoded = execution.to_protocol_json();
    assert_eq!(request_schema::parse_execution(encoded.clone())?, execution);
    assert_eq!(
        canonicalize_protocol_json(member(&serialized, "execution_configuration")?)?,
        canonicalize_protocol_json(&encoded)?,
    );
    // Then: all eleven identity fields survive unchanged.
    let mut names: Vec<_> = fields(&encoded)?
        .iter()
        .map(|(name, _)| name.as_ref())
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "accumulation_dtype",
            "backend_id",
            "compute_dtype",
            "configuration_id",
            "device_id",
            "engine_id",
            "master_dtype",
            "materialization_permission",
            "provider_id",
            "storage_dtype",
            "target_id",
        ]
    );
    Ok(())
}

#[test]
fn should_refuse_unknown_execution_field_when_either_closed_wire_reader_is_used()
-> Result<(), Box<dyn Error>> {
    // Given: unregistered execution selector values, authenticated only at their exact mutated bytes.
    for selector in ["unknown_selector_a", "unknown_selector_b"] {
        let current = std::str::from_utf8(GRAPH_ONLY)?;
        let mutated = current.replace(
            "\"master_dtype\":",
            &format!("\"extra_selector\":\"{selector}\",\"master_dtype\":"),
        );
        let digest = configuration_sha256(mutated.as_bytes());
        assert_eq!(
            AdmittedConfiguration::admit(mutated.as_bytes(), mutated.len() as u64, &digest).err(),
            Some(crate::ConfigurationError::Syntax(
                "configuration fields or syntax are not canonical"
            )),
        );
        let ProtocolJsonValue::Object(members) = configuration()?
            .execution_configuration()
            .to_protocol_execution()
            .to_protocol_json()
        else {
            return Err("execution object".into());
        };
        let mut members = members.into_vec();
        members.push((
            "extra_selector".into(),
            ProtocolJsonValue::String(selector.into()),
        ));
        // When: each closed wire reader receives the unregistered selector.
        // Then: neither accepts the unknown field.
        assert_eq!(
            request_schema::parse_execution(ProtocolJsonValue::Object(members.into_boxed_slice()))
                .err(),
            Some(kamerton_contracts::v1::RequestParseError::Schema(
                "request contains an unknown field"
            )),
        );
    }
    Ok(())
}

#[test]
fn should_keep_real_numeric_prerequisites_when_mode_is_absent() -> Result<(), Box<dyn Error>> {
    // Given: one valid mode-free configuration and independent real numeric prerequisites.
    let current = std::str::from_utf8(GRAPH_ONLY)?;
    for (before, after, expected) in [
        (
            "\"master_dtype\":\"fp32\"",
            "\"master_dtype\":\"bf16\"",
            "master_dtype must be fp32",
        ),
        (
            "\"compute_dtype\":\"bf16\"",
            "\"compute_dtype\":\"fp64\"",
            "compute and storage data types cannot be fp64",
        ),
        (
            "\"storage_dtype\":\"bf16\"",
            "\"storage_dtype\":\"fp64\"",
            "compute and storage data types cannot be fp64",
        ),
        (
            "\"accumulation_dtype\":\"fp64\"",
            "\"accumulation_dtype\":\"bf16\"",
            "accumulation_dtype must be fp32 or fp64",
        ),
    ] {
        let changed = current.replace(before, after);
        assert_ne!(changed, current);
        // When: the selector-free reader receives each numeric prerequisite violation.
        // Then: the actual numeric/state laws still refuse it.
        assert_eq!(
            AdmittedConfiguration::admit(
                changed.as_bytes(),
                changed.len() as u64,
                &configuration_sha256(changed.as_bytes())
            )
            .err(),
            Some(crate::ConfigurationError::Semantic(expected)),
        );
    }
    Ok(())
}

fn routes() -> Result<Vec<ExecutionConfiguration>, Box<dyn Error>> {
    // Synthetic complete identities exercise the shared family projection, not actual GPU execution.
    [
        "rust_educational",
        "rust_optimized",
        "rust_burn",
        "rust_cubecl",
    ]
    .into_iter()
    .map(|engine| {
        let ProtocolJsonValue::Object(mut members) = configuration()?
            .execution_configuration()
            .to_protocol_execution()
            .to_protocol_json()
        else {
            return Err("execution object".into());
        };
        for (name, value) in members.iter_mut() {
            if name.as_ref() == "engine_id" || name.as_ref() == "configuration_id" {
                *value = ProtocolJsonValue::String(engine.into());
            }
        }
        Ok(request_schema::parse_execution(ProtocolJsonValue::Object(
            members,
        ))?)
    })
    .collect()
}

#[test]
fn should_declare_unassessed_repeatability_when_residency_is_projected()
-> Result<(), Box<dyn Error>> {
    // Given: an intentionally reversed complete family denominator and varied residency statuses.
    let mut routes = routes()?;
    routes.reverse();
    let inventory = TrainingStateResidencyInventory::new(
        &routes,
        routes
            .iter()
            .enumerate()
            .map(|(index, route)| {
                TrainingStateResidencyRow::new(
                    route.clone(),
                    if index % 2 == 0 {
                        TrainingStateResidencyStatus::NotStarted
                    } else {
                        TrainingStateResidencyStatus::Implemented
                    },
                )
            })
            .collect(),
    )?;
    // When: the shared owner projects declarations without executing or importing an assessment.
    let ProtocolJsonValue::Array(residency) = inventory.to_protocol_json() else {
        return Err("residency array".into());
    };
    let ProtocolJsonValue::Array(repeatability) =
        inventory.default_repeatability_to_protocol_json()
    else {
        return Err("repeatability array".into());
    };
    assert_eq!(repeatability.len(), routes.len());
    // Then: no missing/extra route, reordered identity, fabricated passed verdict or evidence field.
    for (declared, resident) in repeatability.iter().zip(residency.iter()) {
        assert_eq!(
            member(declared, "resolved_execution")?,
            member(resident, "resolved_execution")?
        );
        assert_eq!(
            member(declared, "declaration")?,
            &ProtocolJsonValue::String("repeatable".into())
        );
        assert_eq!(
            member(declared, "status")?,
            &ProtocolJsonValue::String("not_assessed".into())
        );
        assert_eq!(fields(declared)?.len(), 3);
    }
    Ok(())
}

#[test]
fn should_publish_non_finite_exit_three_when_each_family_carrier_is_serialized()
-> Result<(), Box<dyn Error>> {
    // Given: every family carrier, independently of whether a device has been assessed.
    for execution in routes()? {
        let report = EngineReport::new(EngineReportValues {
            contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
            request_id: "nonfinite-control".into(),
            request_sha256: "a".repeat(64).into(),
            verb: "train".into(),
            status: NON_FINITE_STATUS.into(),
            exit_code: NON_FINITE_EXIT_CODE,
            requested_execution: execution.clone(),
            resolved_execution: execution,
            inputs: Box::new([]),
            outputs: Box::new([]),
            refusal: None,
            error: None,
            capabilities: None,
            provenance: ProtocolJsonValue::Null,
        });
        // When: the common wire owner serializes an already-observed nonfinite failure.
        let value = parse_json(&serialize_report(&report)?)?;
        // Then: it is exit 3/non_finite on every carrier, not unknown repeatability => exit 5.
        assert_eq!(
            member(&value, "status")?,
            &ProtocolJsonValue::String("non_finite".into())
        );
        assert_eq!(
            member(&value, "exit_code")?,
            &ProtocolJsonValue::Number("3".into())
        );
        assert_eq!(member(&value, "refusal")?, &ProtocolJsonValue::Null);
        assert_eq!(fields(member(&value, "resolved_execution")?)?.len(), 11);
    }
    Ok(())
}
