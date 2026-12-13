//! Native dispatch admission and execution resolution for the rust_cubecl process route.

use std::error::Error;

use crate::engine::CubeClRuntimeRoute;

use super::request_test_support::EXECUTION;
use super::{DispatchRoute, ExecutionIdentityField, RequestDispatchError, dispatch, parse_request};

fn request_text(verb: &str, execution: &str) -> String {
    format!(
        r#"{{"allow_substitution":false,"configuration":{{"placeholder":true}},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"{verb}-1","requested_execution":{execution},"verb":"{verb}"}}"#
    )
}

fn dispatched(
    text: &str,
) -> Result<Result<(DispatchRoute, CubeClRuntimeRoute), RequestDispatchError>, Box<dyn Error>> {
    let request = parse_request(text.as_bytes())?;
    Ok(dispatch(&request, |selection| {
        (selection.route(), selection.resolved_execution())
    }))
}

#[cfg(feature = "hip")]
#[test]
fn should_select_the_hip_route_when_every_execution_field_is_offered() -> Result<(), Box<dyn Error>>
{
    // Given: one forward envelope naming exactly the offered HIP execution identity.
    let text = request_text("forward", EXECUTION);

    // When: dispatch admits it.
    let observed = dispatched(&text)?;

    // Then: the ordinary route and the CubeCL HIP runtime route are selected.
    assert_eq!(
        observed,
        Ok((DispatchRoute::Forward, CubeClRuntimeRoute::HipAccelerator))
    );
    Ok(())
}

#[test]
fn should_refuse_cpu_when_only_the_hip_route_is_offered() -> Result<(), Box<dyn Error>> {
    for dtype in ["fp32", "bf16"] {
        // Given: an otherwise offered identity naming an unregistered CPU configuration.
        let execution = EXECUTION.replace(
            "rust_cubecl_cubecl_hip_fp32",
            &format!("rust_cubecl_cubecl_cpu_{dtype}"),
        );
        let text = request_text("forward", &execution);
        // When: ordinary dispatch resolves the requested configuration before runtime work.
        let observed = dispatched(&text)?;
        // Then: neither CPU variant can reach an operation or substitute HIP.
        assert_eq!(
            observed,
            Err(RequestDispatchError::UnsupportedExecutionIdentity(
                ExecutionIdentityField::ConfigurationId
            )),
            "{dtype}"
        );
    }
    Ok(())
}

#[cfg(feature = "hip")]
struct FieldCase {
    case_id: &'static str,
    original: &'static str,
    replacement: &'static str,
    field: ExecutionIdentityField,
}

#[cfg(feature = "hip")]
const FIELD_CASES: [FieldCase; 11] = [
    FieldCase {
        case_id: "configuration",
        original: r#""configuration_id":"rust_cubecl_cubecl_hip_fp32""#,
        replacement: r#""configuration_id":"rust_cubecl_cubecl_hip_fp16""#,
        field: ExecutionIdentityField::ConfigurationId,
    },
    FieldCase {
        case_id: "engine",
        original: r#""engine_id":"rust_cubecl""#,
        replacement: r#""engine_id":"rust_burn""#,
        field: ExecutionIdentityField::EngineId,
    },
    FieldCase {
        case_id: "backend",
        original: r#""backend_id":"cubecl_hip""#,
        replacement: r#""backend_id":"cubecl_cpu""#,
        field: ExecutionIdentityField::BackendId,
    },
    FieldCase {
        case_id: "provider",
        original: r#""provider_id":"project_owned_cubecl""#,
        replacement: r#""provider_id":"vendor_blas""#,
        field: ExecutionIdentityField::ProviderId,
    },
    FieldCase {
        case_id: "target",
        original: r#""target_id":"hip""#,
        replacement: r#""target_id":"gfx1151""#,
        field: ExecutionIdentityField::TargetId,
    },
    FieldCase {
        case_id: "device",
        original: r#""device_id":"hip_device_0""#,
        replacement: r#""device_id":"hip_device_1""#,
        field: ExecutionIdentityField::DeviceId,
    },
    FieldCase {
        case_id: "master",
        original: r#""master_dtype":"fp32""#,
        replacement: r#""master_dtype":"bf16""#,
        field: ExecutionIdentityField::MasterDataType,
    },
    FieldCase {
        case_id: "compute",
        original: r#""compute_dtype":"fp32""#,
        replacement: r#""compute_dtype":"bf16""#,
        field: ExecutionIdentityField::ComputeDataType,
    },
    FieldCase {
        case_id: "accumulation",
        original: r#""accumulation_dtype":"fp32""#,
        replacement: r#""accumulation_dtype":"fp64""#,
        field: ExecutionIdentityField::AccumulationDataType,
    },
    FieldCase {
        case_id: "storage",
        original: r#""storage_dtype":"fp32""#,
        replacement: r#""storage_dtype":"bf16""#,
        field: ExecutionIdentityField::StorageDataType,
    },
    FieldCase {
        case_id: "materialization",
        original: r#""materialization_permission":"forbid""#,
        replacement: r#""materialization_permission":"permit""#,
        field: ExecutionIdentityField::MaterializationPermission,
    },
];

#[cfg(feature = "hip")]
#[test]
fn should_name_the_contradicted_field_when_one_execution_field_is_not_offered()
-> Result<(), Box<dyn Error>> {
    for case in &FIELD_CASES {
        // Given: the offered identity with exactly one field changed.
        assert!(EXECUTION.contains(case.original), "{}", case.case_id);
        let execution = EXECUTION.replacen(case.original, case.replacement, 1);
        let text = request_text("forward", &execution);

        // When: dispatch resolves the execution identity.
        let observed = dispatched(&text)?;

        // Then: that exact field is refused and the handler never runs.
        assert_eq!(
            observed,
            Err(RequestDispatchError::UnsupportedExecutionIdentity(
                case.field
            )),
            "{}",
            case.case_id
        );
    }
    Ok(())
}

struct EnvelopeCase {
    case_id: &'static str,
    original: &'static str,
    replacement: &'static str,
    refusal: RequestDispatchError,
}

const ENVELOPE_CASES: [EnvelopeCase; 5] = [
    EnvelopeCase {
        case_id: "unknown_verb",
        original: r#""verb":"forward""#,
        replacement: r#""verb":"fine-tune""#,
        refusal: RequestDispatchError::UnsupportedVerb,
    },
    EnvelopeCase {
        case_id: "noncanonical_request_id",
        original: r#""request_id":"forward-1""#,
        replacement: r#""request_id":"Forward-1""#,
        refusal: RequestDispatchError::NoncanonicalRequestId,
    },
    EnvelopeCase {
        case_id: "substitution",
        original: r#""allow_substitution":false"#,
        replacement: r#""allow_substitution":true"#,
        refusal: RequestDispatchError::SubstitutionNotAllowed,
    },
    EnvelopeCase {
        case_id: "blank_output_directory",
        original: r#""output_directory":"outputs""#,
        replacement: r#""output_directory":"  ""#,
        refusal: RequestDispatchError::EmptyOutputDirectory,
    },
    EnvelopeCase {
        case_id: "configuration_array",
        original: r#""configuration":{"placeholder":true}"#,
        replacement: r#""configuration":[]"#,
        refusal: RequestDispatchError::ConfigurationMustBeObject,
    },
];

#[test]
fn should_refuse_before_the_handler_when_the_envelope_is_not_admitted() -> Result<(), Box<dyn Error>>
{
    for case in &ENVELOPE_CASES {
        // Given: an otherwise admitted envelope with one contradiction.
        let exact = request_text("forward", EXECUTION);
        assert!(exact.contains(case.original), "{}", case.case_id);
        let text = exact.replacen(case.original, case.replacement, 1);

        // When: dispatch admits the request.
        let observed = dispatched(&text)?;

        // Then: the exact typed refusal is returned without invoking the handler.
        assert_eq!(observed, Err(case.refusal), "{}", case.case_id);
    }
    Ok(())
}
