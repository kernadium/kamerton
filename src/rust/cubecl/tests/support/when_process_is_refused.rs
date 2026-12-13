//! Black-box refusal, not-implemented and create-once outcomes of the rust_cubecl executable.

use std::error::Error;

use super::PARAMETER_ROLES;
use super::process_fixture::{
    ProcessDirectory, graph_only_configuration, init_outputs, init_request, input_reference,
    request, seed_input,
};

struct NotImplementedCase {
    case_id: &'static str,
    verb: &'static str,
    empty_configuration: bool,
    outputs: &'static str,
}

const NOT_IMPLEMENTED_CASES: [NotImplementedCase; 1] = [NotImplementedCase {
    case_id: "selftest",
    verb: "selftest",
    empty_configuration: true,
    outputs: "",
}];

#[test]
fn should_report_operation_not_implemented_when_selftest_projection_is_not_activated()
-> Result<(), Box<dyn Error>> {
    for case in &NOT_IMPLEMENTED_CASES {
        // Given: an admitted selftest envelope whose public result projection is not activated.
        let directory = ProcessDirectory::new()?;
        let configuration = if case.empty_configuration {
            "{}".to_owned()
        } else {
            graph_only_configuration()
        };
        let verb_request = request(case.verb, &configuration, "", case.outputs);

        // When: the executable executes its bounded selftest and reaches that publication seam.
        let output = directory.run(case.verb, &verb_request)?;

        // Then: a valid failed report names the exact reached route and nothing else commits.
        assert_eq!(output.status.code(), Some(1), "{}", case.case_id);
        let report = directory.report()?;
        assert!(report.contains("\"reason_code\":\"operation_not_implemented\""));
        let route = format!("\"reached_route\":\"rust_cubecl.{}\"", case.verb);
        assert!(report.contains(&route), "{}", case.case_id);
        assert!(report.contains("\"outputs\":[]"), "{}", case.case_id);
    }
    Ok(())
}

struct UnreportedCase {
    case_id: &'static str,
    arguments: &'static [&'static str],
    request: &'static str,
    exit_code: i32,
}

const UNREPORTED_CASES: [UnreportedCase; 6] = [
    UnreportedCase {
        case_id: "unregistered_verb",
        arguments: &[
            "unknown-verb-a",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ],
        request: "{}",
        exit_code: 2,
    },
    UnreportedCase {
        case_id: "missing_report_flag",
        arguments: &["init", "--request", "request.json"],
        request: "{}",
        exit_code: 2,
    },
    UnreportedCase {
        case_id: "unknown_verb",
        arguments: &[
            "fine-tune",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ],
        request: "{}",
        exit_code: 2,
    },
    UnreportedCase {
        case_id: "malformed_json",
        arguments: &[
            "init",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ],
        request: r#"{"contract_id":"#,
        exit_code: 4,
    },
    UnreportedCase {
        case_id: "duplicate_member",
        arguments: &[
            "init",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ],
        request: r#"{"verb":"init","verb":"init"}"#,
        exit_code: 4,
    },
    UnreportedCase {
        case_id: "schema_violation",
        arguments: &[
            "init",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ],
        request: r#"{"verb":"init"}"#,
        exit_code: 2,
    },
];

#[test]
fn should_refuse_without_a_report_when_invocation_or_request_bytes_are_invalid()
-> Result<(), Box<dyn Error>> {
    for case in &UNREPORTED_CASES {
        // Given: an argument vector or request that cannot be bound to a report plan.
        let directory = ProcessDirectory::new()?;
        directory.write("request.json", case.request.as_bytes())?;

        // When: the executable runs from the request directory.
        let output = directory.run_arguments(case.arguments)?;

        // Then: the exit class is exact and no report or output is published.
        assert_eq!(
            output.status.code(),
            Some(case.exit_code),
            "{}",
            case.case_id
        );
        assert!(!directory.exists("outputs/report.json"), "{}", case.case_id);
        assert!(output.stdout.is_empty(), "{}", case.case_id);
    }
    Ok(())
}

#[test]
fn should_refuse_without_a_report_when_the_execution_identity_is_not_offered()
-> Result<(), Box<dyn Error>> {
    // Given: an init request whose bf16 configuration ID contradicts its fp32 dtype tuple.
    let directory = ProcessDirectory::new()?;
    let init = init_request(&directory, &graph_only_configuration(), &PARAMETER_ROLES)?
        .replace("rust_cubecl_cubecl_hip_fp32", "rust_cubecl_cubecl_hip_bf16");

    // When: the executable resolves the requested execution.
    let output = directory.run("init", &init)?;

    // Then: it refuses the inconsistent identity without substituting either offered route.
    assert_eq!(output.status.code(), Some(2));
    assert!(!directory.exists("outputs/report.json"));
    assert!(!directory.exists("outputs/initial_parameters.bin"));
    Ok(())
}

#[test]
fn should_refuse_before_device_dispatch_when_an_unregistered_cpu_configuration_is_requested()
-> Result<(), Box<dyn Error>> {
    for dtype in ["fp32", "bf16"] {
        // Given: a valid init envelope with only its configuration ID changed to an unregistered CPU ID.
        let directory = ProcessDirectory::new()?;
        let init = init_request(&directory, &graph_only_configuration(), &PARAMETER_ROLES)?
            .replace(
                "rust_cubecl_cubecl_hip_fp32",
                &format!("rust_cubecl_cubecl_cpu_{dtype}"),
            );
        // When: the shipped executable resolves that requested identity.
        let output = directory.run("init", &init)?;
        // Then: both CPU variants return a usage error before any report or device output.
        assert_eq!(output.status.code(), Some(2), "{dtype}");
        assert!(!directory.exists("outputs/report.json"), "{dtype}");
        assert!(
            !directory.exists("outputs/initial_parameters.bin"),
            "{dtype}"
        );
    }
    Ok(())
}

struct UsageCase {
    case_id: &'static str,
    original: &'static str,
    replacement: &'static str,
}

const USAGE_CASES: [UsageCase; 4] = [
    UsageCase {
        case_id: "configuration_names_another_engine",
        original: r#""execution_configuration":{"accumulation_dtype":"fp32","backend_id":"cubecl_hip""#,
        replacement: r#""execution_configuration":{"accumulation_dtype":"fp32","backend_id":"cubecl_cpu""#,
    },
    UsageCase {
        case_id: "workload_is_present",
        original: r#""workload_configuration":null"#,
        replacement: r#""workload_configuration":{"batch_size":1,"loss_identity":"mean_squared_error"}"#,
    },
    UsageCase {
        case_id: "record_output_is_absent",
        original: r#",{"contract_id":"kamerton:initialization:1.0","media_type":"application/json","name":"initialization_record","path":"outputs/initialization_record.bin"}"#,
        replacement: "",
    },
    UsageCase {
        case_id: "substitution_is_requested",
        original: r#""allow_substitution":false"#,
        replacement: r#""allow_substitution":true"#,
    },
];

#[test]
fn should_publish_a_usage_report_when_init_contradicts_its_closed_shape()
-> Result<(), Box<dyn Error>> {
    for case in &USAGE_CASES {
        // Given: an init request with one contradiction and a resolvable execution identity.
        let directory = ProcessDirectory::new()?;
        let exact = init_request(&directory, &graph_only_configuration(), &PARAMETER_ROLES)?;
        assert!(exact.contains(case.original), "{}", case.case_id);
        let contradicted = exact.replacen(case.original, case.replacement, 1);

        // When: the executable admits the request semantically.
        let output = directory.run("init", &contradicted)?;

        // Then: a usage report commits and no initialization output exists.
        assert_eq!(output.status.code(), Some(2), "{}", case.case_id);
        let report = directory.report()?;
        assert!(report.contains("\"status\":\"usage_or_configuration_error\""));
        assert!(report.contains("\"inputs\":[]"), "{}", case.case_id);
        assert!(!directory.exists("outputs/initial_parameters.bin"));
    }
    Ok(())
}

#[test]
fn should_refuse_before_publication_when_the_seed_identity_differs() -> Result<(), Box<dyn Error>> {
    // Given: an init request whose declared seed digest names different bytes.
    let directory = ProcessDirectory::new()?;
    let init = init_request(&directory, &graph_only_configuration(), &PARAMETER_ROLES)?;
    directory.write("seed.json", &seed_input(0x124))?;

    // When: the executable authenticates declared inputs before routing.
    let output = directory.run("init", &init)?;

    // Then: it exits with the format class and publishes neither a report nor an output.
    assert_eq!(output.status.code(), Some(4));
    assert!(!directory.exists("outputs/report.json"));
    assert!(!directory.exists("outputs/initial_parameters.bin"));
    Ok(())
}

#[test]
fn should_publish_a_format_report_when_the_authenticated_seed_is_not_canonical()
-> Result<(), Box<dyn Error>> {
    // Given: correctly declared seed bytes that are not the canonical sixteen-digit record.
    let directory = ProcessDirectory::new()?;
    let seed = br#"{"parameter_seed":"0x123"}"#;
    directory.write("seed.json", seed)?;
    let init = request(
        "init",
        &graph_only_configuration(),
        &input_reference("initialization_input", "seed.json", seed),
        &init_outputs(&PARAMETER_ROLES),
    );

    // When: init admits the authenticated seed record.
    let output = directory.run("init", &init)?;

    // Then: the format outcome is reported and no parameters are published.
    assert_eq!(output.status.code(), Some(4));
    let report = directory.report()?;
    assert!(report.contains("\"reason_code\":\"invalid_initialization_input\""));
    assert!(!directory.exists("outputs/initial_parameters.bin"));
    Ok(())
}

#[test]
fn should_leave_an_existing_destination_unchanged_when_create_once_publication_refuses()
-> Result<(), Box<dyn Error>> {
    // Given: an exact init request whose parameter destination is already occupied.
    let directory = ProcessDirectory::new()?;
    let init = init_request(&directory, &graph_only_configuration(), &PARAMETER_ROLES)?;
    directory.write("outputs/initial_parameters.bin", b"incumbent")?;

    // When: the executable tries to publish the complete set.
    let output = directory.run("init", &init)?;

    // Then: nothing is overwritten and no report commits a partial set.
    assert_eq!(output.status.code(), Some(4));
    assert_eq!(
        directory.read("outputs/initial_parameters.bin")?,
        b"incumbent"
    );
    assert!(!directory.exists("outputs/initialization_record.bin"));
    assert!(!directory.exists("outputs/report.json"));
    Ok(())
}
