//! Black-box ordinary HIP backward over the golden benign retained fp32 cells.

use std::error::Error;

use kamerton_contracts::v1::{
    ElementDataType, ProtocolJsonValue, canonicalize_protocol_json, snapshot_json::field,
};
use kamerton_cryptography::sha256_hex;

use super::forward_cases::{reshaped, with_first_value};
use super::graph_fixture::{GOLDEN_GRAPH_CASES, GraphFixture, bits, records};
use super::process_fixture::{admitted, compiled_source, parameter_fingerprint};

#[test]
fn should_publish_native_gradients_and_snapshot_when_golden_backward_executes()
-> Result<(), Box<dyn Error>> {
    for case in &GOLDEN_GRAPH_CASES {
        // Given: authenticated golden sources, twice, and a forward request on the same HIP route.
        let first = GraphFixture::backward(case)?;
        let second = GraphFixture::backward(case)?;
        let forward = GraphFixture::forward(case, true)?;

        // When: the executable runs both identical backward requests and the matching forward.
        let process = first.run("backward")?;
        let repeat = second.run("backward")?;
        let forward_process = forward.run("forward")?;

        // Then: exact structure, same-route loss consistency, repeats and snapshot authentication.
        assert_eq!(process.status.code(), Some(0), "{}", case.case_id);
        assert_eq!(repeat.status.code(), Some(0), "{}", case.case_id);
        assert_eq!(forward_process.status.code(), Some(0), "{}", case.case_id);
        assert!(process.stdout.is_empty() && process.stderr.is_empty());
        let backward_output = first.output("backward_output")?;
        let gradient_snapshot = first.output("gradient_snapshot")?;
        assert_output_records(
            &backward_output,
            &gradient_snapshot,
            first.input("parameters")?,
        )?;
        let forward_loss = records(&forward.output("loss")?)?.pop().ok_or("loss")?;
        let backward_loss = records(&backward_output)?.pop().ok_or("loss")?;
        assert_eq!(
            bits(&forward_loss),
            bits(&backward_loss),
            "{}",
            case.case_id
        );
        assert_eq!(backward_output, second.output("backward_output")?);
        assert_eq!(gradient_snapshot, second.output("gradient_snapshot")?);
        let report = first.directory.report()?;
        assert_eq!(report, second.directory.report()?);
        assert_snapshot_report(&first, &report, &gradient_snapshot)?;
        let names = [
            "backward_output.tensorpack",
            "gradient_snapshot.tensorpack",
            "report.json",
        ];
        assert_eq!(first.output_names()?, names);
    }
    Ok(())
}

fn assert_output_records(
    backward_output: &[u8],
    gradient_snapshot: &[u8],
    parameters: &[u8],
) -> Result<(), Box<dyn Error>> {
    let backward = records(backward_output)?;
    assert_eq!(backward.len(), 2);
    assert_eq!(backward[0].name().as_str(), "input_gradient");
    assert_eq!(backward[0].dimensions(), [4, 64]);
    assert_eq!(backward[0].data_type(), ElementDataType::Binary32);
    assert_eq!(backward[1].name().as_str(), "loss");
    assert!(backward[1].dimensions().is_empty());
    assert_eq!(backward[1].data_type(), ElementDataType::Binary32);
    let gradients = records(gradient_snapshot)?;
    let parameters = records(parameters)?;
    assert_eq!(gradients.len(), parameters.len());
    for parameter in &parameters {
        let name = parameter.name().as_str();
        let record = gradients
            .iter()
            .find(|record| record.name().as_str() == name)
            .ok_or("native gradient is not published")?;
        assert_eq!(record.dimensions(), parameter.dimensions());
        assert_eq!(record.data_type(), ElementDataType::Binary32);
    }
    Ok(())
}

fn assert_snapshot_report(
    fixture: &GraphFixture,
    report: &str,
    gradient_snapshot: &[u8],
) -> Result<(), Box<dyn Error>> {
    let fingerprint = parameter_fingerprint(
        fixture.input("parameters")?,
        &admitted(&fixture.configuration)?,
    )?;
    for expected in [
        "\"status\":\"success\"".to_owned(),
        "\"producer_verb\":\"backward\"".to_owned(),
        "\"type\":\"gradient_snapshot_v1\"".to_owned(),
        "\"payload_artifact_name\":\"gradient_snapshot\"".to_owned(),
        format!("\"parameter_generation_id\":\"{fingerprint}\""),
        format!("\"parameter_fingerprint_sha256\":\"{fingerprint}\""),
        "\"optimizer_state_identity\":null".to_owned(),
        "\"prng_identity\":null".to_owned(),
        "\"update_evidence\":null".to_owned(),
        "\"train_steps\":[]".to_owned(),
        "\"engine_id\":\"rust_cubecl\",\"family_id\":\"rust_cubecl\",\"projection_id\":\"rust\",\"registered\":true"
            .to_owned(),
        sha256_hex(fixture.input("input")?),
        sha256_hex(fixture.input("target")?),
        sha256_hex(gradient_snapshot),
    ] {
        assert!(report.contains(&expected), "{expected}");
    }
    let parsed = kamerton_contracts::v1::parse_json(report.as_bytes())?;
    let provenance = field(&parsed, "provenance").ok_or("provenance absent")?;
    let ProtocolJsonValue::Array(snapshots) =
        field(&provenance, "snapshots").ok_or("snapshots absent")?
    else {
        return Err("snapshots are not an array".into());
    };
    let [snapshot] = snapshots.as_ref() else {
        return Err("one backward snapshot required".into());
    };
    let producer = field(snapshot, "producer_identity").ok_or("producer absent")?;
    let actual = field(&producer, "source").ok_or("producer source absent")?;
    assert_eq!(
        canonicalize_protocol_json(&actual)?,
        canonicalize_protocol_json(&compiled_source()?.record())?
    );
    Ok(())
}

/// One single-contradiction backward request and the report fragment proving its cause.
struct BackwardUsageCase {
    case_id: &'static str,
    message: &'static str,
}

const BACKWARD_USAGE_CASES: [BackwardUsageCase; 8] = [
    BackwardUsageCase {
        case_id: "missing_target",
        message: "mandatory backward input absent",
    },
    BackwardUsageCase {
        case_id: "missing_gradient",
        message: "mandatory backward output absent",
    },
    BackwardUsageCase {
        case_id: "null_loss",
        message: "backward requires a nonnull workload and loss",
    },
    BackwardUsageCase {
        case_id: "cache_import",
        message: "unknown backward input role",
    },
    BackwardUsageCase {
        case_id: "cache_export",
        message: "unknown backward output role",
    },
    BackwardUsageCase {
        case_id: "unpaired_diagnostic",
        message: "diagnostic selection and output must be paired",
    },
    BackwardUsageCase {
        case_id: "reset_without_report",
        message: "reset event requires its producer report",
    },
    BackwardUsageCase {
        case_id: "wrong_shape",
        message: "name, dtype or shape differs",
    },
];

#[test]
fn should_publish_only_a_usage_report_when_backward_request_is_invalid()
-> Result<(), Box<dyn Error>> {
    for case in &BACKWARD_USAGE_CASES {
        // Given: one otherwise valid golden backward request with a single contradiction.
        let mut fixture = GraphFixture::backward(&GOLDEN_GRAPH_CASES[0])?;
        apply_backward_mutation(&mut fixture, case.case_id)?;

        // When: the executable admits the request and decodes its sources.
        let process = fixture.run("backward")?;

        // Then: caller semantics are exit 2 with no gradient artifact.
        fixture.assert_usage_refusal(&process, case.case_id, case.message)?;
    }
    Ok(())
}

fn apply_backward_mutation(
    fixture: &mut GraphFixture,
    case_id: &str,
) -> Result<(), Box<dyn Error>> {
    if kamerton_host_runner::test_support::apply_common_backward_refusal_mutation(
        case_id,
        &mut fixture.configuration,
        &mut fixture.outputs,
        |role, bytes| match bytes {
            Some(bytes) => {
                if let Some((_, existing)) = fixture.inputs.iter_mut().find(|(k, _)| k == role) {
                    *existing = bytes.to_vec();
                } else {
                    fixture.inputs.push((role.to_owned(), bytes.to_vec()));
                }
            }
            None => fixture.inputs.retain(|(existing, _)| existing != role),
        },
    ) {
        return Ok(());
    }
    match case_id {
        "wrong_shape" => {
            let reshaped_input = reshaped(fixture.input("input")?, &[256])?;
            fixture.set_input("input", reshaped_input);
        }
        _ => return Err("unknown backward usage case".into()),
    }
    Ok(())
}

#[test]
fn should_report_non_finite_when_a_backward_source_is_nonfinite() -> Result<(), Box<dyn Error>> {
    for (role, message) in [
        ("input", "input host element 0 is nonfinite"),
        ("target", "target host element 0 is nonfinite"),
    ] {
        // Given: authenticated canonical sources with one nonfinite element in `role`.
        let mut fixture = GraphFixture::backward(&GOLDEN_GRAPH_CASES[0])?;
        with_first_value(&mut fixture, role, f32::NAN)?;

        // When: the executable runs graph, loss and reverse arithmetic.
        let process = fixture.run("backward")?;

        // Then: the numerical failure is exit 3 and publishes no gradient.
        assert_eq!(process.status.code(), Some(3), "{role}");
        let report = fixture.directory.report()?;
        assert!(report.contains("\"status\":\"non_finite\""), "{role}");
        assert!(report.contains(message), "{role}: {report}");
        assert_eq!(fixture.output_names()?, ["report.json"], "{role}");
    }
    Ok(())
}

#[test]
fn should_report_the_reached_route_when_a_backward_role_or_source_binding_is_absent()
-> Result<(), Box<dyn Error>> {
    // The parameter-state variants are served; their refusals are covered in
    // `when_parameter_state_is_adopted.rs`.
    for case_id in ["diagnostic", "no_source"] {
        // Given: a recognized unserved backward variant, or no build-owned source carrier.
        let mut fixture = GraphFixture::backward(&GOLDEN_GRAPH_CASES[0])?;
        let reason = match case_id {
            "diagnostic" => {
                fixture.set_input("diagnostic_capture_selection", b"{}".to_vec());
                fixture.outputs.push("diagnostic_capture".to_owned());
                "\"reason_code\":\"operation_not_implemented\""
            }
            _ => "\"reason_code\":\"backward_failed_after_admission\"",
        };

        // When: the executable reaches the variant, or the public adapter has no build carrier.
        let code = if case_id == "no_source" {
            i32::from(fixture.run_unbound("backward")?)
        } else {
            fixture
                .run("backward")?
                .status
                .code()
                .ok_or("process terminated without exit code")?
        };

        // Then: an exit-1 report names its cause and no gradient is published.
        assert_eq!(code, 1, "{case_id}");
        let report = fixture.directory.report()?;
        assert!(report.contains(reason), "{case_id}: {report}");
        assert_eq!(fixture.output_names()?, ["report.json"], "{case_id}");
    }
    Ok(())
}

#[test]
fn should_keep_an_occupied_destination_when_backward_publication_cannot_commit()
-> Result<(), Box<dyn Error>> {
    // Given: a complete valid backward request whose gradient destination already exists, and
    // an authenticated but malformed target in a second request.
    let occupied = GraphFixture::backward(&GOLDEN_GRAPH_CASES[0])?;
    occupied
        .directory
        .write("outputs/gradient_snapshot.tensorpack", b"retained original")?;
    let mut malformed = GraphFixture::backward(&GOLDEN_GRAPH_CASES[0])?;
    let mut corrupt = malformed.input("target")?.to_vec();
    corrupt[0] ^= 1;
    malformed.set_input("target", corrupt);

    // When: both reach their publication or decoding boundary.
    let occupied_process = occupied.run("backward")?;
    let malformed_process = malformed.run("backward")?;

    // Then: both are I/O; nothing else commits and existing bytes remain unchanged.
    assert_eq!(occupied_process.status.code(), Some(4));
    assert_eq!(occupied.output_names()?, ["gradient_snapshot.tensorpack"]);
    assert_eq!(occupied.output("gradient_snapshot")?, b"retained original");
    assert_eq!(malformed_process.status.code(), Some(4));
    let report = malformed.directory.report()?;
    assert!(report.contains("\"reason_code\":\"invalid_backward_artifact\""));
    assert_eq!(malformed.output_names()?, ["report.json"]);
    Ok(())
}

#[test]
fn should_publish_every_output_when_outputs_are_declared_in_another_order()
-> Result<(), Box<dyn Error>> {
    // Given: a golden backward request whose two outputs are declared in reverse order.
    let mut fixture = GraphFixture::backward(&GOLDEN_GRAPH_CASES[0])?;
    fixture.outputs.reverse();

    // When: the executable publishes the backward result.
    let process = fixture.run("backward")?;

    // Then: sources are staged in declaration order, so both outputs and the report commit.
    assert_eq!(
        process.status.code(),
        Some(0),
        "{}",
        fixture.directory.report()?
    );
    assert_eq!(
        fixture.output_names()?,
        [
            "backward_output.tensorpack",
            "gradient_snapshot.tensorpack",
            "report.json"
        ]
    );
    Ok(())
}
