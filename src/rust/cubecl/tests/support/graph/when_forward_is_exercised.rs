//! Black-box ordinary HIP forward over the golden benign retained fp32 cells.

use std::error::Error;

use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

use super::graph_fixture::{GOLDEN_GRAPH_CASES, GraphFixture, records, single_tensor_record};

const EMPTY_PROVENANCE: &str = "\"provenance\":{\"selftest\":null,\"snapshots\":[],\"source_state_configuration_sha256\":null,\"train_steps\":[],\"update_evidence\":null}";

#[test]
fn should_publish_native_prediction_and_loss_when_golden_forward_executes()
-> Result<(), Box<dyn Error>> {
    for case in &GOLDEN_GRAPH_CASES {
        for with_target in [true, false] {
            // Given: the exact authenticated golden sources, twice, on the same HIP route.
            let first = GraphFixture::forward(case, with_target)?;
            let second = GraphFixture::forward(case, with_target)?;

            // When: the executable runs both identical requests on the shipped HIP route.
            let process = first.run("forward")?;
            let repeat = second.run("forward")?;

            // Then: artifacts have exact structure and repeat bytes, not an accuracy verdict.
            assert_eq!(process.status.code(), Some(0), "{}", case.case_id);
            assert_eq!(repeat.status.code(), Some(0), "{}", case.case_id);
            assert!(process.stdout.is_empty() && process.stderr.is_empty());
            let output = first.output("output")?;
            single_binary32(&output, "output", &[4, 64])?;
            assert_eq!(output, second.output("output")?);
            let report = first.directory.report()?;
            assert_eq!(report, second.directory.report()?);
            assert!(report.contains("\"status\":\"success\""));
            assert!(report.contains(&sha256_hex(&output)));
            assert!(report.contains(EMPTY_PROVENANCE));
            if with_target {
                let loss = first.output("loss")?;
                single_binary32(&loss, "loss", &[])?;
                assert_eq!(loss, second.output("loss")?);
                assert!(report.contains(&sha256_hex(&loss)));
                let names = ["loss.tensorpack", "output.tensorpack", "report.json"];
                assert_eq!(first.output_names()?, names);
            } else {
                assert!(!with_target);
                assert_eq!(first.output_names()?, ["output.tensorpack", "report.json"]);
            }
        }
    }
    Ok(())
}

fn single_binary32(
    bytes: &[u8],
    name: &str,
    shape: &[u64],
) -> Result<TensorRecord, Box<dyn Error>> {
    single_tensor_record(bytes, name, shape, ElementDataType::Binary32)
}

/// One single-contradiction request, the golden case it starts from (0 MSE, 1 CE) and the
/// report message fragment that proves it was refused for that contradiction.
struct UsageCase {
    case_id: &'static str,
    golden: usize,
    message: &'static str,
}

const USAGE_CASES: [UsageCase; 10] = [
    UsageCase {
        case_id: "missing_target",
        golden: 0,
        message: "must be present together",
    },
    UsageCase {
        case_id: "missing_loss",
        golden: 0,
        message: "must be present together",
    },
    UsageCase {
        case_id: "null_loss",
        golden: 0,
        message: "must be present together",
    },
    UsageCase {
        case_id: "unknown_role",
        golden: 0,
        message: "unknown forward input role",
    },
    UsageCase {
        case_id: "wrong_name",
        golden: 0,
        message: "name, dtype or shape differs",
    },
    UsageCase {
        case_id: "wrong_dtype",
        golden: 0,
        message: "name, dtype or shape differs",
    },
    UsageCase {
        case_id: "wrong_shape",
        golden: 0,
        message: "name, dtype or shape differs",
    },
    UsageCase {
        case_id: "extra_tensor",
        golden: 0,
        message: "exactly one tensor",
    },
    UsageCase {
        case_id: "missing_parameter",
        golden: 0,
        message: "parameter inventory disagrees",
    },
    UsageCase {
        case_id: "class_index",
        golden: 1,
        message: "class index 64 at batch 0 exceeds width 64",
    },
];

#[test]
fn should_publish_only_a_usage_report_when_forward_request_or_tensor_semantics_are_invalid()
-> Result<(), Box<dyn Error>> {
    for case in &USAGE_CASES {
        // Given: one otherwise valid golden request with a single closed-contract contradiction.
        let mut fixture = GraphFixture::forward(&GOLDEN_GRAPH_CASES[case.golden], true)?;
        apply_usage_mutation(&mut fixture, case.case_id)?;

        // When: the executable admits the request and decodes its sources.
        let process = fixture.run("forward")?;

        // Then: caller semantics are exit 2 with no prediction or loss artifact.
        fixture.assert_usage_refusal(&process, case.case_id, case.message)?;
    }
    Ok(())
}

fn apply_usage_mutation(fixture: &mut GraphFixture, case_id: &str) -> Result<(), Box<dyn Error>> {
    let input = fixture.input("input")?.to_vec();
    match case_id {
        "missing_target" => fixture.inputs.retain(|(role, _)| role != "target"),
        "missing_loss" => fixture.outputs.retain(|role| role != "loss"),
        "null_loss" => {
            fixture.configuration = fixture
                .configuration
                .replace("\"mean_squared_error\"", "null");
        }
        "unknown_role" => fixture.set_input("unknown", input),
        _ => apply_tensor_mutation(fixture, case_id, &input)?,
    }
    Ok(())
}

fn apply_tensor_mutation(
    fixture: &mut GraphFixture,
    case_id: &str,
    input: &[u8],
) -> Result<(), Box<dyn Error>> {
    let (role, bytes) = match case_id {
        "wrong_name" => ("input", retyped(input, "wrong", None)?),
        "wrong_dtype" => (
            "input",
            retyped(input, "input", Some(ElementDataType::Unsigned32))?,
        ),
        "wrong_shape" => ("input", reshaped(input, &[256])?),
        "extra_tensor" => {
            let mut values = records(input)?;
            values.extend(records(&retyped(input, "extra", None)?)?);
            ("input", encode_tensorpack(values)?)
        }
        "missing_parameter" => {
            let mut values = records(fixture.input("parameters")?)?;
            values.pop();
            ("parameters", encode_tensorpack(values)?)
        }
        "class_index" => ("target", out_of_range_classes()?),
        _ => return Err("unknown usage case".into()),
    };
    fixture.set_input(role, bytes);
    Ok(())
}

fn out_of_range_classes() -> Result<Vec<u8>, Box<dyn Error>> {
    let classes = [64_u32, 0, 1, 2];
    let payload = classes
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let record = TensorRecord::new(
        TensorName::parse("target")?,
        ElementDataType::Unsigned32,
        vec![4],
        payload,
    )?;
    Ok(encode_tensorpack(vec![record])?)
}

fn retyped(
    bytes: &[u8],
    name: &str,
    dtype: Option<ElementDataType>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let record = records(bytes)?.pop().ok_or("record is absent")?;
    let replaced = TensorRecord::new(
        TensorName::parse(name)?,
        dtype.unwrap_or(record.data_type()),
        record.dimensions().to_vec(),
        record.payload().to_vec(),
    )?;
    Ok(encode_tensorpack(vec![replaced])?)
}

/// Re-encodes the one record of `bytes` with `shape` and unchanged payload.
pub(crate) fn reshaped(bytes: &[u8], shape: &[u64]) -> Result<Vec<u8>, Box<dyn Error>> {
    let record = records(bytes)?.pop().ok_or("record is absent")?;
    let replaced = TensorRecord::new(
        record.name().clone(),
        record.data_type(),
        shape.to_vec(),
        record.payload().to_vec(),
    )?;
    Ok(encode_tensorpack(vec![replaced])?)
}

/// Replaces the first element of `role`'s last record with `value`.
pub(crate) fn with_first_value(
    fixture: &mut GraphFixture,
    role: &str,
    value: f32,
) -> Result<(), Box<dyn Error>> {
    let mut values = records(fixture.input(role)?)?;
    let record = values.pop().ok_or("record is absent")?;
    let mut payload = record.payload().to_vec();
    payload[..4].copy_from_slice(&value.to_le_bytes());
    values.push(TensorRecord::new(
        record.name().clone(),
        record.data_type(),
        record.dimensions().to_vec(),
        payload,
    )?);
    fixture.set_input(role, encode_tensorpack(values)?);
    Ok(())
}

#[test]
fn should_report_non_finite_when_a_forward_source_is_nonfinite() -> Result<(), Box<dyn Error>> {
    for (case_id, role, value, message) in [
        (
            "input_nan",
            "input",
            f32::NAN,
            "input host element 0 is nonfinite",
        ),
        (
            "parameter_infinity",
            "parameters",
            f32::INFINITY,
            "parameter materialization refused",
        ),
        (
            "target_nan",
            "target",
            f32::NAN,
            "target host element 0 is nonfinite",
        ),
    ] {
        // Given: authenticated canonical sources with one nonfinite element in `role`.
        let mut fixture = GraphFixture::forward(&GOLDEN_GRAPH_CASES[0], true)?;
        with_first_value(&mut fixture, role, value)?;

        // When: the executable admits the parameters and runs graph and loss arithmetic.
        let process = fixture.run("forward")?;

        // Then: the numerical failure is exit 3, distinct from usage and container failures.
        assert_eq!(process.status.code(), Some(3), "{case_id}");
        let report = fixture.directory.report()?;
        assert!(report.contains("\"status\":\"non_finite\""), "{case_id}");
        assert!(report.contains(message), "{case_id}: {report}");
        assert_eq!(fixture.output_names()?, ["report.json"], "{case_id}");
    }
    Ok(())
}

#[test]
fn should_refuse_container_failures_before_publishing_forward_results() -> Result<(), Box<dyn Error>>
{
    for authenticated in [false, true] {
        // Given: an input whose bytes are digest-corrupt or authenticated but malformed.
        let mut fixture = GraphFixture::forward(&GOLDEN_GRAPH_CASES[0], true)?;
        let mut corrupt = fixture.input("input")?.to_vec();
        corrupt[0] ^= 1;
        if authenticated {
            fixture.set_input("input", corrupt);
        } else {
            fixture.tampered = Some(("input".to_owned(), corrupt));
        }

        // When: the executable authenticates, then decodes, the exact captured bytes.
        let process = fixture.run("forward")?;

        // Then: both are I/O; only the reached decoder publishes a failure report.
        assert_eq!(process.status.code(), Some(4));
        if authenticated {
            let report = fixture.directory.report()?;
            assert!(report.contains("\"status\":\"io_or_format_error\""));
            assert!(report.contains("\"reason_code\":\"invalid_forward_artifact\""));
            assert_eq!(fixture.output_names()?, ["report.json"]);
        } else {
            assert!(fixture.output_names()?.is_empty());
        }
    }
    Ok(())
}

#[test]
fn should_refuse_a_malformed_forward_parameter_state_report() -> Result<(), Box<dyn Error>> {
    for role in ["parameter_state_report", "last_reset_event"] {
        // Given: authenticated but malformed producer report bytes, with or without an event.
        let mut fixture = GraphFixture::forward(&GOLDEN_GRAPH_CASES[0], true)?;
        fixture.set_input("parameter_state_report", b"{}".to_vec());
        if role == "last_reset_event" {
            fixture.set_input(role, b"{}".to_vec());
        }

        // When: the executable authenticates the supplied producer authority.
        let process = fixture.run("forward")?;

        // Then: malformed authority is exit 4, with no graph-only fallback result.
        assert_eq!(process.status.code(), Some(4), "{role}");
        let report = fixture.directory.report()?;
        assert!(report.contains("\"status\":\"io_or_format_error\""));
        assert!(report.contains("\"reason_code\":\"invalid_forward_artifact\""));
        assert!(!report.contains("\"reached_route\":"));
        assert!(report.contains("\"source_state_configuration_sha256\":null"));
        assert!(report.contains("\"refusal\":null"));
        assert_eq!(fixture.output_names()?, ["report.json"], "{role}");
    }
    Ok(())
}

#[test]
fn should_keep_an_occupied_destination_when_forward_publication_cannot_commit()
-> Result<(), Box<dyn Error>> {
    // Given: a complete valid forward request whose loss destination already exists.
    let fixture = GraphFixture::forward(&GOLDEN_GRAPH_CASES[0], true)?;
    fixture
        .directory
        .write("outputs/loss.tensorpack", b"retained original")?;

    // When: the real forward result reaches the create-once publication boundary.
    let process = fixture.run("forward")?;

    // Then: nothing else commits and the existing bytes remain unchanged.
    assert_eq!(process.status.code(), Some(4));
    assert_eq!(fixture.output_names()?, ["loss.tensorpack"]);
    assert_eq!(fixture.output("loss")?, b"retained original");
    Ok(())
}
