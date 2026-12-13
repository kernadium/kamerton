//! Real CPU CLI inference cycles and pre-tensor work-control refusal.

use super::*;
use kamerton_contracts::v1::{
    ElementDataType, ProtocolJsonValue,
    snapshot_json::{array, field, object, string},
};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

#[rstest::rstest]
fn should_publish_only_the_actual_last_prediction_when_resident_inputs_cycle(
    #[values("bf16", "fp32")] dtype: &str,
    #[values(4, 5)] count: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: one initialized parameter artifact and two distinct input TensorPacks.
    let fixture = Fixture::initialize(dtype)?;
    let first = input([0.25, -0.5])?;
    let second = input([-0.5, 0.75])?;
    let control = format!(
        "{{\"forward_count\":{count},\"schema\":\"kamerton.forward-sequence-control/v1\"}}",
    )
    .into_bytes();
    let sequence = ProcessDirectory::new()?;
    let ordinary = ProcessDirectory::new()?;
    // When: the public resident path and an independent ordinary final-input path execute.
    fixture.forward(
        &sequence,
        &[
            ("parameters", &fixture.parameters),
            ("step_00000001_input", &second),
            ("forward_sequence_control", &control),
            ("step_00000000_input", &first),
        ],
        0,
    )?;
    let final_input = if count.is_multiple_of(2) {
        &second
    } else {
        &first
    };
    fixture.forward(
        &ordinary,
        &[("parameters", &fixture.parameters), ("input", final_input)],
        0,
    )?;
    // Then: output bytes match exactly, and neither loss nor backward/training state is emitted.
    assert_eq!(
        fs::read(sequence.root.join("out/output.tpk"))?,
        fs::read(ordinary.root.join("out/output.tpk"))?
    );
    let report = parse_json(&fs::read(sequence.root.join("out/report.json"))?)?;
    let outputs = field(&report, "outputs").ok_or("outputs absent")?;
    assert!(matches!(outputs, ProtocolJsonValue::Array(rows) if rows.len() == 1));
    assert_eq!(fs::read_dir(sequence.root.join("out"))?.count(), 2);
    Ok(())
}

#[rstest::rstest]
#[case::zero(br#"{"forward_count":0,"schema":"kamerton.forward-sequence-control/v1"}"#)]
#[case::too_many(br#"{"forward_count":4097,"schema":"kamerton.forward-sequence-control/v1"}"#)]
#[case::wrong_shape(br#"{"forward_count":"4","schema":"kamerton.forward-sequence-control/v1"}"#)]
fn should_refuse_invalid_control_before_invalid_parameter_or_input_tensors_are_decoded(
    #[case] control: &[u8],
) -> Result<(), Box<dyn Error>> {
    // Given: valid file authentication but deliberately invalid numerical payloads.
    let fixture = Fixture::uninitialized("bf16")?;
    let directory = ProcessDirectory::new()?;
    // When: ordinary forward receives an invalid work-control document.
    fixture.forward(
        &directory,
        &[
            ("parameters", &[0]),
            ("step_00000000_input", &[1]),
            ("forward_sequence_control", control),
        ],
        2,
    )?;
    // Then: semantic usage wins before numerical decoding, with only the canonical report.
    assert_eq!(fs::read_dir(directory.root.join("out"))?.count(), 1);
    Ok(())
}

#[test]
fn should_refuse_invalid_control_before_missing_numerical_files_are_opened()
-> Result<(), Box<dyn Error>> {
    // Given: complete declared roles whose numerical files deliberately do not exist.
    let fixture = Fixture::uninitialized("bf16")?;
    let directory = ProcessDirectory::new()?;
    let control = br#"{"forward_count":0,"schema":"kamerton.forward-sequence-control/v1"}"#;
    // When: the public command authenticates and rejects only the control file first.
    fixture.run_forward(
        &directory,
        &[
            ("parameters", &[0]),
            ("step_00000000_input", &[1]),
            ("forward_sequence_control", control),
        ],
        2,
        false,
    )?;
    // Then: usage refusal wins over missing-file I/O, with no numerical file materialized.
    assert!(!directory.root.join("parameters.bin").exists());
    assert!(!directory.root.join("step_00000000_input.bin").exists());
    assert_eq!(fs::read_dir(directory.root.join("out"))?.count(), 1);
    Ok(())
}

#[test]
fn should_report_format_failure_when_authenticated_sequence_parameters_are_malformed()
-> Result<(), Box<dyn Error>> {
    // Given: a hash-valid but malformed TensorPack and an independently valid input/control.
    let fixture = Fixture::uninitialized("bf16")?;
    let directory = ProcessDirectory::new()?;
    let batch = input([0.25, -0.5])?;
    let control = br#"{"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"}"#;
    // When: the real sequence path reaches parameter decoding after byte authentication.
    fixture.forward(
        &directory,
        &[
            ("parameters", &[0]),
            ("step_00000000_input", &batch),
            ("forward_sequence_control", control),
        ],
        4,
    )?;
    // Then: the ordinary format exit survives composition and no numerical output is published.
    assert_eq!(fs::read_dir(directory.root.join("out"))?.count(), 1);
    Ok(())
}

#[rstest::rstest]
fn should_publish_the_ordinary_cpu_transaction_when_the_graph_verb_executes(
    #[values("forward", "backward")] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: actual initialized parameters and independent public input/target TensorPacks.
    let fixture = Fixture::initialize("bf16")?;
    let directory = ProcessDirectory::new()?;
    let batch = input([0.25, -0.5])?;
    let target = tensor("target", [0.125, -0.25])?;
    let mut inputs = vec![
        ("parameters", fixture.parameters.as_slice()),
        ("input", batch.as_slice()),
    ];
    if verb == "backward" {
        inputs.push(("target", &target));
    }
    // When: the selected ordinary verb traverses the graph transaction in a real process.
    fixture.run_graph(
        &directory,
        &inputs,
        GraphCall {
            verb,
            expected: 0,
            materialize_numerical_inputs: true,
        },
    )?;
    // Then: all and only the verb's standard products and successful report are published.
    let roles = if verb == "forward" {
        vec!["output"]
    } else {
        vec!["backward_output", "gradient_snapshot"]
    };
    for role in &roles {
        assert!(directory.root.join(format!("out/{role}.tpk")).is_file());
    }
    assert_eq!(
        fs::read_dir(directory.root.join("out"))?.count(),
        roles.len() + 1
    );
    Ok(())
}

pub(super) struct GraphCall<'a> {
    pub(super) verb: &'a str,
    pub(super) expected: i32,
    pub(super) materialize_numerical_inputs: bool,
}

pub(super) struct Fixture {
    configuration: ProtocolJsonValue,
    execution: ProtocolJsonValue,
    pub(super) parameters: Vec<u8>,
}

impl Fixture {
    fn uninitialized(dtype: &str) -> Result<Self, Box<dyn Error>> {
        Self::uninitialized_route(dtype, CPU_EXECUTION)
    }

    fn uninitialized_route(dtype: &str, execution: &str) -> Result<Self, Box<dyn Error>> {
        let text = request()
            .replace(EXECUTION, &execution.replace("bf16", dtype))
            .replace("102718312891539.62", "0.25");
        let base = parse_json(text.as_bytes())?;
        Ok(Self {
            configuration: field(&base, "configuration").ok_or("configuration absent")?,
            execution: field(&base, "requested_execution").ok_or("execution absent")?,
            parameters: Vec::new(),
        })
    }

    fn initialize(dtype: &str) -> Result<Self, Box<dyn Error>> {
        Self::initialize_route(dtype, CPU_EXECUTION)
    }

    pub(super) fn initialize_route(dtype: &str, execution: &str) -> Result<Self, Box<dyn Error>> {
        let mut fixture = Self::uninitialized_route(dtype, execution)?;
        let directory = ProcessDirectory::new()?;
        let text = request()
            .replace(EXECUTION, &execution.replace("bf16", dtype))
            .replace("102718312891539.62", "0.25")
            .replace(
                "\"workload_configuration\":{\"batch_size\":1,\"loss_identity\":null}",
                "\"workload_configuration\":null",
            );
        let bytes = canonicalize_protocol_json(&parse_json(text.as_bytes())?)?;
        fs::write(
            directory.root.join("seed.json"),
            br#"{"parameter_seed":"0x0000000000000123"}"#,
        )?;
        let output = directory.run(std::str::from_utf8(&bytes)?)?;
        assert_process(&directory, output, 0)?;
        fixture.parameters = fs::read(directory.root.join("out/parameters.tpk"))?;
        Ok(fixture)
    }

    pub(super) fn forward(
        &self,
        directory: &ProcessDirectory,
        inputs: &[(&str, &[u8])],
        expected: i32,
    ) -> Result<(), Box<dyn Error>> {
        self.run_forward(directory, inputs, expected, true)
    }

    fn run_forward(
        &self,
        directory: &ProcessDirectory,
        inputs: &[(&str, &[u8])],
        expected: i32,
        materialize_numerical_inputs: bool,
    ) -> Result<(), Box<dyn Error>> {
        self.run_graph(
            directory,
            inputs,
            GraphCall {
                verb: "forward",
                expected,
                materialize_numerical_inputs,
            },
        )
    }

    fn run_graph(
        &self,
        directory: &ProcessDirectory,
        inputs: &[(&str, &[u8])],
        call: GraphCall<'_>,
    ) -> Result<(), Box<dyn Error>> {
        let bytes = self.prepare_graph_request(directory, inputs, &call)?;
        let output = directory.run_verb(call.verb, std::str::from_utf8(&bytes)?)?;
        assert_process(directory, output, call.expected)
    }

    pub(super) fn prepare_graph_request(
        &self,
        directory: &ProcessDirectory,
        inputs: &[(&str, &[u8])],
        call: &GraphCall<'_>,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        let mut references = Vec::new();
        for (role, bytes) in inputs {
            let path = format!("{role}.bin");
            if call.materialize_numerical_inputs || *role == "forward_sequence_control" {
                fs::write(directory.root.join(&path), bytes)?;
            }
            let (contract, media) = if *role == "forward_sequence_control" {
                ("kamerton:engine_protocol:1.0", "application/json")
            } else {
                (
                    kamerton_tensorpack::CONTRACT_ID,
                    kamerton_tensorpack::MEDIA_TYPE,
                )
            };
            references.push(object(vec![
                ("name", string(role)),
                ("path", string(path)),
                ("contract_id", string(contract)),
                ("media_type", string(media)),
                ("byte_count", string(bytes.len())),
                ("sha256", string(sha256_hex(bytes))),
            ]));
        }
        let roles: &[&str] = if call.verb == "backward" {
            &["backward_output", "gradient_snapshot"]
        } else {
            &["output"]
        };
        let configuration = if call.verb == "backward" {
            let bytes = canonicalize_protocol_json(&self.configuration)?;
            parse_json(
                std::str::from_utf8(&bytes)?
                    .replace(
                        "\"loss_identity\":null",
                        "\"loss_identity\":\"mean_squared_error\"",
                    )
                    .as_bytes(),
            )?
        } else {
            self.configuration.clone()
        };
        let request = object(vec![
            ("allow_substitution", ProtocolJsonValue::Boolean(false)),
            ("configuration", configuration),
            ("contract_id", string("kamerton:engine_protocol:1.0")),
            (
                "expected_outputs",
                array(roles.iter().map(|role| {
                    object(vec![
                        ("name", string(role)),
                        ("path", string(format!("out/{role}.tpk"))),
                        ("contract_id", string(kamerton_tensorpack::CONTRACT_ID)),
                        ("media_type", string(kamerton_tensorpack::MEDIA_TYPE)),
                    ])
                })),
            ),
            ("inputs", array(references)),
            ("output_directory", string("out")),
            ("request_id", string("resident-burn-control")),
            ("requested_execution", self.execution.clone()),
            ("verb", string(call.verb)),
        ]);
        Ok(canonicalize_protocol_json(&request)?)
    }
}

pub(super) fn input(values: [f32; 2]) -> Result<Vec<u8>, Box<dyn Error>> {
    tensor("input", values)
}

fn tensor(name: &str, values: [f32; 2]) -> Result<Vec<u8>, Box<dyn Error>> {
    // The existing public host-input boundary is FP32 for either selected compute store.
    let payload = values.into_iter().flat_map(f32::to_le_bytes).collect();
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        vec![1, 2],
        payload,
    )?])?)
}

fn assert_process(
    directory: &ProcessDirectory,
    output: Output,
    expected: i32,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        output.status.code(),
        Some(expected),
        "{}",
        fs::read_to_string(directory.root.join("out/report.json"))?
    );
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    Ok(())
}
