//! File-authenticated snapshot consumer controls; all source references are explicit fixture data.

use super::{reference, request};
use crate::process::{
    apply_optimizer::snapshot_authority,
    snapshot, update_publication,
    when_ordinary_boundary_is_admitted_tests::{Fixture, with_inputs},
};
use kamerton_contracts::v1::{
    EngineReport, EngineReportValues, EngineRequest, GradientSnapshotRecord,
    ProtocolJsonValue as Json, SnapshotProducerValues, canonicalize_protocol_json, parse_json,
    project_snapshot_producer, serialize_report,
    snapshot_json::{array, object, string},
};
use kamerton_runner_support::authenticate_inputs;
use std::error::Error;

const GENERATION: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const FINGERPRINT: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

mod refusals;

fn producer() -> Json {
    // These are explicit fictitious source/binary facts for a parser fixture, not device evidence.
    project_snapshot_producer(SnapshotProducerValues {
        implementation: object(vec![
            ("projection_id", string("rust")),
            ("family_id", string("rust_burn")),
            ("engine_id", string("rust_burn")),
            ("registered", Json::Boolean(true)),
        ]),
        commit: Some(&"1".repeat(40)),
        tree: &"2".repeat(40),
        roots: &["src/rust/burn/Cargo.toml", "src/rust/burn/src/lib.rs"],
        toolchain: array(
            [
                "burn",
                "burn-autodiff",
                "burn-cubecl",
                "cubecl",
                "cubecl-cpp",
                "cubecl-hip",
                "cubecl-hip-sys",
                "cubecl-llvm",
                "cubek",
                "llvm-sys",
                "rustc",
                "tracel-llvm-bundler",
            ]
            .map(|name| {
                object(vec![
                    ("name", string(name)),
                    ("version", string("explicit-fixture")),
                ])
            }),
        ),
        lock_sha256: &"c".repeat(64),
        executable: "kamerton-engine-rust_burn",
        executable_sha256: &"d".repeat(64),
    })
}

fn payload(value: f32) -> Result<Vec<u8>, Box<dyn Error>> {
    use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse("input_projection.weight")?,
        kamerton_contracts::v1::ElementDataType::Binary32,
        vec![1, 1],
        value.to_le_bytes().to_vec(),
    )?])?)
}

fn report(request: &EngineRequest, payload: &[u8], verb: &str) -> Result<Json, Box<dyn Error>> {
    let configuration = super::super::admit(request)?;
    let artifact = reference("gradient_snapshot", payload);
    let input = reference("input", b"never-read-input");
    let target = reference("target", b"never-read-target");
    let record = snapshot::project_gradient(
        request,
        &configuration,
        snapshot::GradientBinding {
            identities: (GENERATION, FINGERPRINT),
            payload,
            artifact: &artifact,
            input: &input,
            target: &target,
            verb,
            producer: producer(),
        },
    )
    .map_err(|(_, reason)| reason)?;
    let mut inputs = request
        .inputs()
        .iter()
        .filter(|input| !["gradient_snapshot", "gradient_snapshot_report"].contains(&input.name()))
        .cloned()
        .collect::<Vec<_>>();
    inputs.push(target);
    if verb != "backward-from-cache" {
        inputs.push(input);
    }
    let mut outputs = vec![artifact];
    let provenance = if verb == "train-step" {
        let products = request
            .expected_outputs()
            .iter()
            .map(|value| {
                kamerton_runner_support::PublishedMember::new(value.name(), b"{}".to_vec())
            })
            .collect::<Vec<_>>();
        outputs.extend(
            products
                .iter()
                .map(|member| reference(member.name(), member.bytes())),
        );
        update_publication::provenance(
            request,
            &products,
            vec![record],
            &"e".repeat(64),
            (GENERATION, 0),
            (&"f".repeat(64), 1),
        )
        .map_err(|(_, reason)| reason)?
    } else {
        object(vec![
            ("selftest", Json::Null),
            ("snapshots", array([record])),
            ("source_state_configuration_sha256", Json::Null),
            ("train_steps", array([])),
            ("update_evidence", Json::Null),
        ])
    };
    let report = EngineReport::new(EngineReportValues {
        contract_id: request.contract_id().into(),
        request_id: "producer-fixture".into(),
        request_sha256: "9".repeat(64).into(),
        verb: verb.into(),
        status: "success".into(),
        exit_code: 0,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: request.requested_execution().clone(),
        inputs: inputs.into(),
        outputs: outputs.into(),
        refusal: None,
        error: None,
        capabilities: None,
        provenance,
    });
    Ok(parse_json(&serialize_report(&report)?)?)
}

type Admission = Result<GradientSnapshotRecord, (u8, String)>;

fn consume(
    verb: &str,
    value: f32,
    mutate: impl FnOnce(&mut Json, &mut Vec<u8>) -> Result<(), Box<dyn Error>>,
) -> Result<Admission, Box<dyn Error>> {
    let base = request("", None)?;
    let mut bytes = payload(value)?;
    let mut report = report(&base, &bytes, verb)?;
    mutate(&mut report, &mut bytes)?;
    let report = canonicalize_protocol_json(&report)?;
    let fixture = Fixture::new()?;
    let inputs = base
        .inputs()
        .iter()
        .map(|input| {
            let content = match input.name() {
                "gradient_snapshot" => bytes.as_slice(),
                "gradient_snapshot_report" => report.as_slice(),
                _ => b"{}",
            };
            std::fs::write(fixture.0.join(input.path()), content)?;
            Ok(reference(input.name(), content))
        })
        .collect::<Result<Vec<_>, std::io::Error>>()?;
    let request = with_inputs(&base, inputs);
    let configuration = super::super::admit(&request)?;
    let roles = request
        .inputs()
        .iter()
        .map(|input| input.name())
        .collect::<Vec<_>>();
    let authenticated = authenticate_inputs(&fixture.0.join("request.json"), &request, &roles)
        .map_err(|error| format!("{error:?}"))?;
    Ok(snapshot_authority::admit(
        &request,
        &authenticated,
        &configuration,
    ))
}

fn member<'a>(value: &'a mut Json, name: &str) -> Result<&'a mut Json, Box<dyn Error>> {
    let Json::Object(fields) = value else {
        return Err("fixture object absent".into());
    };
    Ok(&mut fields
        .iter_mut()
        .find(|(key, _)| key.as_ref() == name)
        .ok_or("fixture member absent")?
        .1)
}
fn snapshot(report: &mut Json) -> Result<&mut Json, Box<dyn Error>> {
    let Json::Array(records) = member(member(report, "provenance")?, "snapshots")? else {
        return Err("fixture snapshots absent".into());
    };
    Ok(&mut records[0])
}

#[rstest::rstest]
#[case::backward("backward")]
#[case::cached_backward("backward-from-cache")]
#[case::train_step("train-step")]
fn should_join_all_three_producers_without_reading_original_batch_paths(
    #[case] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: relocated snapshot sources include a cached producer with no original input role.
    // When: the authenticated source is consumed without its original batch paths.
    let observed = consume(verb, 0.5, |_, _| Ok(()))?.map_err(|(_, reason)| reason)?;
    // Then: opaque transaction generation and independent content fingerprint remain distinct.
    assert_eq!(observed.parameter_generation_id.as_ref(), GENERATION);
    assert_eq!(observed.parameter_fingerprint_sha256.as_ref(), FINGERPRINT);
    Ok(())
}

#[test]
fn should_leave_nonfinite_gradient_values_for_post_state_native_validation()
-> Result<(), Box<dyn Error>> {
    // Given: NaN is a valid container value; the numerical failure must occur only after
    // complete state admission so the failure report can retain the authenticated source config.
    // When: the file-authenticated gradient snapshot is consumed before numerical validation.
    let observed = consume("backward", f32::NAN, |_, _| Ok(()))?;
    // Then: the container boundary accepts it for the later native numerical check.
    assert!(observed.is_ok());
    Ok(())
}
