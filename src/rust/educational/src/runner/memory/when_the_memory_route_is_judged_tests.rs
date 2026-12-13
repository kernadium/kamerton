//! Judges an envelope route on canonical case 1a with the engine's existing canonical judge.
//!
//! The route is this process's in-memory entry unless `KAMERTON_EDUCATIONAL_ENVELOPE_ROUTE`
//! names a command, run from the repository root, that reads one request envelope on standard
//! input and writes its result envelope on standard output: for WebAssembly,
//! `node src/rust/wasm/driver/run-tiny-case.mjs serve <module.wasm>`. Each route is
//! judged on its own against the canonical reference, never against another route's numbers. The stores are assembled exactly as the retained-graph self-test assembles them.

use std::{
    error::Error,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::selftest::artifacts::{forward_records, records, require_inventory};
use kamerton_runner_support::{
    read_current_golden_artifact, read_current_golden_case, retained_array as array,
    retained_field as field, retained_text as text,
};
use kamerton_tensorpack::encode_tensorpack;
use rstest::rstest;

use super::canonical_comparison;
use super::memory_envelope::{decode_result, encode_request, execute_envelope};

/// The canonical graph case: case1_benign_graph_v1, two blocks, mean squared error.
const ROSTER: &str = "1a";
/// Case 1a's declared block count; the inventory check below refuses stores built for another.
const BLOCK_COUNT: i32 = 2;
const ROUTE_VARIABLE: &str = "KAMERTON_EDUCATIONAL_ENVELOPE_ROUTE";

/// Declared outputs by role, in declaration order.
type NamedOutputs = Vec<(String, Vec<u8>)>;

#[rstest]
#[case::bf16("bf16")]
#[case::fp32("fp32")]
fn should_join_every_graph_store_to_the_canonical_judge_when_case_1a_runs_through_the_route(
    #[case] mode: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: canonical case 1a's retained configuration, parameters, input and target.
    let repository = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let reference = read_current_golden_case(&repository, ROSTER, mode)?;
    let artifact = |role: &str| read_current_golden_artifact(&repository, ROSTER, mode, role);
    let configuration = route_configuration(&artifact("configuration")?, mode)?;
    let inputs = [
        ("parameters", artifact("initial_parameters")?),
        ("input", artifact("logical_input")?),
        ("target", artifact("logical_target")?),
    ];

    // When: forward with its activation cache and backward run through the route under test.
    let graph = |verb: &str, outputs: &[&str]| {
        execute(&repository, mode, verb, &configuration, &inputs, outputs)
    };
    let forward = graph("forward", &["output", "loss", "activation_cache"])?;
    let backward = graph("backward", &["backward_output", "gradient_snapshot"])?;
    let forward_stores = forward_records(
        output(&forward, "activation_cache")?,
        BLOCK_COUNT,
        "prediction",
    )?;
    let mut reverse_records = records(output(&backward, "backward_output")?)?;
    reverse_records.extend(records(output(&backward, "gradient_snapshot")?)?);
    let backward_stores = encode_tensorpack(reverse_records)?;
    require_inventory(&artifact("phase01_expected_forward")?, &forward_stores)?;
    require_inventory(&artifact("phase01_expected_backward")?, &backward_stores)?;
    let result =
        canonical_comparison::compare_graph(&reference, mode, &forward_stores, &backward_stores)?;

    // Then: every store joins the ONE judge without a failure; BF16 is judged, and FP32 stays
    // explicitly unresolved because no elementary envelope admits the native exp/sqrt route.
    canonical_comparison::require_graph_results(&result)?;
    let mut judged = 0;
    for (phase, stores) in array(&result)?
        .iter()
        .zip([&forward_stores, &backward_stores])
    {
        assert_eq!(text(field(phase, "observed_sha256")?)?, sha256_hex(stores));
        let roles = array(field(phase, "roles")?)?;
        assert_eq!(roles.len(), records(stores)?.len());
        for role in roles {
            let status = field(field(role, "result")?, "status").and_then(text);
            if mode == "fp32" {
                assert_eq!(status?, "no_evidence");
            } else if status.is_err() {
                judged += 1;
            }
        }
    }
    if mode == "bf16" {
        assert!(judged > 0, "the BF16 route performed zero judgments");
    }
    eprintln!(
        "MEMORY_ROUTE_GRAPH route={} mode={mode} judged={judged} total=17 no_evidence={}",
        std::env::var(ROUTE_VARIABLE).unwrap_or_else(|_| "in-process".to_owned()),
        17 - judged,
    );
    Ok(())
}

/// Replaces the retained configuration's placeholder execution identity with this engine's
/// route; the model, optimizer and workload stay the retained bytes' own values.
fn route_configuration(retained: &[u8], mode: &str) -> Result<String, Box<dyn Error>> {
    let execution = parse_json(execution_identity(mode)?.as_bytes())?;
    let document = parse_json(retained)?;
    let members = document
        .object_members()
        .ok_or("retained configuration is not an object")?
        .iter()
        .map(|(name, value)| {
            let value = if name.as_ref() == "execution_configuration" {
                execution.clone()
            } else {
                value.clone()
            };
            (name.clone(), value)
        })
        .collect::<Vec<_>>();
    let canonical = canonicalize_protocol_json(&ProtocolJsonValue::Object(members.into()))?;
    Ok(String::from_utf8(canonical)?)
}

/// The educational CPU scalar route's execution identity for one numeric mode.
fn execution_identity(mode: &str) -> Result<String, Box<dyn Error>> {
    let (engine, backend, provider, configuration) =
        match std::env::var("KAMERTON_WASM_ENGINE").as_deref() {
            Ok("optimized") => (
                "rust_optimized",
                "cpu_native",
                "project_owned_portable",
                "rust_optimized_cpu_portable",
            ),
            Ok("educational") | Err(_) => (
                "rust_educational",
                "cpu_scalar",
                "project_owned_scalar",
                "rust_educational_cpu_scalar",
            ),
            _ => return Err("unknown memory engine selection".into()),
        };
    Ok(format!(
        r#"{{"accumulation_dtype":"fp32","backend_id":"{backend}","compute_dtype":"{mode}","configuration_id":"{configuration}_{mode}","device_id":"host_cpu","engine_id":"{engine}","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"{provider}","storage_dtype":"{mode}","target_id":"cpu"}}"#
    ))
}

/// Sends one graph request through the route; every role of these two verbs is a TensorPack.
fn execute(
    repository: &Path,
    mode: &str,
    verb: &str,
    configuration: &str,
    inputs: &[(&str, Vec<u8>)],
    outputs: &[&str],
) -> Result<NamedOutputs, Box<dyn Error>> {
    let tensorpack = r#""contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1""#;
    let mut declared_inputs = Vec::new();
    for (name, bytes) in inputs {
        declared_inputs.push(format!(
            r#"{{"byte_count":"{}",{tensorpack},"name":"{name}","path":"{name}.tensorpack","sha256":"{}"}}"#,
            bytes.len(),
            sha256_hex(bytes)
        ));
    }
    let mut declared_outputs = Vec::new();
    for name in outputs {
        declared_outputs.push(format!(
            r#"{{{tensorpack},"name":"{name}","path":"outputs/{name}.tensorpack"}}"#
        ));
    }
    let request = format!(
        r#"{{"allow_substitution":false,"configuration":{configuration},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{}],"inputs":[{}],"output_directory":"outputs","request_id":"case-1a-{verb}","requested_execution":{},"verb":"{verb}"}}"#,
        declared_outputs.join(","),
        declared_inputs.join(","),
        execution_identity(mode)?,
    );
    let supplied = inputs
        .iter()
        .map(|(name, bytes)| (*name, bytes.as_slice()))
        .collect::<Vec<_>>();
    let envelope = encode_request(request.as_bytes(), &supplied)?;
    let result_bytes = match std::env::var(ROUTE_VARIABLE) {
        Ok(command) => run_route(repository, &command, &envelope)?,
        Err(_) => execute_envelope(&envelope),
    };
    let result = decode_result(&result_bytes)?;
    if result.exit_code() != 0 {
        let message = result
            .entries()
            .iter()
            .map(|(_, bytes)| String::from_utf8_lossy(bytes))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(format!(
            "{verb} refused with exit code {}: {message}",
            result.exit_code()
        )
        .into());
    }
    Ok(result
        .entries()
        .iter()
        .map(|(name, bytes)| ((*name).to_owned(), bytes.to_vec()))
        .collect())
}

fn run_route(repository: &Path, command: &str, envelope: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut words = command.split_whitespace();
    let program = words.next().ok_or("the envelope route command is empty")?;
    let mut child = Command::new(program)
        .args(words)
        .current_dir(repository)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .ok_or("route standard input absent")?
        .write_all(envelope)?;
    let finished = child.wait_with_output()?;
    if !finished.status.success() {
        return Err(format!(
            "route exited {:?}: {}",
            finished.status.code(),
            String::from_utf8_lossy(&finished.stderr)
        )
        .into());
    }
    Ok(finished.stdout)
}

fn output<'outputs>(
    outputs: &'outputs [(String, Vec<u8>)],
    name: &str,
) -> Result<&'outputs [u8], Box<dyn Error>> {
    outputs
        .iter()
        .find(|(role, _)| role == name)
        .map(|(_, bytes)| bytes.as_slice())
        .ok_or_else(|| format!("output {name} absent").into())
}
