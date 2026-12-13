//! Host-only authenticated original-producer cache joins, with explicit synthetic build facts.

use super::*;
use crate::process::{
    cache_authority, forward::when_forward_is_admitted_tests, initialization,
    when_ordinary_boundary_is_admitted_tests::Fixture,
};
use kamerton_contracts::v1::{
    EngineReport, EngineReportValues, EngineRequestValues, canonicalize_protocol_json, parse_json,
    serialize_report,
};
use kamerton_runner_support::authenticate_inputs;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::error::Error;

#[test]
fn should_identify_the_registered_burn_preview_when_projecting_a_producer()
-> Result<(), Box<dyn Error>> {
    // Given: the independently expected current rust_burn registry tuple, not an execution claim.
    let expected =
        br#"{"engine_id":"rust_burn","family_id":"rust_burn","projection_id":"rust","registered":true}"#;
    // When: project the actual implementation identity used by snapshot publication and admission.
    let actual = canonicalize_protocol_json(&implementation())?;
    // Then: preserve the exact producer schema with registered preview identity fields.
    assert_eq!(actual, expected);
    Ok(())
}

fn fixture_producer() -> Result<ProtocolJsonValue, Box<dyn Error>> {
    fixture_producer_for_backend(if cfg!(feature = "rocm") {
        "burn_rocm"
    } else {
        "burn_flex"
    })
}

#[rstest::rstest]
#[case::null_engine_id("engine_id", ProtocolJsonValue::Null)]
#[case::unregistered_flag("registered", ProtocolJsonValue::Boolean(false))]
fn should_refuse_unregistered_identity_fields_when_a_registered_burn_producer_is_consumed(
    #[case] name: &str,
    #[case] unregistered: ProtocolJsonValue,
) -> Result<(), Box<dyn Error>> {
    // Given: an otherwise admissible current producer for the explicitly selected backend.
    let backend = if cfg!(feature = "rocm") {
        "burn_rocm"
    } else {
        "burn_flex"
    };
    let mut producer = fixture_producer_for_backend(backend)?;
    assert!(validate_producer(&producer, backend).is_ok());
    // When: substitute one unregistered implementation identity field, preserving other facts.
    *member_mut(member_mut(&mut producer, "implementation")?, name)? = unregistered;
    // Then: authenticated shape-valid but foreign implementation identities are usage refusals.
    assert_eq!(
        validate_producer(&producer, backend)
            .err()
            .map(|(code, _)| code),
        Some(2)
    );
    Ok(())
}

fn fixture_producer_for_backend(backend: &str) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let mut names = packages(backend).map_err(|(_, reason)| reason)?;
    if backend == "burn_rocm" && cfg!(feature = "fusion") {
        names.push("burn-fusion");
    }
    // Explicit parser-fixture identities, not observed executable/source/device evidence.
    Ok(project_snapshot_producer(SnapshotProducerValues {
        implementation: implementation(),
        commit: Some(&"1".repeat(40)),
        tree: &"2".repeat(40),
        roots: &ROOTS,
        toolchain: locked_rust_toolchain(LOCK, env!("KAMERTON_RUST_COMPILER_VERSION"), &names)?,
        lock_sha256: &sha256_hex(LOCK),
        executable: EXECUTABLE,
        executable_sha256: &"d".repeat(64),
    }))
}

#[rstest::rstest]
#[case::cpu_flex("burn_flex", "burn_rocm")]
#[case::hip_cpp("burn_rocm", "burn_flex")]
fn should_bind_backend_specific_toolchains_without_claiming_an_unexecuted_provider(
    #[case] backend: &str,
    #[case] foreign: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: independently enumerated current CPU and GPU provider/toolchain names.
    let mut gpu = vec![
        "burn",
        "burn-autodiff",
        "burn-cubecl",
        "cubecl",
        "cubecl-hip",
        "cubecl-hip-sys",
        "cubecl-cpp",
        "cubecl-llvm",
        "cubek",
        "llvm-sys",
        "rustc",
        "tracel-llvm-bundler",
    ];
    if cfg!(feature = "fusion") {
        gpu.push("burn-fusion");
    }
    let cpu = vec![
        "burn",
        "burn-autodiff",
        "burn-flex",
        "gemm",
        "gemm-f32",
        "aligned-vec",
        "macerator",
        "rayon",
        "rayon-core",
        "rustc",
    ];
    let mut expected = match backend {
        "burn_flex" => cpu,
        "burn_rocm" => gpu,
        _ => return Err("unknown fixture backend".into()),
    };
    // When: synthetic parser evidence exercises the actual producer projection and admission.
    let fixture = fixture_producer_for_backend(backend)?;
    let decoded = kamerton_runner_support::SnapshotProducerRecord::decode(&fixture)?;
    let mut actual = decoded
        .toolchain
        .iter()
        .map(|row| row.name.as_ref())
        .collect::<Vec<_>>();
    actual.sort_unstable();
    expected.sort_unstable();
    // Then: literal inventories match exactly and cannot be substituted for another backend.
    assert_eq!(actual, expected);
    assert!(validate_producer(&fixture, backend).is_ok());
    assert!(validate_producer(&fixture, foreign).is_err());
    assert!(packages("foreign_backend").is_err());
    Ok(())
}

fn artifact(name: &str, payload: &[u8]) -> ArtifactReference {
    let json = name == "activation_cache_report";
    ArtifactReference::new(
        name.into(),
        if json {
            kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID
        } else {
            kamerton_tensorpack::CONTRACT_ID
        }
        .into(),
        if json {
            "application/json"
        } else {
            kamerton_tensorpack::MEDIA_TYPE
        }
        .into(),
        name.into(),
        payload.len().to_string().into(),
        sha256_hex(payload).into(),
    )
}

fn report() -> Result<(EngineRequest, Vec<u8>, ProtocolJsonValue), Box<dyn Error>> {
    let request = when_forward_is_admitted_tests::request(
        when_forward_is_admitted_tests::ForwardPresence {
            loss: true,
            target: true,
            scalar: true,
        },
        true,
    )?;
    let configuration = initialization::configuration(&request)?;
    let payload = encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse("cache.fixture")?,
        ElementDataType::Binary32,
        vec![1],
        0_f32.to_le_bytes().to_vec(),
    )?])?;
    let producer = fixture_producer()?;
    let record = cache(
        &request,
        &configuration,
        (&"a".repeat(64), &"b".repeat(64)),
        &payload,
        producer,
    )
    .map_err(|(_, reason)| reason)?;
    let published = EngineReport::new(EngineReportValues {
        contract_id: request.contract_id().into(),
        request_id: "cache-source".into(),
        request_sha256: "c".repeat(64).into(),
        verb: "forward".into(),
        status: "success".into(),
        exit_code: 0,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: request.requested_execution().clone(),
        inputs: request.inputs().to_vec().into(),
        outputs: vec![artifact("activation_cache", &payload)].into(),
        refusal: None,
        error: None,
        capabilities: None,
        provenance: provenance([record]),
    });
    Ok((
        request,
        payload,
        parse_json(&serialize_report(&published)?)?,
    ))
}

fn consume(
    dump: bool,
    foreign: bool,
    mutate: impl FnOnce(&mut ProtocolJsonValue) -> Result<(), Box<dyn Error>>,
) -> Result<Result<cache_authority::CacheEvidence, Failure>, Box<dyn Error>> {
    let (base, payload, mut report) = report()?;
    mutate(&mut report)?;
    let report_bytes = canonicalize_protocol_json(&report)?;
    let mut configuration = base.configuration().clone();
    let verb = if dump {
        "dump-activations"
    } else {
        "backward-from-cache"
    };
    if dump && let ProtocolJsonValue::Object(fields) = &mut configuration {
        fields
            .iter_mut()
            .find(|(name, _)| name.as_ref() == "workload_configuration")
            .ok_or("workload absent")?
            .1 = ProtocolJsonValue::Null;
    }
    let mut inputs = vec![
        artifact("activation_cache", &payload),
        artifact("activation_cache_report", &report_bytes),
    ];
    if !dump {
        inputs.push(artifact("parameters", b"x"));
    }
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "cache-consumer".into(),
        verb: verb.into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration,
        inputs: inputs.into(),
        expected_outputs: Box::new([]),
    });
    let fixture = Fixture::new()?;
    for input in request.inputs() {
        let bytes = match input.name() {
            "activation_cache" => payload.as_slice(),
            "activation_cache_report" => report_bytes.as_slice(),
            _ => b"x",
        };
        std::fs::write(fixture.0.join(input.path()), bytes)?;
    }
    let names = request
        .inputs()
        .iter()
        .map(|input| input.name())
        .collect::<Vec<_>>();
    let authenticated = authenticate_inputs(&fixture.0.join("request.json"), &request, &names)
        .map_err(|reason| format!("{reason:?}"))?;
    let configuration = initialization::configuration(&request)?;
    let mut producer = fixture_producer()?;
    if foreign {
        change(
            member_mut(&mut producer, "source")?,
            "commit",
            string("3".repeat(40)),
        )?;
    }
    Ok(cache_authority::admit(
        &request,
        &authenticated,
        &configuration,
        producer,
    ))
}

fn change(
    value: &mut ProtocolJsonValue,
    name: &str,
    replacement: ProtocolJsonValue,
) -> Result<(), Box<dyn Error>> {
    let ProtocolJsonValue::Object(fields) = value else {
        return Err("not object".into());
    };
    fields
        .iter_mut()
        .find(|(key, _)| key.as_ref() == name)
        .ok_or("field absent")?
        .1 = replacement;
    Ok(())
}

fn member_mut<'storage>(
    value: &'storage mut ProtocolJsonValue,
    name: &str,
) -> Result<&'storage mut ProtocolJsonValue, Box<dyn Error>> {
    let ProtocolJsonValue::Object(fields) = value else {
        return Err("not object".into());
    };
    Ok(&mut fields
        .iter_mut()
        .find(|(key, _)| key.as_ref() == name)
        .ok_or("field absent")?
        .1)
}

fn record_mut(report: &mut ProtocolJsonValue) -> Result<&mut ProtocolJsonValue, Box<dyn Error>> {
    let snapshots = member_mut(member_mut(report, "provenance")?, "snapshots")?;
    let ProtocolJsonValue::Array(records) = snapshots else {
        return Err("not snapshots".into());
    };
    records.first_mut().ok_or_else(|| "snapshot absent".into())
}

#[rstest::rstest]
#[case::consume(false)]
#[case::dump(true)]
fn should_preserve_original_forward_authority_when_cache_is_consumed_or_dumped(
    #[case] dump: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one authenticated cache report with complete original source and parameter joins.
    let (original, _, _) = report()?;
    let original_configuration = initialization::configuration(&original)?;
    // When: the consumer uses the same producer and either full or null-workload configuration.
    let evidence = consume(dump, false, |_| Ok(()))?.map_err(|(_, reason)| reason)?;
    // Then: the original full configuration, generation, fingerprint and forward tuple stay exact.
    assert_eq!(
        evidence.configuration_sha256,
        original_configuration.configuration_sha256()
    );
    assert_eq!(evidence.generation, "a".repeat(64));
    assert_eq!(evidence.fingerprint, "b".repeat(64));
    assert_eq!(
        field(
            &field(&evidence.record, "snapshot_identity").ok_or("snapshot identity absent")?,
            "producer_verb"
        ),
        Some(string("forward"))
    );
    Ok(())
}

#[rstest::rstest]
#[case::backward_verb("verb", string("backward"), 2)]
#[case::dump_verb("verb", string("dump-activations"), 2)]
fn should_refuse_nonforward_producer_and_unrelated_provenance_without_native_execution(
    #[case] name: &str,
    #[case] replacement: ProtocolJsonValue,
    #[case] code: u8,
) -> Result<(), Box<dyn Error>> {
    // Given: independent changes to the successful producer's verb and closed provenance.
    // When: each authenticated mutation reaches the actual cache authority consumer.
    let result = consume(false, false, |report| change(report, name, replacement))?;
    // Then: no numerical path is entered and the source verb cannot be substituted.
    assert_eq!(result.err().map(|failure| failure.0), Some(code));
    let result = consume(false, false, |report| {
        change(
            member_mut(report, "provenance")?,
            "train_steps",
            array([ProtocolJsonValue::Null]),
        )
    })?;
    assert_eq!(result.err().map(|failure| failure.0), Some(4));
    Ok(())
}

#[rstest::rstest]
#[case::consume_configuration(false, "configuration_sha256")]
#[case::consume_inventory(false, "parameter_inventory_sha256")]
#[case::dump_inventory(true, "parameter_inventory_sha256")]
#[case::consume_protocol(false, "protocol_versions")]
#[case::dump_protocol(true, "protocol_versions")]
#[case::consume_decisions(false, "file_format_versions")]
#[case::dump_decisions(true, "file_format_versions")]
#[case::consume_graph(false, "spec_versions")]
#[case::dump_graph(true, "spec_versions")]
fn should_refuse_foreign_build_and_changed_snapshot_bindings_at_the_authenticated_boundary(
    #[case] dump: bool,
    #[case] name: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the exact valid report and independent self-consistent authenticated mutations.
    // When: the consumer executable/source identity differs from the saved producer.
    let result = consume(dump, true, |_| Ok(()))?;
    // Then: another build cannot adopt or relabel the cache.
    assert_eq!(result.err().map(|failure| failure.0), Some(2));
    let result = consume(dump, false, |report| {
        let record = record_mut(report)?;
        match name {
            "protocol_versions" => change(
                member_mut(record, name)?,
                "engine",
                string("foreign_engine_v1"),
            ),
            "file_format_versions" => change(
                member_mut(record, name)?,
                "tensorpack",
                string("foreign_tensorpack_v1"),
            ),
            "spec_versions" => change(
                member_mut(record, name)?,
                "graph",
                string("foreign_graph_v1"),
            ),
            _ => change(record, name, string("e".repeat(64))),
        }
    })?;
    assert_eq!(result.err().map(|failure| failure.0), Some(2), "{name}");
    Ok(())
}
