//! Adjacent actual-process refusals for execution, byte/role, saved producer and phase authority.
use crate::fixture::{Fixture, Result, graph_inputs, mutate, pack};
use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json, snapshot_json::string,
};
use kamerton_host_runner::report_value::{array, field};
use rstest::rstest;

#[rstest]
#[case::master("master_dtype")]
#[case::compute("compute_dtype")]
#[case::accumulation("accumulation_dtype")]
#[case::storage("storage_dtype")]
fn should_publish_recipe_error_when_any_requested_dtype_is_fp16(
    #[case] field_name: &str,
) -> Result<()> {
    // Given: one explicit portable recipe with recognized FP16, before any initialization.
    let fixture = Fixture::new(false, false)?;
    let mut execution = fixture.execution();
    mutate(&mut execution, field_name, string("fp16"))?;
    // When: the shipping process refuses the recipe before capability checks or graph math.
    let run = fixture.run(
        "fp16_recipe",
        "forward",
        fixture.configuration(true)?,
        Vec::new(),
        &["output", "loss"],
        Some((execution, false)),
    )?;
    // Then: it publishes the exact usage reason rather than a hardware-negative predicate.
    assert_eq!(run.code, Some(2));
    assert_eq!(run.status()?, "usage_or_configuration_error");
    assert_eq!(
        kamerton_host_runner::report_value::text(field(
            field(&run.report, "error")?,
            "reason_code"
        )?)?,
        "fp16_not_in_training_recipe"
    );
    assert_eq!(field(&run.report, "refusal")?, &ProtocolJsonValue::Null);
    assert!(array(field(&run.report, "inputs")?)?.is_empty());
    assert!(field(field(&run.report, "error")?, "reached_route").is_err());
    assert_eq!(
        field(&run.report, "capabilities")?,
        &ProtocolJsonValue::Null
    );
    run.only_report()
}

#[test]
fn should_not_select_a_reporter_for_unrelated_unadmitted_usage() -> Result<()> {
    // Given: a missing configuration offer and FP16 offer on the same native process.
    let fixture = Fixture::new(false, false)?;
    let mut fp16 = fixture.execution();
    let mut other = fixture.execution();
    mutate(&mut fp16, "compute_dtype", string("fp16"))?;
    mutate(
        &mut other,
        "configuration_id",
        string("unregistered_recipe"),
    )?;
    // When: neither request has inputs or permission to execute a substitute.
    let first = fixture.run(
        "fp16_usage",
        "forward",
        fixture.configuration(true)?,
        Vec::new(),
        &["output", "loss"],
        Some((fp16, false)),
    )?;
    let second = fixture.run(
        "other_usage",
        "forward",
        fixture.configuration(true)?,
        Vec::new(),
        &["output", "loss"],
        Some((other, false)),
    )?;
    // Then: the FP16-only reporter exception cannot create an unrelated resolved identity.
    assert_eq!((first.code, second.code), (Some(2), Some(2)));
    assert_eq!(second.report, ProtocolJsonValue::Null);
    assert!(!second.root.join("outputs/report.json").exists());
    first.only_report()?;
    Ok(())
}

#[test]
fn should_publish_exit_three_when_finite_graph_operands_overflow_the_actual_gemm() -> Result<()> {
    // Given: authenticated finite FP32 inputs and finite input-projection weights of two.
    let fixture = Fixture::new(false, false)?;
    let inputs = vec![
        ("parameters", fixture.overflowing_parameters()?),
        ("input", pack("input", &[f32::MAX; 4])?),
        ("target", pack("target", &[0.0; 4])?),
    ];
    // When: the shipping executable wraps the actual kernel overflow through EngineError.
    let run = fixture.run(
        "finite_overflow",
        "forward",
        fixture.configuration(true)?,
        inputs,
        &["output", "loss"],
        None,
    )?;
    // Then: non_finite exit 3, never generic failed/exit 1 or partial result publication.
    assert_eq!(run.code, Some(3), "{:?}", run.report);
    assert_eq!(run.status()?, "non_finite");
    run.only_report()
}

#[rstest]
#[case::execution("execution")]
#[case::substitution("substitution")]
#[case::input_role("input_role")]
#[case::nonfinite("nonfinite")]
fn should_refuse_invalid_forward_authority_without_result_members(
    #[case] mutation: &str,
) -> Result<()> {
    // Given: one valid tiny process request with one adjacent authority/numeric contradiction.
    let fixture = Fixture::new(false, false)?;
    let initial = fixture.initialize()?;
    let mut inputs = graph_inputs(&initial)?;
    let mut execution = fixture.execution();
    let mut substitute = false;
    let expected = match mutation {
        "execution" => {
            mutate(&mut execution, "provider_id", string("foreign"))?;
            2
        }
        "substitution" => {
            substitute = true;
            2
        }
        "input_role" => {
            inputs
                .iter_mut()
                .find(|(name, _)| *name == "input")
                .ok_or("input")?
                .1 = pack("foreign", &[0.0; 4])?;
            2
        }
        "nonfinite" => {
            inputs
                .iter_mut()
                .find(|(name, _)| *name == "input")
                .ok_or("input")?
                .1 = pack("input", &[f32::INFINITY; 4])?;
            3
        }
        _ => return Err("unknown mutation".into()),
    };
    // When: the actual executable reaches the ordinary route boundary.
    let run = fixture.run(
        "refusal",
        "forward",
        fixture.configuration(true)?,
        inputs,
        &["output", "loss"],
        Some((execution, substitute)),
    )?;
    // Then: meaningful usage/nonfinite classification and no partially published numerical outputs.
    assert_eq!(run.code, Some(expected), "{:?}", run.report);
    if mutation == "execution" {
        assert_eq!(run.report, ProtocolJsonValue::Null);
        assert_eq!(std::fs::read_dir(run.root.join("outputs"))?.count(), 0);
    } else {
        run.only_report()?;
        assert_ne!(run.status()?, "success");
    }
    Ok(())
}

#[rstest]
#[case::foreign_producer(
    "producer",
    2,
    "producer implementation differs from expected Rust execution"
)]
#[case::configuration(
    "configuration",
    2,
    "complete snapshot source/configuration/execution/inventory join differs"
)]
#[case::source_input(
    "source_input",
    2,
    "snapshot raw content differs from producer request"
)]
fn should_refuse_changed_saved_cache_authority_without_reconstruction(
    #[case] mutation: &str,
    #[case] expected_code: i32,
    #[case] expected_message: &str,
) -> Result<()> {
    // Given: a real forward cache/report, changed only in one authenticated producer/config/source field.
    let fixture = Fixture::new(false, false)?;
    let initial = fixture.initialize()?;
    let forward = fixture.run(
        "forward",
        "forward",
        fixture.configuration(true)?,
        graph_inputs(&initial)?,
        &["output", "loss", "activation_cache"],
        None,
    )?;
    assert_eq!(forward.code, Some(0), "{:?}", forward.report);
    let mut report = forward.report.clone();
    let ProtocolJsonValue::Object(provenance) = field(&report, "provenance")?.clone() else {
        return Err("provenance absent".into());
    };
    let mut provenance = ProtocolJsonValue::Object(provenance);
    let snapshots = array(field(&provenance, "snapshots")?)?;
    let mut snapshot = snapshots[0].clone();
    mutate_snapshot_authority(&mut snapshot, mutation)?;
    mutate(
        &mut provenance,
        "snapshots",
        ProtocolJsonValue::Array(vec![snapshot].into()),
    )?;
    mutate(&mut report, "provenance", provenance)?;
    // When: fresh backward-from-cache authenticates the changed report bytes, then joins original authority.
    let run = fixture.run(
        "refusal",
        "backward-from-cache",
        fixture.configuration(true)?,
        vec![
            ("parameters", initial.output("initial_parameters")?),
            ("target", graph_inputs(&initial)?.pop().ok_or("target")?.1),
            ("activation_cache", forward.output("activation_cache")?),
            (
                "activation_cache_report",
                canonicalize_protocol_json(&report)?,
            ),
        ],
        &["backward_output", "gradient_snapshot"],
        None,
    )?;
    // Then: even a byte-authenticated altered report cannot authorize numerical reuse.
    assert_eq!(run.code, Some(expected_code), "{:?}", run.report);
    let message =
        kamerton_host_runner::report_value::text(field(field(&run.report, "error")?, "message")?)?;
    assert!(
        message.contains(expected_message),
        "unexpected error message: {message}"
    );
    run.only_report()?;
    Ok(())
}

fn mutate_snapshot_authority(snapshot: &mut ProtocolJsonValue, mutation: &str) -> Result<()> {
    match mutation {
        "producer" => {
            let mut producer = field(snapshot, "producer_identity")?.clone();
            let mut implementation = field(&producer, "implementation")?.clone();
            mutate(&mut implementation, "engine_id", string("rust_educational"))?;
            mutate(&mut producer, "implementation", implementation)?;
            mutate(snapshot, "producer_identity", producer)?;
        }
        "configuration" => mutate(snapshot, "configuration_sha256", string("c".repeat(64)))?,
        "source_input" => {
            let originals = array(field(snapshot, "input_artifact_identities")?)?;
            let mut input = originals[0].clone();
            mutate(&mut input, "sha256", string("d".repeat(64)))?;
            mutate(
                snapshot,
                "input_artifact_identities",
                ProtocolJsonValue::Array(vec![input].into()),
            )?;
        }
        _ => return Err("unknown mutation".into()),
    }
    Ok(())
}

#[test]
fn should_keep_public_inspect_explicitly_deferred() -> Result<()> {
    // Given: a recognized universal inspect verb on an admitted native route.
    let fixture = Fixture::new(false, false)?;
    // When: the actual process reaches the installed protocol's deferred operation.
    let run = fixture.run(
        "inspect",
        "inspect",
        fixture.configuration(false)?,
        Vec::new(),
        &[],
        None,
    )?;
    // Then: the reached operation fails truthfully, never returns placeholder success.
    assert_eq!(run.code, Some(1), "{:?}", run.report);
    assert_eq!(run.status()?, "failed");
    run.only_report()?;
    Ok(())
}
