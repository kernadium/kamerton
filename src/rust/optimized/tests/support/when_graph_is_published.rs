//! Process graph, saved cache and snapshot joins remain native to one exact requested route.
use crate::fixture::{Fixture, Result, graph_inputs};
use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_host_runner::report_value::{array, field, text};
use rstest::rstest;

#[test]
fn should_publish_capabilities_with_the_admitted_empty_input_success_envelope() -> Result<()> {
    // Given: the actual native process and an exact no-input capability request.
    let fixture = Fixture::new(false, false)?;
    // When: its ordinary capability path uses the shared success-report projection.
    let capture = fixture.run(
        "capabilities",
        "capabilities",
        kamerton_contracts::v1::snapshot_json::object(vec![]),
        vec![],
        &["capability_evidence"],
        None,
    )?;
    // Then: the report retains empty inputs, actual facts and the exact declared output.
    assert_eq!(capture.code, Some(0), "{:?}", capture.report);
    assert!(array(field(&capture.report, "inputs")?)?.is_empty());
    assert_eq!(array(field(&capture.report, "outputs")?)?.len(), 1);
    assert!(!capture.output("capability_evidence")?.is_empty());
    assert_eq!(
        field(&capture.report, "requested_execution")?,
        field(&capture.report, "resolved_execution")?
    );
    assert_provider_facts(&capture)?;
    let capabilities = field(&capture.report, "capabilities")?;
    let resident = field(capabilities, "resident_forward_sequence")?;
    let evidence = kamerton_contracts::v1::parse_json(&capture.output("capability_evidence")?)?;
    assert_eq!(resident, field(&evidence, "resident_forward_sequence")?);
    assert_eq!(array(resident)?.len(), 2);
    let expected_workers = kamerton_host_runner::worker_count::physical_core_workers()?
        .get()
        .to_string();
    assert_eq!(
        text(field(
            field(&evidence, "portable_runtime_query")?,
            "worker_count"
        )?)?,
        expected_workers
    );
    let strict_predicate = array(field(&evidence, "predicates")?)?
        .iter()
        .find(|row| {
            field(row, "predicate_id")
                .and_then(text)
                .is_ok_and(|id| id.ends_with(".execution_environment_strict_scalar_semantics"))
        })
        .ok_or("strict scalar predicate observation absent")?;
    assert!(
        text(field(strict_predicate, "executed_runtime_identity")?)?
            .ends_with(&format!("|workers={expected_workers}"))
    );
    Ok(())
}

fn assert_provider_facts(capture: &crate::fixture::Run) -> Result<()> {
    let capabilities = field(&capture.report, "capabilities")?;
    let rows = array(field(capabilities, "device_rows")?)?;
    assert_eq!(rows.len(), 1);
    assert_eq!(
        text(field(&rows[0], "provider_id")?)?,
        "project_owned_portable"
    );
    let vector = array(field(capabilities, "predicate_rows")?)?
        .iter()
        .find(|row| {
            field(row, "predicate_id")
                .and_then(text)
                .is_ok_and(|id| id.ends_with(".vector_instruction_route_present"))
        })
        .ok_or("vector predicate absent")?;
    let portable_lanes =
        kamerton_optimized::backend_adapter::PortableOutputLanes::new().physical_lanes();
    let available = portable_lanes > 1;
    // Every provider question is an evidenced boolean from its executed runtime query.
    assert_eq!(
        field(vector, "predicate_value")?,
        &ProtocolJsonValue::Boolean(available)
    );
    let evidence = field(vector, "evidence_reference")?;
    assert_eq!(text(field(evidence, "provenance_class")?)?, "runtime_query");
    assert_eq!(
        text(field(evidence, "query_id")?)?,
        "rust_optimized.runtime_query.pulp_arch_dispatch"
    );
    assert!(field(vector, "missing_proof").is_err());
    let width = field(field(&rows[0], "topology")?, "wave_width")?;
    assert_eq!(
        text(field(width, "slot_state")?)?,
        if available {
            "reported"
        } else {
            "not_applicable"
        }
    );
    if available {
        assert_eq!(text(field(width, "value")?)?, portable_lanes.to_string());
        let provenance = field(width, "provenance")?;
        assert_eq!(
            text(field(provenance, "provenance_class")?)?,
            "runtime_query"
        );
        assert_eq!(
            text(field(provenance, "evidence_json_pointer")?)?,
            "/portable_runtime_query/selected_f32_lanes"
        );
    }
    assert_eq!(array(field(&rows[0], "instruction_routes")?)?.len(), 0);
    let residency = field(capabilities, "training_state_residency")?;
    assert_eq!(array(residency)?.len(), 2);
    Ok(())
}

#[rstest]
fn should_publish_native_graph_and_cache_round_trip_without_substitution(
    #[values(false, true)] bf16: bool,
) -> Result<()> {
    // Given: real ordinary initialization plus authenticated non-golden input/target bytes.
    let fixture = Fixture::new(bf16, false)?;
    let initial = fixture.initialize()?;
    let configuration = fixture.configuration(true)?;
    // When: the real executable captures forward/cache and then fresh backward.
    let forward = fixture.run(
        "forward",
        "forward",
        configuration.clone(),
        graph_inputs(&initial)?,
        &["output", "loss", "activation_cache"],
        None,
    )?;
    let backward = fixture.run(
        "backward",
        "backward",
        configuration.clone(),
        graph_inputs(&initial)?,
        &["backward_output", "gradient_snapshot"],
        None,
    )?;
    assert_eq!(forward.code, Some(0), "{:?}", forward.report);
    assert_eq!(backward.code, Some(0), "{:?}", backward.report);
    let cached = fixture.run(
        "cached",
        "backward-from-cache",
        configuration,
        vec![
            ("parameters", initial.output("initial_parameters")?),
            (
                "target",
                graph_inputs(&initial)?.pop().ok_or("target absent")?.1,
            ),
            ("activation_cache", forward.output("activation_cache")?),
            ("activation_cache_report", forward.report_bytes.clone()),
        ],
        &["backward_output", "gradient_snapshot"],
        None,
    )?;
    // Then: consuming the original cache reproduces exact same-route backward bytes and producer closure.
    assert_eq!(cached.code, Some(0), "{:?}", cached.report);
    assert_eq!(
        cached.output("backward_output")?,
        backward.output("backward_output")?
    );
    assert_eq!(
        cached.output("gradient_snapshot")?,
        backward.output("gradient_snapshot")?
    );
    assert_unqualified_producer(&forward)?;
    let dump = fixture.run(
        "dump",
        "dump-activations",
        fixture.configuration(false)?,
        vec![
            ("activation_cache", forward.output("activation_cache")?),
            ("activation_cache_report", forward.report_bytes.clone()),
        ],
        &["activation_cache"],
        None,
    )?;
    assert_eq!(dump.code, Some(0), "{:?}", dump.report);
    assert_eq!(
        dump.output("activation_cache")?,
        forward.output("activation_cache")?
    );
    Ok(())
}

fn assert_unqualified_producer(forward: &crate::fixture::Run) -> Result<()> {
    assert_eq!(
        field(&forward.report, "requested_execution")?,
        field(&forward.report, "resolved_execution")?
    );
    let snapshots = array(field(field(&forward.report, "provenance")?, "snapshots")?)?;
    assert_eq!(snapshots.len(), 1);
    assert_eq!(
        field(
            field(field(&snapshots[0], "producer_identity")?, "implementation")?,
            "registered"
        )?,
        &ProtocolJsonValue::Boolean(false)
    );
    let toolchain = array(field(
        field(&snapshots[0], "producer_identity")?,
        "toolchain",
    )?)?;
    assert_eq!(toolchain.len(), 1);
    assert_eq!(text(field(&toolchain[0], "name")?)?, "rustc");
    Ok(())
}
