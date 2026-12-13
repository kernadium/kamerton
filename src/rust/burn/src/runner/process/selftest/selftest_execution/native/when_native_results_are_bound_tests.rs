//! Native observation binding and refusal controls, without borrowed qualification.

use super::*;

#[test]
fn should_keep_numerical_rows_unqualified_when_only_retained_host_bytes_are_bound()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: equal retained bytes test identity binding, not a native execution or graph tape.
    let (inventory, row) = retained_graph_row()?;
    // When: the binding is complete but the native elementary-route envelope is unresolved.
    row.require_complete(&row.declaration)?;
    let missing =
        unresolved_numerical(&inventory, &row.declaration, &row.outputs, &row.tolerances)?;
    // Then: each graph tolerance stays NoEvidence even with byte-equal fixture packs.
    assert_eq!(missing.len(), 2);
    for record in missing {
        assert_eq!(
            text(field(&record, "reason_id")?)?,
            "unresolved_elementary_function_envelope"
        );
        assert!(!array(field(&record, "detail_ids")?)?.is_empty());
    }
    assert!(row.outputs.iter().all(ArtifactContentObservation::is_exact));
    assert_eq!(row.exact_match, None);
    Ok(())
}

#[rstest::rstest]
#[case::output_closure(false, "Burn unresolved evidence output or tolerance closure differs")]
#[case::tolerance_identity(true, "Burn unresolved evidence tolerance identity differs")]
fn should_refuse_the_exact_binding_fault_when_unresolved_numerical_evidence_is_requested(
    #[case] foreign_tolerance: bool,
    #[case] reason: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: an authenticated complete numerical row with one altered binding.
    let (inventory, mut row) = retained_graph_row()?;
    if foreign_tolerance {
        row.tolerances[0].sha256 = "0".repeat(64).into();
    } else {
        row.outputs.pop();
    }
    // When: the unresolved evidence path authenticates the selected output/tolerance closure.
    let observed =
        unresolved_numerical(&inventory, &row.declaration, &row.outputs, &row.tolerances);
    // Then: the altered closure refuses with the exact expected reason.
    assert_eq!(observed.err().as_deref(), Some(reason));
    Ok(())
}

#[rstest::rstest]
#[case::false_exact_verdict(true)]
#[case::missing_output(false)]
fn should_refuse_an_incomplete_row_when_its_numerical_binding_is_corrupted(
    #[case] false_verdict: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: retained graph bytes bound as numerical observations, never a numerical PASS.
    let (_, mut row) = retained_graph_row()?;
    if false_verdict {
        row.exact_match = Some(true);
    } else {
        row.outputs.pop();
    }
    // When: row completeness validates the numerical verdict and mandatory outputs.
    let observed = row.require_complete(&row.declaration);
    // Then: either isolated corruption is refused rather than promoted to qualified evidence.
    assert!(observed.is_err());
    Ok(())
}

fn retained_graph_row() -> Result<(FixtureInventory, RowResult), Box<dyn std::error::Error>> {
    let inventory = FixtureInventory::load()?;
    let sources = Sources::load(&inventory)?;
    let bytes = sources
        .graph
        .iter()
        .map(|artifact| artifact.bytes.clone())
        .collect();
    let row = RowResult {
        declaration: inventory.route_row("graph_case1a_forward_backward")?,
        outputs: bind_outputs(sources.graph, bytes)?,
        tolerances: sources
            .graph_tolerances
            .iter()
            .map(|asset| ArtifactContentIdentity::of(&asset.reference))
            .collect(),
        exact_match: None,
    };
    Ok((inventory, row))
}

#[test]
fn should_retain_every_actual_native_observation_when_the_selected_route_executes()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: every compiled finite route and independently authenticated fixture sources.
    for execution in super::super::super::execution::offerings() {
        let inventory = FixtureInventory::load_for_execution(execution)?;
        // When: the same native binding path executes graph and optimizer work for each route.
        let result = exercise_native_binding(&inventory);
        // Then: complete actual observations and honest NoEvidence assertions must all pass.
        result?;
    }
    Ok(())
}

fn exercise_native_binding(inventory: &FixtureInventory) -> Result<(), Box<dyn std::error::Error>> {
    let common = super::super::common(inventory)?;
    super::super::require_common(&common)?;
    // When: existing native graph and optimizer owners execute and their outputs are bound.
    let result = execute_native(inventory, common).map_err(|(_, message)| message)?;
    // Then: six ordered rows retain actual graph/eight-apply objects and eighteen numerical
    // packs; numerical evidence remains unqualified, never a TOL-001 aggregate PASS.
    result.require_complete(inventory)?;
    assert_eq!(result.rows.len(), 6);
    assert_eq!(result.optimizer.len(), 8);
    assert_eq!(
        result
            .rows
            .iter()
            .filter(|row| row.exact_match.is_none())
            .map(|row| row.outputs.len())
            .sum::<usize>(),
        18
    );
    assert_eq!(
        result
            .rows
            .iter()
            .filter(|row| row.exact_match == Some(true))
            .count(),
        4
    );
    Ok(())
}
